"""Optional YOLO11n classifier using the same manifest-based PyTorch loop"""

import torch
from torch import nn
from eye_labels import CLASSES

ARCH = 'yolo11n-cls'

class LogitClassifier(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    @property
    def fc(self):
        return self.network.model[-1].linear

    def forward(self, x):
        result = self.network(x)
        # Ultralytics Classify returns logits in training and (probs, logits) in eval.
        if isinstance(result, (tuple, list)):
            result = result[1]
        if not isinstance(result, torch.Tensor) or result.ndim != 2 or result.shape[1] != len(CLASSES):
            raise RuntimeError('Unexpected YOLO classification output shape')
        return result


def make_yolo(pretrained=False):
    try:
        from ultralytics import YOLO
        from ultralytics.nn.tasks import ClassificationModel
    except ImportError as exc:
        raise RuntimeError('Install the optional YOLO dependency: python -m pip install "ultralytics>=8.3,<9"') from exc
    model = ClassificationModel('yolo11n-cls.yaml', nc=len(CLASSES), verbose=False)
    if pretrained:
        # Only the official pretrained model is loaded by Ultralytics. Project checkpoints
        # are state_dict-only and loaded by torch.load(weights_only=True).
        source = YOLO('yolo11n-cls.pt', task='classify').model
        model.load(source, verbose=False)
    wrapped = LogitClassifier(model)
    for param in wrapped.parameters():
        param.requires_grad_(False)
    for param in wrapped.fc.parameters():
        param.requires_grad_(True)
    return wrapped
