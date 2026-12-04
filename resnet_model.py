"""ResNet18 construction, deterministic preprocessing and safe checkpoint loading"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from eye_labels import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class SquarePad:
    def __call__(self, image):
        # No enlargement by aspect-ratio distortion; keep eyelid contours intact.
        w, h = image.size
        side = max(w, h)
        return ImageOps.pad(image, (side, side), color=(100, 100, 100))

def get_transform(training=False, architecture="resnet18"):
    steps = [SquarePad(), transforms.Resize((224,224))]
    if training:
        steps.extend([
            transforms.RandomRotation(10, fill=(100,100,100)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomHorizontalFlip(),
        ])
    steps.append(transforms.ToTensor())
    if architecture != "yolo11n-cls":
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)

def make_model(pretrained=False, mode='frozen'):
    if mode == "yolo":
        from yolo_model import make_yolo
        return make_yolo(pretrained)
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if mode == 'finetune':
        for param in model.layer4.parameters():
            param.requires_grad_(True)
    elif mode != 'frozen':
        raise ValueError(f'Unknown training mode: {mode}')
    return model

def set_model_training_mode(model, mode):
    # ResNet BN running means/vars remain frozen for consistent small-data training.
    model.eval()
    model.fc.train()
    # trainable layer4 convolutional weights can learn with its BN statistics fixed

def load_model(path, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Only load trusted checkpoints created by this project. weights_only prevents
    # general Python object unpickling in supported modern PyTorch.
    ckpt = torch.load(str(path), map_location='cpu', weights_only=True)
    if tuple(ckpt['classes']) != tuple(CLASSES):
        raise ValueError('Incompatible checkpoint classes: expected Closed / Open (Sleepy / Awake). Retrain if this checkpoint used Processed / Unprocessed.')
    architecture = ckpt.get("architecture", "resnet18")
    if architecture not in ("resnet18", "yolo11n-cls"):
        raise ValueError("Unsupported checkpoint architecture")
    if (architecture == "yolo11n-cls") != (ckpt.get("mode") == "yolo"):
        raise ValueError("Checkpoint architecture/mode mismatch")
    model = make_model(pretrained=False, mode=ckpt.get('mode', 'frozen'))
    model.eye_architecture = architecture
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model = model.to(device)
    model.eval()
    return model, device, ckpt

@torch.inference_mode()
def predict_eyes(model, device, eye_images):
    """eye_images: dict label -> BGR ndarray. Return label -> (class, confidence)."""
    import cv2
    keys = list(eye_images)
    if not keys:
        return {}
    prep = get_transform(False, getattr(model, "eye_architecture", "resnet18"))
    tensors = [prep(Image.fromarray(cv2.cvtColor(eye_images[k], cv2.COLOR_BGR2RGB))) for k in keys]
    batch = torch.stack(tensors).to(device)
    scores = torch.softmax(model(batch), dim=1).cpu().numpy()
    return {name: (CLASSES[int(np.argmax(row))], float(np.max(row))) for name,row in zip(keys,scores)}
