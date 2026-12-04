"""Held-out subject test metrics; test data is never used to fit the model."""
import csv
from datetime import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from config import OUTPUTS
from eye_labels import CLASSES
from dataset_tools import EyeImageDataset, read_manifest, require_both, manifest_signature, split_metadata, display_label
from resnet_model import load_model, get_transform
from evaluation_history import checkpoint_digest


def evaluate(checkpoint, notify=None):
    notify = notify or (lambda **kwargs: None)
    checkpoint = Path(checkpoint).resolve()
    checkpoint_sha256 = checkpoint_digest(checkpoint)
    signature=manifest_signature()
    test_rows = read_manifest('test')
    require_both(test_rows,'Test set')
    model,device,ckpt=load_model(checkpoint)
    saved_signature=ckpt.get('manifest_signature')
    if saved_signature and saved_signature!=signature:
        raise ValueError('This checkpoint was trained on different manifests. Select a matching model or retrain on the current dataset.')
    loader=DataLoader(EyeImageDataset(test_rows,get_transform(False, ckpt.get("architecture", "resnet18"))),batch_size=16,shuffle=False,num_workers=0)
    predicted=[]; actual=[]
    elapsed=0.0
    started = time.monotonic()
    last_update = started
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images=images.to(device)
            start=time.perf_counter()
            out=model(images)
            if device.type=='cuda': torch.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            predicted.extend(out.argmax(1).cpu().tolist())
            actual.extend(labels.tolist())
            now = time.monotonic()
            if now - last_update >= 1 or len(actual) == len(test_rows):
                speed = len(actual) / max(now - started, 1e-6)
                notify(kind="eval_progress", done=len(actual), total=len(test_rows),
                       eta=(len(test_rows)-len(actual))/max(speed, 1e-6))
                last_update = now
    if checkpoint_digest(checkpoint) != checkpoint_sha256 or manifest_signature() != signature:
        raise RuntimeError("Model or dataset changed during evaluation. Run evaluation again.")
    report=classification_report(actual,predicted,labels=[0,1],target_names=CLASSES,
                                 output_dict=True,zero_division=0)
    cm=confusion_matrix(actual,predicted,labels=[0,1]).tolist()
    output=OUTPUTS/f'test_{ckpt.get("mode","unknown")}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    output.mkdir(parents=True,exist_ok=True)
    results={'checkpoint':str(checkpoint),'source':'held-out test manifest' if saved_signature else 'exploratory test; training provenance unknown',
             'manifest_signature':signature,'manifest_verified':bool(saved_signature),
             'architecture':ckpt.get('architecture','resnet18'),'device':str(device),'batch_size':16,
             'model_file_bytes':checkpoint.stat().st_size,'evaluation_seconds':time.monotonic()-started,
             'checkpoint_sha256':checkpoint_sha256,
             'split_metadata':split_metadata(),
             'accuracy':float(accuracy_score(actual,predicted)),
             'closed_precision':float(report['Closed']['precision']),
             'closed_recall':float(report['Closed']['recall']),
             'macro_f1':float(report['macro avg']['f1-score']),
             'test_images':len(actual),'cnn_images_per_second':len(actual)/max(1e-7,elapsed),
             'confusion_matrix':cm,'classification_report':report,
             'labels':['Closed','Open'],
             'display_labels':[display_label(c) for c in CLASSES],
             'label_note':'Awake/Sleepy are open/closed eye-state proxies, not measured alertness.'}
    (output/'test_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['file','actual','predicted','actual_display','predicted_display'])
        for row,a,p in zip(test_rows,actual,predicted):
            writer.writerow([row['path'],CLASSES[a],CLASSES[p],display_label(CLASSES[a]),display_label(CLASSES[p])])
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(5,4));FigureCanvasAgg(fig);ax=fig.subplots()
    im=ax.imshow(np.asarray(cm),cmap='Blues')
    ax.set(xticks=range(2),yticks=range(2),xticklabels=[f'{display_label(c)} ({c})' for c in CLASSES],yticklabels=[f'{display_label(c)} ({c})' for c in CLASSES],
           xlabel='Predicted',ylabel='Actual',title='Held-out Test Confusion Matrix')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i][j]),ha='center',va='center')
    fig.colorbar(im);fig.tight_layout();fig.savefig(output/'confusion_matrix.png',dpi=150);fig.clear()
    notify(kind='log',message=f'Test metrics and confusion matrix saved in {output}')
    return {'results_dir':str(output),'metrics':results}
