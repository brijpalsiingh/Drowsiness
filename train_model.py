"""Train ResNet18 on Open/Closed"""
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from config import MODELS, OUTPUTS
from eye_labels import CLASSES
from dataset_tools import EyeImageDataset, read_manifest, require_both, manifest_signature, split_metadata
from resnet_model import get_transform, make_model, set_model_training_mode


def train_network(mode='frozen', epochs=15, batch_size=16, lr=0.001,
                  stop_event=None, notify=None, pretrained=True):
    notify = notify or (lambda **kwargs: None)
    if not (1<=epochs<=100 and 1<=batch_size<=256 and 0<lr<=0.1):
        raise ValueError('Invalid training parameters')
    signature=manifest_signature()
    train_rows=read_manifest('train')
    val_rows=read_manifest('val')
    for key,rows in [('train',train_rows),('val',val_rows)]:
        require_both(rows,key)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    architecture = "yolo11n-cls" if mode == "yolo" else "resnet18"
    notify(kind='log', message=f'Loading {architecture} pretrained ImageNet weights; device={dev}. First run may download weights.')
    model=make_model(pretrained=pretrained, mode=mode).to(dev)
    train_loader=DataLoader(EyeImageDataset(train_rows,get_transform(True, architecture)),batch_size=batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(EyeImageDataset(val_rows,get_transform(False, architecture)),batch_size=batch_size,shuffle=False,num_workers=0)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)
    criterion=nn.CrossEntropyLoss()
    history=[]
    best=-1.0
    checkpoint=MODELS/('yolo11n_cls_best.pt' if mode=='yolo' else f'resnet18_{mode}_best.pt')
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        if stop_event is not None and stop_event.is_set():
            notify(kind='log',message='Training stopped by user.')
            break
        set_model_training_mode(model,mode)
        total_loss=0.0; correct=0; total=0
        for inputs,targets in train_loader:
            if stop_event is not None and stop_event.is_set():
                break
            inputs, targets = inputs.to(dev), targets.to(dev)
            optimizer.zero_grad(set_to_none=True)
            outputs=model(inputs)
            loss=criterion(outputs,targets)
            loss.backward()
            optimizer.step()
            n=len(targets)
            total+=n
            total_loss+=float(loss.item())*n
            correct+=int((outputs.argmax(1)==targets).sum().item())
        if total==0 or (stop_event is not None and stop_event.is_set()):
            notify(kind='log',message='Training interrupted; latest completed checkpoint retained if available.')
            break
        model.eval()
        val_n=0; val_correct=0; val_loss=0.0
        with torch.inference_mode():
            for inputs,targets in val_loader:
                inputs,targets=inputs.to(dev),targets.to(dev)
                outputs=model(inputs)
                loss=criterion(outputs,targets)
                n=len(targets)
                val_n+=n; val_loss+=float(loss.item())*n
                val_correct+=int((outputs.argmax(1)==targets).sum().item())
        train_acc=correct/total
        val_acc=val_correct/val_n
        entry={'epoch':epoch, 'train_loss':round(total_loss/total,6),
               'train_accuracy':round(train_acc,6),'val_loss':round(val_loss/val_n,6),
               'val_accuracy':round(val_acc,6)}
        history.append(entry)
        if manifest_signature()!=signature:
            raise RuntimeError("Dataset manifests changed during training")
        if val_acc>best:
            best=val_acc
            torch.save({'state_dict':model.state_dict(),'classes':list(CLASSES),
                        'mode':mode,'epoch':epoch,'val_accuracy':val_acc,
                        'architecture':architecture,'pretrained_imagenet':bool(pretrained),
                        'manifest_signature':signature,
                        'created_utc':datetime.utcnow().isoformat()+'Z'},checkpoint)
        notify(kind='epoch',data=entry,checkpoint=str(checkpoint),epochs=epochs)
    if not history:
        raise RuntimeError('No full epoch completed. No new model was saved.')
    output=OUTPUTS/f'train_{mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    output.mkdir(parents=True,exist_ok=True)
    csv_path=output/'history.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    for metric,filename in [('loss','loss.png'),('accuracy','accuracy.png')]:
        fig=Figure(figsize=(8,4));FigureCanvasAgg(fig);ax=fig.subplots()
        ax.plot([x['epoch'] for x in history],[x[f'train_{metric}'] for x in history],label='Training')
        ax.plot([x['epoch'] for x in history],[x[f'val_{metric}'] for x in history],label='Validation')
        ax.set(xlabel='Epoch',ylabel=metric.title(),title=f'{architecture} {mode}: {metric.title()}')
        ax.legend(); fig.tight_layout(); fig.savefig(output/filename,dpi=130);fig.clear()
    (output/'training_settings.json').write_text(json.dumps({
        'architecture':architecture,'training_seconds':time.perf_counter()-start,'epochs_completed':len(history),'mode':mode,'epochs_requested':epochs,'batch_size':batch_size,
        'learning_rate':lr,'device':str(dev),'best_validation_accuracy':best,
        'train_images':len(train_rows),'validation_images':len(val_rows),
        'pretrained':bool(pretrained),'checkpoint':str(checkpoint),'manifest_signature':signature
    },indent=2),encoding='utf-8')
    return {'checkpoint':str(checkpoint),'results_dir':str(output),'best_val_accuracy':best}
