"""Paths and default settings"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
DATA = ROOT / 'data'
CAPTURED = DATA / 'captured'
MANIFESTS = DATA / 'manifests'
OUTPUTS = ROOT / 'outputs'
LANDMARK_MODEL = MODELS / 'face_landmarker.task'
CHECKPOINT = MODELS / 'resnet18_best.pt'
CLASSES = ('Processed', 'Unprocessed')
for p in (MODELS, CAPTURED, MANIFESTS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)
