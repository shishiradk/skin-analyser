"""Generates notebook-inference-test.ipynb (lean, API-push-safe).

Validates the serve/ inference layer: the 5 architectures here are IDENTICAL to
serve/analyzer.py, so loading every promoted checkpoint strict=True proves the real
loaders work. Lean form (single quotes, no docstrings, ASCII only) so it transcribes
cleanly through the Kaggle save_notebook API.

Data is mounted WITHOUT promotion:
  kernel outputs -> acne-severity-classification-dinov2 (acne_severity_dinov2_final.pt)
                    notebook-02-oily-region-segmentation (seg_unetpp_best.pt)
  datasets       -> classifier-dinov2-checkpoint, age-vitb16-checkpoint,
                    wrinkle-efficientv2l-checkpoint, shreyash1110/acne04-yolov8
Settings: CPU (no GPU quota), Internet ON.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-inference-test.ipynb"


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": t.splitlines(keepends=True)}


MARKDOWN = "# Inference layer validation\nRuns all 5 trained checkpoints through the serve/ architectures on a sample face. CPU + Internet ON (no GPU quota)."

CELL1 = """\
# Cell 1: env + internet
import sys, socket, torch
print('Python', sys.version.split()[0])
try:
    socket.setdefaulttimeout(5)
    socket.create_connection(('github.com', 443)).close()
    print('Internet OK')
except OSError:
    raise SystemExit('[ABORT] Internet OFF - enable Settings Internet ON (DINOv2 torch.hub)')
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('Cell 1 OK')
"""

CELL2 = """\
# Cell 2: install segmentation-models-pytorch (timm/torch/cv2 preinstalled)
import importlib, subprocess, sys
def have(m):
    try:
        importlib.import_module(m); return True
    except Exception:
        return False
if not have('segmentation_models_pytorch'):
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch'])
import segmentation_models_pytorch as smp, timm
print('smp', smp.__version__, 'timm', timm.__version__)
print('Cell 2 OK')
"""

CELL3 = """\
# Cell 3: architectures (match serve/analyzer.py exactly)
import torch, torch.nn as nn, torch.nn.functional as F, timm
import segmentation_models_pytorch as smp

class DINOv2Classifier(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False, verbose=False)
        self.classifier = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, n))
    def forward(self, x):
        return self.classifier(self.backbone(x))

class AgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('vit_base_patch16_224.augreg_in21k', pretrained=False, num_classes=0)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 101))
    def forward(self, x):
        return self.head(self.backbone(x))

class WrinkleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('tf_efficientnetv2_l.in21k', pretrained=False, num_classes=0, global_pool='avg')
        d = self.backbone.num_features
        self.head = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, 512), nn.SiLU(), nn.Dropout(0.3), nn.Linear(512, 4))
    def forward(self, x):
        return self.head(self.backbone(x))

def build_seg():
    return smp.UnetPlusPlus(encoder_name='efficientnet-b4', encoder_weights=None, in_channels=3, classes=3)

BUILDERS = {'skin_type': lambda: DINOv2Classifier(3), 'acne_severity': lambda: DINOv2Classifier(4), 'oily_seg': build_seg, 'age': lambda: AgeModel(), 'wrinkle': lambda: WrinkleModel()}
NAMES = {'skin_type': ['classifier_dinov2_final.pt', 'classifier_dinov2_last.pt', 'classifier_dinov2_best.pt'], 'acne_severity': ['acne_severity_dinov2_final.pt', 'acne_severity_dinov2_last.pt', 'acne_severity_dinov2_best.pt'], 'oily_seg': ['seg_unetpp_final.pt', 'seg_unetpp_best.pt'], 'age': ['age_vitb16_final.pt', 'age_vitb16_last.pt', 'age_best.pt'], 'wrinkle': ['wrinkle_efficientv2l_final.pt', 'wrinkle_best.pt', 'wrinkle_last.pt']}
SIZES = {'skin_type': 224, 'acne_severity': 224, 'oily_seg': 512, 'age': 224, 'wrinkle': 256}
print('Cell 3 OK')
"""

CELL4 = """\
# Cell 4: per-model strict-load diagnostics
import os, glob, torch
def find(names):
    for n in names:
        hits = glob.glob('/kaggle/input/**/' + n, recursive=True)
        if hits:
            return hits[0]
    return None
def get_sd(ck):
    if isinstance(ck, dict):
        for k in ('model_state', 'model_state_dict', 'state_dict'):
            if k in ck and isinstance(ck[k], dict):
                return ck[k]
    return ck
print('checkpoint files under /kaggle/input:')
for f in glob.glob('/kaggle/input/**/*.pt', recursive=True) + glob.glob('/kaggle/input/**/*.pth', recursive=True):
    print('  ', f)
print('')
models = {}
for key in BUILDERS:
    p = find(NAMES[key])
    if not p:
        print('[%-13s] NO CHECKPOINT' % key)
        continue
    try:
        m = BUILDERS[key]()
        sd = get_sd(torch.load(p, map_location='cpu'))
        m.load_state_dict(sd, strict=True)
        m.eval()
        models[key] = m
        npar = sum(pp.numel() for pp in m.parameters()) / 1e6
        print('[%-13s] OK   %.1fM  %s' % (key, npar, os.path.basename(p)))
    except Exception as e:
        print('[%-13s] FAIL %s: %s' % (key, type(e).__name__, str(e)[:250]))
print('Cell 4 OK')
"""

CELL5 = """\
# Cell 5: run loaded models on a sample ACNE04 face
import os, glob, cv2, numpy as np, torch, torch.nn.functional as F
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
def prep(img, size):
    x = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
face = None
for f in glob.glob('/kaggle/input/**/*.jpg', recursive=True):
    if os.path.basename(f).lower().startswith('levle'):
        face = f
        break
print('loaded:', list(models))
print('face  :', face)
if face and models:
    img = cv2.cvtColor(cv2.imread(face), cv2.COLOR_BGR2RGB)
    SK = ['oily', 'dry', 'normal']
    AC = ['mild', 'moderate', 'severe', 'very_severe']
    WR = ['none', 'mild', 'moderate', 'severe']
    with torch.no_grad():
        if 'skin_type' in models:
            p = F.softmax(models['skin_type'](prep(img, 224)), 1)[0]
            print('skin_type:', SK[int(p.argmax())], round(float(p.max()), 3))
        if 'acne_severity' in models:
            p = F.softmax(models['acne_severity'](prep(img, 224)), 1)[0]
            print('acne     :', AC[int(p.argmax())], round(float(p.max()), 3))
        if 'wrinkle' in models:
            p = F.softmax(models['wrinkle'](prep(img, 256)), 1)[0]
            print('wrinkle  :', WR[int(p.argmax())], round(float(p.max()), 3))
        if 'age' in models:
            p = F.softmax(models['age'](prep(img, 224)), 1)[0]
            print('age      :', round(float((p * torch.arange(101.0)).sum()), 1))
        if 'oily_seg' in models:
            mask = models['oily_seg'](prep(img, 512))[0].argmax(0)
            oily = float(((mask == 1) | (mask == 2)).float().mean()) * 100
            print('oily_pct :', round(oily, 1))
print('Cell 5 OK')
"""

notebook = {
    "cells": [md(MARKDOWN), code(CELL1), code(CELL2), code(CELL3), code(CELL4), code(CELL5)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.10"}},
    "nbformat": 4, "nbformat_minor": 5,
}
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
