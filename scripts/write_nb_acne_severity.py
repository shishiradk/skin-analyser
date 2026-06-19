"""Generates notebook-01-acne-severity-classification-dinov2.ipynb.

Pivot away from acne DETECTION (YOLO, stuck ~0.27 mAP, ~20h quota to maybe 0.45)
to acne SEVERITY CLASSIFICATION — a single-label, image-level grade 0-3 task.

Why this is the better use of the project:
- Same proven recipe as nb-03 skin-type (DINOv2 ViT-B/14 -> 0.91 acc), which trains
  in ~40 epochs at 224px = a few hours / one session (no 20h sink).
- ACNE04 is built for exactly this: the `shreyash1110/acne04-yolov8` images are named
  `levle{0,1,2,3}_*.jpg` (the Hayashi severity level is IN THE FILENAME), so a 4-class
  classification dataset is free — no new dataset, no annotation.
- Output "acne severity: moderate (grade 1/3)" maps to the clinical Hayashi grading and
  slots straight into the app's existing severity UI.
- Expected ~0.80-0.85 exact, ~0.95+ within-1 (ACNE04 grading SOTA ~0.84-0.87).

Differences vs the skin-type template (nb-03):
- Labels parsed from the `levleN_` filename prefix, not class folders.
- 4 ORDINAL classes -> loss = weighted CE(0.1) + 0.3 * ordinal-MSE penalty
  (penalise "grade 3 called grade 0" harder), like the wrinkle notebook.
- Class weights for ACNE04 imbalance (skews mild).
- Milder crop (scale 0.8-1.0) so we don't crop lesions out and change the true grade.

Datasets to add via Kaggle right sidebar -> Add Data:
  - shreyash1110/acne04-yolov8   (the images; grades parsed from filenames)
  - acne-severity-checkpoint     (optional, only when resuming a previous run)
Settings: GPU T4 x2, and **Internet ON** (DINOv2 is pulled from torch.hub).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-01-acne-severity-classification-dinov2.ipynb"


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": t.splitlines(keepends=True)}


MARKDOWN = """\
# Notebook 01 — Acne **Severity Classification** (DINOv2 ViT-B/14)

Replaces acne *detection* (YOLO, ~0.27 mAP) with image-level **severity grading 0-3**.
Same recipe as nb-03 skin-type (DINOv2 -> 0.91), which trains in one session.

## Grades (Hayashi criterion — parsed from the `levleN_` filename)
| idx | label | meaning |
|----|-------|---------|
| 0 | mild | few comedones/papules |
| 1 | moderate | many papules/pustules |
| 2 | severe | nodules present |
| 3 | very_severe | extensive nodules/cysts |

## Datasets to add (right sidebar -> Add Data)
| Dataset | Purpose |
|---|---|
| **acne04-yolov8** by shreyash1110 | Face images (grade is in the filename `levleN_`) |
| **acne-severity-checkpoint** *(optional)* | Resume from a previous run |

## Settings
- **Accelerator:** GPU T4 x2 (strict — Cell 1 aborts if non-T4)
- **Internet: ON** (DINOv2 weights load from torch.hub)
- **Save Version -> Save & Run All**

## Output files (Output tab after run)
- `acne_severity_dinov2_final.pt` — best checkpoint
- `acne_severity_dinov2_last.pt`  — last epoch (promote as dataset `acne-severity-checkpoint` to resume)
"""

CELL1 = """\
# Cell 1: Setup + STRICT T4 enforcement
import os, sys, torch, random

assert torch.cuda.is_available(), 'No GPU — enable GPU in Settings.'
_gpu_name = torch.cuda.get_device_name(0)
print(f'GPU:  {_gpu_name}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

if 'T4' not in _gpu_name:
    raise SystemExit(
        f'[POLICY ABORT] GPU is "{_gpu_name}", configured for T4 ONLY.\\n'
        f'Change Settings -> Accelerator to GPU T4 x2 and re-run.\\n'
        f'(P100/other accelerators have caused incompatibility before.)'
    )
print('T4 confirmed.')

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data/acne_severity'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/acne_severity'
for d in [DATA_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)
os.chdir(WORKING_DIR)
print('Cell 1 OK.')
"""

CELL2 = """\
# Cell 2: Internet pre-check (fail fast) + import-first deps
import importlib, socket, subprocess, sys

# DINOv2 (torch.hub) AND pip both need Internet. Fail in 5s with a clear message
# instead of burning ~10 min on pip DNS retries when Internet is OFF.
try:
    socket.setdefaulttimeout(5)
    socket.create_connection(('github.com', 443)).close()
    print('Internet: OK')
except OSError:
    raise SystemExit(
        '[ABORT] No Internet. Enable it: Settings (right panel) -> Internet -> ON, '
        'then Save & Run All. DINOv2 is fetched from torch.hub and needs it.'
    )

def _have(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False

# Install ONLY what's missing. timm goes in with --no-deps so we never re-resolve
# torch/torchvision (already in the Kaggle image) -> avoids the cuda-bindings==12.9.4
# wheel that fails to install. albumentations/scikit-learn don't touch torch.
if not _have('timm'):
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'timm'])
extra = [p for p, m in [('albumentations', 'albumentations'), ('scikit-learn', 'sklearn')] if not _have(m)]
if extra:
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', *extra])

import timm, albumentations, sklearn   # hard requirement — must import now
print(f'timm {timm.__version__}  albumentations {albumentations.__version__}  ready.')
print('Cell 2 OK.')
"""

CELL3 = """\
# Cell 3: Build the 4-class dataset from `levleN_` filenames
import os, re, random
import cv2, numpy as np
from collections import Counter, defaultdict
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

BASE        = '/kaggle/input'
NUM_CLASSES = 4
GRADE_NAMES = ['mild', 'moderate', 'severe', 'very_severe']   # index == Hayashi level
IMG_EXT     = ('.jpg', '.jpeg', '.png')
# matches 'levle0_..', 'level0_..', 'levle_0', 'level-3', etc.
GRADE_RE    = re.compile(r'lev(?:el|le)[ _-]?(\\d)', re.IGNORECASE)

def grade_of(fn):
    m = GRADE_RE.search(fn)
    if not m:
        return None
    g = int(m.group(1))
    return g if 0 <= g < NUM_CLASSES else None

# ── Diagnostic: print the real /kaggle/input tree FIRST (followlinks: Kaggle uses symlinks) ──
print('=== /kaggle/input tree (dirs only, depth<=4) ===')
for root, dirs, files in os.walk(BASE, followlinks=True):
    rel = root[len(BASE):].strip('/')
    depth = (rel.count('/') + 1) if rel else 0
    if depth > 4:
        dirs[:] = []
        continue
    print(f"{'  ' * depth}{os.path.basename(root) or BASE}/  [{len(dirs)} dirs, {len(files)} files]")
print('=== end tree ===\\n')

# ── Collect (path, grade) for every image whose filename carries a level; dedupe by basename ──
by_name = {}   # basename -> (path, grade)
skipped = 0
for root, dirs, files in os.walk(BASE, followlinks=True):
    rel = root[len(BASE):].strip('/')
    depth = (rel.count('/') + 1) if rel else 0
    if depth > 8:
        dirs[:] = []
        continue
    for fn in files:
        if not fn.lower().endswith(IMG_EXT):
            continue
        g = grade_of(fn)
        if g is None:
            skipped += 1
            continue
        if fn not in by_name:                      # first occurrence wins (dedupe Images/ vs train/)
            by_name[fn] = (os.path.join(root, fn), g)

samples = list(by_name.values())
dist = Counter(g for _, g in samples)
print(f'Images with a parseable grade: {len(samples)}  (skipped {skipped} non-graded images)')
print(f'Grade distribution: ' + ', '.join(f'{GRADE_NAMES[g]}({g})={dist.get(g,0)}' for g in range(NUM_CLASSES)))

if len(samples) < 100:
    raise RuntimeError(
        f'Only {len(samples)} graded images found. Add shreyash1110/acne04-yolov8 '
        f'(filenames like levle0_*.jpg). See the /kaggle/input tree above.')
present = {g for _, g in samples}
if len(present) < 2:
    raise RuntimeError(f'Only grades {sorted(present)} present — need at least 2 classes.')

# ── Stratified train/val split (per grade, seed 42) so every grade is in val ──
random.seed(42)
by_cls = defaultdict(list)
for p, g in samples:
    by_cls[g].append((p, g))

train_s, val_s = [], []
for g, items in by_cls.items():
    random.shuffle(items)
    n_val = max(5, int(round(len(items) * 0.2)))
    val_s += items[:n_val]
    train_s += items[n_val:]
random.shuffle(train_s); random.shuffle(val_s)

GRADE_COUNTS = [sum(1 for _, g in train_s if g == c) for c in range(NUM_CLASSES)]
print(f'Split -> train {len(train_s)} | val {len(val_s)}')
print(f'Train per-grade counts (for class weights): {GRADE_COUNTS}')

# ── Dataset + transforms (milder crop than nb-03: keep lesions in frame) ──
class AcneSeverityDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)['image']
        return img, label

# albumentations 2.x: RandomResizedCrop requires size=(h, w)
train_tf = A.Compose([
    A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02, p=0.4),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

train_dl = DataLoader(AcneSeverityDataset(train_s, train_tf), batch_size=32,
                      shuffle=True,  num_workers=2, pin_memory=True)
val_dl   = DataLoader(AcneSeverityDataset(val_s,   val_tf),   batch_size=32,
                      shuffle=False, num_workers=2, pin_memory=True)
print(f'DataLoaders ready — train batches {len(train_dl)} | val batches {len(val_dl)}')
print('Cell 3 OK.')
"""

CELL4 = """\
# Cell 4: DINOv2 ViT-B/14 + ordinal head + resume check
import os, torch, torch.nn as nn

os.chdir(WORKING_DIR)

print('Loading DINOv2 ViT-B/14 (torch.hub — needs Internet ON)...')
backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14',
                          pretrained=True, force_reload=False)
EMBED_DIM = 768

class DINOv2Classifier(nn.Module):
    def __init__(self, backbone, num_classes=4, embed_dim=768):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

model = DINOv2Classifier(backbone, num_classes=NUM_CLASSES, embed_dim=EMBED_DIM).cuda()
print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M total, '
      f'{sum(p.numel() for p in model.classifier.parameters())/1e6:.1f}M head')

# ── Auto-detect resume checkpoint (local working dir, then mounted dataset) ──
BEST_CKPT = f'{CKPT_DIR}/acne_severity_dinov2_best.pt'
LAST_CKPT = f'{CKPT_DIR}/acne_severity_dinov2_last.pt'
RESUME_CKPT = None
for ckpt in [BEST_CKPT, LAST_CKPT]:
    if os.path.exists(ckpt):
        RESUME_CKPT = ckpt
        break
if not RESUME_CKPT:
    base_names = {'dinov2_vitb14.pt', 'dinov2_vitl14.pt', 'dinov2_vits14.pt'}
    cands = []
    bd = '/kaggle/input'.count('/')
    for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
        if root.count('/') - bd >= 4:
            dirs[:] = []
            continue
        for f in files:
            if (f.endswith('.pt') and os.path.basename(f) not in base_names
                    and 'acne_severity' in f.lower()):
                p = os.path.join(root, f)
                if os.path.getsize(p) > 10e6 and any(k in f.lower() for k in ['last', 'final', 'best']):
                    cands.append(p)
    cands.sort(key=lambda p: (0 if 'last' in p else 1 if 'final' in p else 2))
    if cands:
        RESUME_CKPT = cands[0]

START_EPOCH = 0
if RESUME_CKPT:
    state = torch.load(RESUME_CKPT, map_location='cuda')
    if isinstance(state, dict) and 'model_state' in state:
        model.load_state_dict(state['model_state'])
        START_EPOCH = state.get('epoch', 0) + 1
    else:
        model.load_state_dict(state)
    print(f'Resume from: {RESUME_CKPT}  ({os.path.getsize(RESUME_CKPT)/1e6:.1f} MB)  epoch {START_EPOCH}')
else:
    print('No resume checkpoint — fresh start.')
print('Cell 4 OK.')
"""

CELL5 = """\
# Cell 5: Train — weighted CE + ordinal MSE, two-phase freeze/unfreeze
import os, glob, torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

os.chdir(WORKING_DIR)
TOTAL_EPOCHS = 50
PATIENCE     = 15
ORDINAL_W    = 0.3

# Class weights (inverse frequency) for ACNE04 imbalance
_tot = sum(GRADE_COUNTS)
_w   = [_tot / (NUM_CLASSES * max(c, 1)) for c in GRADE_COUNTS]
class_weights = torch.tensor(_w, dtype=torch.float32, device='cuda')
print(f'Class weights: {[round(x,3) for x in _w]}')
ce_loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

GRADES = torch.arange(NUM_CLASSES, dtype=torch.float32, device='cuda')
def ordinal_mse(logits, labels):
    # expected grade = sum(softmax * grade index); pull it toward the true grade
    exp = (F.softmax(logits, dim=1) * GRADES).sum(1)
    return F.mse_loss(exp, labels.float())

if os.path.exists(BEST_CKPT) and START_EPOCH == 0:
    print(f'Training already complete: {BEST_CKPT}')
else:
    for p in model.backbone.parameters():
        p.requires_grad = False
    optimizer = AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)
    for _ in range(START_EPOCH):
        scheduler.step()

    best_acc = 0.0
    patience_count = 0
    try:
        for epoch in range(START_EPOCH, TOTAL_EPOCHS):
            if epoch == 10:
                for p in model.backbone.parameters():
                    p.requires_grad = True
                optimizer = AdamW([
                    {'params': model.backbone.parameters(),   'lr': 1e-5},
                    {'params': model.classifier.parameters(), 'lr': 1e-4},
                ], weight_decay=1e-4)
                scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS - epoch, eta_min=1e-7)
                print(f'Epoch {epoch+1}: backbone unfrozen with lr=1e-5')

            model.train()
            total_loss = 0.0
            for imgs, labels in train_dl:
                imgs, labels = imgs.cuda(), labels.cuda()
                optimizer.zero_grad()
                logits = model(imgs)
                loss = ce_loss(logits, labels) + ORDINAL_W * ordinal_mse(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            train_loss = total_loss / len(train_dl)

            model.eval()
            correct = total = within1 = 0
            abs_err = 0.0
            with torch.no_grad():
                for imgs, labels in val_dl:
                    imgs, labels = imgs.cuda(), labels.cuda()
                    preds = model(imgs).argmax(1)
                    correct += (preds == labels).sum().item()
                    within1 += (torch.abs(preds - labels) <= 1).sum().item()
                    abs_err += torch.abs(preds - labels).sum().item()
                    total   += labels.size(0)
            acc = correct / total if total else 0.0
            w1  = within1 / total if total else 0.0
            mae = abs_err / total if total else 0.0

            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            print(f'Epoch {epoch+1:3d}/{TOTAL_EPOCHS} | loss {train_loss:.4f} | '
                  f'acc {acc:.4f} | within1 {w1*100:.1f}% | gradeMAE {mae:.3f} | lr {lr:.2e}')

            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'acc': acc}, LAST_CKPT)
            if acc > best_acc:
                best_acc = acc
                patience_count = 0
                torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'acc': acc}, BEST_CKPT)
                print(f'  Best acc: {best_acc:.4f}')
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f'Early stopping at epoch {epoch+1}')
                    break
        print(f'\\nTraining complete. Best acc: {best_acc:.4f}  (target >0.80)')
    except Exception as e:
        print(f'[ERROR] Training failed: {e}')
        for p in sorted(glob.glob(f'{CKPT_DIR}/*.pt')):
            print(f'  Saved: {p}  ({os.path.getsize(p)/1e6:.1f} MB)')
        raise
print('Cell 5 OK.')
"""

CELL6 = """\
# Cell 6: Evaluate + save to Output tab
import os, shutil, torch
from sklearn.metrics import classification_report, confusion_matrix

os.chdir(WORKING_DIR)
OUTPUT_FINAL = f'{WORKING_DIR}/acne_severity_dinov2_final.pt'
OUTPUT_LAST  = f'{WORKING_DIR}/acne_severity_dinov2_last.pt'

ckpt_to_eval = BEST_CKPT if os.path.exists(BEST_CKPT) else (LAST_CKPT if os.path.exists(LAST_CKPT) else None)
if not ckpt_to_eval:
    print('[WARN] No checkpoint found — Cell 5 must run first.')
else:
    state = torch.load(ckpt_to_eval, map_location='cuda')
    model.load_state_dict(state['model_state'] if isinstance(state, dict) and 'model_state' in state else state)
    print(f'Loaded: {ckpt_to_eval}  (acc={state.get("acc", "N/A") if isinstance(state, dict) else "N/A"})')

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_dl:
            all_preds  += model(imgs.cuda()).argmax(1).cpu().tolist()
            all_labels += labels.tolist()

    exact   = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    within1 = sum(abs(p - l) <= 1 for p, l in zip(all_preds, all_labels)) / len(all_labels)
    mae     = sum(abs(p - l) for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print('\\n=== FINAL EVALUATION ===')
    print(f'Exact accuracy : {exact:.4f}  (target >0.80)')
    print(f'Within-1 grade : {within1*100:.1f}%')
    print(f'Grade MAE      : {mae:.3f}')
    labels_present = sorted(set(all_labels) | set(all_preds))
    print('\\nClassification report:')
    print(classification_report(all_labels, all_preds, labels=labels_present,
                                target_names=[GRADE_NAMES[i] for i in labels_present], digits=4))
    print('Confusion matrix (rows=true, cols=pred):')
    print(confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES))))

print('\\n=== SAVING CHECKPOINTS ===')
if os.path.exists(BEST_CKPT):
    shutil.copy2(BEST_CKPT, OUTPUT_FINAL)
    print(f'best -> {OUTPUT_FINAL}  ({os.path.getsize(OUTPUT_FINAL)/1e6:.1f} MB)')
if os.path.exists(LAST_CKPT):
    shutil.copy2(LAST_CKPT, OUTPUT_LAST)
    print(f'last -> {OUTPUT_LAST}  ({os.path.getsize(OUTPUT_LAST)/1e6:.1f} MB)')
print('\\nPromote the Output as dataset "acne-severity-checkpoint" to resume / serve.')
"""

notebook = {
    "cells": [
        md(MARKDOWN), code(CELL1), code(CELL2), code(CELL3),
        code(CELL4), code(CELL5), code(CELL6),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.10"}},
    "nbformat": 4, "nbformat_minor": 5,
}
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
