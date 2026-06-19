"""Write notebook 05 — Wrinkle Severity: DINOv2 on synthetic labels from UTKFace."""
import json, ast

MARKDOWN = """# Notebook 05 — Wrinkle Severity: DINOv2 ViT-B/14 (Kaggle)

## Datasets to add (right sidebar → Add Data):
| Dataset | Purpose |
|---------|---------|
| **utkface-new** (search Kaggle) | UTKFace face images — age used to create wrinkle labels |
| **wrinkle-dinov2-checkpoint** *(if resuming)* | Previous run output |

## How to run:
**Settings → Accelerator → GPU T4 → Save**
**Save Version → Save & Run All** — never run interactively

## Output files (Output tab after run completes):
- `wrinkle_dinov2_final.pt` — best checkpoint
- `wrinkle_dinov2_last.pt`  — last epoch (promote to dataset to resume)

## Notes:
- Synthetic labels from age: age<30→none(0), 30-45→mild(1), 45-60→moderate(2), >60→severe(3)
- DINOv2 ViT-B/14 fine-tuned for 4-class wrinkle severity
- No standard Kaggle dataset for wrinkles — reuses UTKFace
- 50 epochs, early stopping patience=15
"""

CELL1 = """\
# ── Cell 1: Setup & paths ─────────────────────────────────────
import os, sys, torch, random, shutil

print(f'GPU:  {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
assert torch.cuda.is_available(), 'No GPU — enable GPU in Settings.'

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data/wrinkle'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/wrinkle'
for d in [DATA_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)

def find_in_input(markers, max_depth=4):
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        if all(m in set(dirs) | set(files) for m in markers):
            return root
    return None

os.chdir(WORKING_DIR)
print(f'Working dir: {WORKING_DIR}')
print('Cell 1 OK.')
"""

CELL2 = """\
# ── Cell 2: Install ───────────────────────────────────────────
import subprocess, sys

ret = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q',
                       'timm', 'transformers', 'albumentations'])
assert ret == 0, f'pip install failed (exit {ret})'

import timm, albumentations
print(f'timm {timm.__version__}  albumentations {albumentations.__version__}  ready.')
print('Cell 2 OK.')
"""

CELL3 = """\
# ── Cell 3: Data setup — synthetic wrinkle labels from UTKFace ─
import os, shutil, random
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import cv2, numpy as np, torch

# Wrinkle severity classes derived from age
CLASS_NAMES   = ['none', 'mild', 'moderate', 'severe']
AGE_TO_LABEL  = {
    'none':     (0,  29),
    'mild':     (30, 45),
    'moderate': (46, 60),
    'severe':   (61, 120),
}

def age_to_wrinkle(age):
    if age < 30:
        return 0  # none
    elif age < 46:
        return 1  # mild
    elif age < 61:
        return 2  # moderate
    else:
        return 3  # severe

def is_utk_file(fn):
    clean = fn.replace('.chip.jpg', '.jpg').replace('.chip.jpeg', '.jpg')
    parts = clean.split('_')
    return len(parts) >= 4 and parts[0].isdigit()

# ── Locate UTKFace dataset ──
utk_dir = None
bd = '/kaggle/input'.count('/')
for root, dirs, files in os.walk('/kaggle/input'):
    if root.count('/') - bd >= 4:
        dirs[:] = []
        continue
    utk_files = [f for f in files if is_utk_file(f)]
    if len(utk_files) >= 100:
        utk_dir = root
        break

if not utk_dir:
    for root, dirs, files in os.walk('/kaggle/input'):
        if root.count('/') - bd >= 6:
            dirs[:] = []
            continue
        utk_files = [f for f in files if is_utk_file(f)]
        if len(utk_files) >= 50:
            utk_dir = root
            break

if not utk_dir:
    raise RuntimeError(
        'UTKFace dataset not found.\\n'
        'Add "utkface-new" dataset via right sidebar.\\n'
        'Search Kaggle for: utkface-new')

print(f'UTKFace dir: {utk_dir}')

# ── Build samples with synthetic wrinkle labels ──
samples = []
for fn in os.listdir(utk_dir):
    if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    clean = fn.replace('.chip.jpg', '.jpg').replace('.chip.jpeg', '.jpg')
    parts = clean.split('_')
    if not parts[0].isdigit():
        continue
    age = int(parts[0])
    if 0 <= age <= 116:
        label = age_to_wrinkle(age)
        samples.append((os.path.join(utk_dir, fn), label))

print(f'Total samples: {len(samples)}')
if len(samples) < 100:
    raise RuntimeError(f'Only {len(samples)} valid samples found.')

from collections import Counter
print(f'Label distribution: {Counter(l for _, l in samples)}')

# Balance classes (cap each at 4000 to avoid huge class imbalance)
by_class = [[] for _ in range(4)]
for path, label in samples:
    by_class[label].append((path, label))

MAX_PER_CLASS = 4000
balanced = []
for cls_samples in by_class:
    random.seed(42)
    random.shuffle(cls_samples)
    balanced.extend(cls_samples[:MAX_PER_CLASS])

print(f'After balancing: {len(balanced)} total')
print(f'Distribution: {Counter(l for _, l in balanced)}')

# ── Split train/val ──
random.seed(42)
random.shuffle(balanced)
n_val   = max(100, int(len(balanced) * 0.2))
val_s   = balanced[:n_val]
train_s = balanced[n_val:]
print(f'train: {len(train_s)} | val: {len(val_s)}')

assert len(train_s) >= 50, f'Too few training samples: {len(train_s)}'
assert len(val_s)   >= 20, f'Too few val samples: {len(val_s)}'

# ── Dataset class ──
class WrinkleDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)['image']
        return img, label

train_tf = A.Compose([
    A.RandomResizedCrop(224, 224, scale=(0.7, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.5),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

train_ds = WrinkleDataset(train_s, train_tf)
val_ds   = WrinkleDataset(val_s,   val_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
print(f'\\nDataLoaders ready — train batches: {len(train_dl)} | val batches: {len(val_dl)}')
print('Cell 3 OK.')
"""

CELL4 = """\
# ── Cell 4: Model weights + resume check ──────────────────────
import os, torch
import torch.nn as nn

os.chdir(WORKING_DIR)

# Load DINOv2 ViT-B/14 from torch.hub
print('Loading DINOv2 ViT-B/14...')
backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14',
                          pretrained=True, force_reload=False)
backbone.eval()
EMBED_DIM = 768  # ViT-B/14 output dimension

class DINOv2WrinkleClassifier(nn.Module):
    def __init__(self, backbone, num_classes=4, embed_dim=768):
        super().__init__()
        self.backbone   = backbone
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

model = DINOv2WrinkleClassifier(backbone, num_classes=4, embed_dim=EMBED_DIM).cuda()
print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M total, '
      f'{sum(p.numel() for p in model.classifier.parameters())/1e6:.1f}M trainable head')

# ── Auto-detect resume checkpoint ──
RESUME_CKPT = None

for ckpt in [f'{CKPT_DIR}/wrinkle_dinov2_best.pt',
             f'{CKPT_DIR}/wrinkle_dinov2_last.pt']:
    if os.path.exists(ckpt):
        RESUME_CKPT = ckpt
        break

if not RESUME_CKPT:
    candidates = []
    bd = '/kaggle/input'.count('/')
    for root, dirs, files in os.walk('/kaggle/input'):
        if root.count('/') - bd >= 4:
            dirs[:] = []
            continue
        for f in files:
            if f.endswith('.pt') and ('wrinkle' in f.lower() or 'dinov2' in f.lower()):
                p  = os.path.join(root, f)
                sz = os.path.getsize(p) / 1e6
                # Skip base model .pt files — only pick fine-tuned checkpoints >10 MB
                base_names = {'dinov2_vitb14.pt', 'dinov2_vitl14.pt', 'dinov2_vits14.pt'}
                if os.path.basename(f) in base_names:
                    continue
                if sz > 10 and any(k in f.lower() for k in ['last', 'final', 'epoch']):
                    candidates.append(p)
    candidates.sort(key=lambda p: (0 if 'last' in p else 1 if 'final' in p else 2))
    if candidates:
        RESUME_CKPT = candidates[0]

START_EPOCH = 0
if RESUME_CKPT:
    state = torch.load(RESUME_CKPT, map_location='cuda')
    if isinstance(state, dict) and 'model_state' in state:
        model.load_state_dict(state['model_state'])
        START_EPOCH = state.get('epoch', 0) + 1
    else:
        model.load_state_dict(state)
    sz = os.path.getsize(RESUME_CKPT) / 1e6
    print(f'Resume from: {RESUME_CKPT}  ({sz:.1f} MB)  epoch {START_EPOCH}')
else:
    print('No resume checkpoint found — fresh start.')
print('Cell 4 OK.')
"""

CELL5 = """\
# ── Cell 5: Train (50 epochs, patience=15) ────────────────────
import os, glob, torch, torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

os.chdir(WORKING_DIR)

TOTAL_EPOCHS = 50
PATIENCE     = 15
BEST_CKPT    = f'{CKPT_DIR}/wrinkle_dinov2_best.pt'
LAST_CKPT    = f'{CKPT_DIR}/wrinkle_dinov2_last.pt'

if os.path.exists(BEST_CKPT) and START_EPOCH == 0:
    print(f'Training already complete: {BEST_CKPT}')
else:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # Freeze backbone, train only head initially
    for p in model.backbone.parameters():
        p.requires_grad = False
    optimizer = AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

    # Advance scheduler if resuming
    for _ in range(START_EPOCH):
        scheduler.step()

    best_acc       = 0.0
    patience_count = 0

    try:
        for epoch in range(START_EPOCH, TOTAL_EPOCHS):
            # Unfreeze backbone after 10 epochs
            if epoch == 10:
                for p in model.backbone.parameters():
                    p.requires_grad = True
                optimizer = AdamW([
                    {'params': model.backbone.parameters(), 'lr': 1e-5},
                    {'params': model.classifier.parameters(), 'lr': 1e-4},
                ], weight_decay=1e-4)
                scheduler = CosineAnnealingLR(optimizer,
                                              T_max=TOTAL_EPOCHS - epoch, eta_min=1e-7)
                print(f'Epoch {epoch+1}: backbone unfrozen with lr=1e-5')

            # ── Train ──
            model.train()
            total_loss = 0.0
            for imgs, labels in train_dl:
                imgs, labels = imgs.cuda(), labels.cuda()
                optimizer.zero_grad()
                logits = model(imgs)
                loss   = criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            train_loss = total_loss / len(train_dl)

            # ── Validate ──
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for imgs, labels in val_dl:
                    imgs, labels = imgs.cuda(), labels.cuda()
                    preds   = model(imgs).argmax(1)
                    correct += (preds == labels).sum().item()
                    total   += labels.size(0)
            acc = correct / total if total > 0 else 0.0

            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            print(f'Epoch {epoch+1:3d}/{TOTAL_EPOCHS} | loss {train_loss:.4f} '
                  f'| acc {acc:.4f} | lr {lr:.2e}')

            # Save last checkpoint every epoch
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'acc': acc}, LAST_CKPT)

            if acc > best_acc:
                best_acc       = acc
                patience_count = 0
                torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                            'acc': acc}, BEST_CKPT)
                print(f'  Best acc: {best_acc:.4f}')
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

        print(f'\\nTraining complete. Best acc: {best_acc:.4f}')

    except Exception as e:
        print(f'[ERROR] Training failed: {e}')
        saved = glob.glob(f'{CKPT_DIR}/*.pt')
        if saved:
            print(f'Partial checkpoints saved ({len(saved)} files):')
            for p in sorted(saved):
                print(f'  {p}  ({os.path.getsize(p)/1e6:.1f} MB)')
            print('Cell 6 will save these to the Output tab.')
        else:
            print('No checkpoints saved.')
        raise

print('Cell 5 OK.')
"""

CELL6 = """\
# ── Cell 6: Evaluate + save to Output tab ────────────────────
import os, shutil, glob, torch
from collections import Counter

os.chdir(WORKING_DIR)

BEST_CKPT    = f'{CKPT_DIR}/wrinkle_dinov2_best.pt'
LAST_CKPT    = f'{CKPT_DIR}/wrinkle_dinov2_last.pt'
OUTPUT_FINAL = f'{WORKING_DIR}/wrinkle_dinov2_final.pt'
OUTPUT_LAST  = f'{WORKING_DIR}/wrinkle_dinov2_last.pt'

# Pick best available checkpoint
ckpt_to_eval = None
for p in [BEST_CKPT, LAST_CKPT]:
    if os.path.exists(p):
        ckpt_to_eval = p
        break

epoch_ckpts = sorted(glob.glob(f'{CKPT_DIR}/epoch*.pt'))

if not ckpt_to_eval and not epoch_ckpts:
    print('[WARN] No checkpoints found — Cell 5 must run first.')
else:
    if ckpt_to_eval:
        state = torch.load(ckpt_to_eval, map_location='cuda')
        if isinstance(state, dict) and 'model_state' in state:
            model.load_state_dict(state['model_state'])
            print(f'Loaded: {ckpt_to_eval}  (acc={state.get("acc", "N/A")})')
        else:
            model.load_state_dict(state)

        # ── Evaluate ──
        model.eval()
        all_preds  = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs = imgs.cuda()
                preds = model(imgs).argmax(1).cpu().tolist()
                all_preds  += preds
                all_labels += labels.tolist()

        acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        print('\\n=== FINAL EVALUATION ===')
        print(f'Accuracy: {acc:.4f}')

        # Per-class accuracy
        per_class = {i: [0, 0] for i in range(4)}
        for p, l in zip(all_preds, all_labels):
            per_class[l][1] += 1
            if p == l:
                per_class[l][0] += 1
        print('\\nPer-class accuracy:')
        for i, name in enumerate(CLASS_NAMES):
            c, t = per_class[i]
            pca = c / t if t > 0 else 0
            print(f'  {name:10s}: {pca:.4f}  ({c}/{t})')
    else:
        print('[WARN] Only partial/epoch checkpoints exist — training did not complete.')

# ── Save to output root ──
print('\\n=== SAVING CHECKPOINTS ===')
if os.path.exists(BEST_CKPT):
    shutil.copy2(BEST_CKPT, OUTPUT_FINAL)
    print(f'best -> {OUTPUT_FINAL}  ({os.path.getsize(OUTPUT_FINAL)/1e6:.1f} MB)')

if os.path.exists(LAST_CKPT):
    shutil.copy2(LAST_CKPT, OUTPUT_LAST)
    print(f'last -> {OUTPUT_LAST}  ({os.path.getsize(OUTPUT_LAST)/1e6:.1f} MB)')

for ep in epoch_ckpts:
    dst = f'{WORKING_DIR}/{os.path.basename(ep)}'
    shutil.copy2(ep, dst)
    print(f'epoch ckpt -> {dst}')

print('\\nAll checkpoints saved to Output tab.')
print('Promote this output as dataset "wrinkle-dinov2-checkpoint" to resume later.')
"""


def code_cell(src):
    return {'cell_type': 'code', 'metadata': {}, 'outputs': [],
            'execution_count': None, 'source': src}

def md_cell(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src}


nb = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12.0'},
    },
    'cells': [
        md_cell(MARKDOWN),
        code_cell(CELL1),
        code_cell(CELL2),
        code_cell(CELL3),
        code_cell(CELL4),
        code_cell(CELL5),
        code_cell(CELL6),
    ],
}

out = r'c:\skin analyser\colab\05_train_wrinkle_dinov2.ipynb'
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f'Written {len(nb["cells"])} cells to {out}')

errors = []
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        try:
            ast.parse(cell['source'])
        except SyntaxError as e:
            errors.append(f'  Cell {i}: {e}')
if errors:
    print('SYNTAX ERRORS:')
    for e in errors:
        print(e)
else:
    print('Syntax check: all 6 code cells OK.')
