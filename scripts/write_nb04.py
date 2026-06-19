"""Write notebook 04 — Age Estimation: EfficientNet-B3 regression on UTKFace."""
import json, ast

MARKDOWN = """# Notebook 04 — Age Estimation: EfficientNet-B3 (Kaggle)

## Datasets to add (right sidebar → Add Data):
| Dataset | Purpose |
|---------|---------|
| **utkface-new** (search Kaggle) | UTKFace face images with age labels in filename |
| **age-model-checkpoint** *(if resuming)* | Previous run output |

## How to run:
**Settings → Accelerator → GPU T4 → Save**
**Save Version → Save & Run All** — never run interactively

## Output files (Output tab after run completes):
- `age_model_final.pt` — best checkpoint (lowest MAE)
- `age_model_last.pt`  — last epoch (promote to dataset to resume)

## Notes:
- UTKFace filenames encode metadata: `{age}_{gender}_{race}_{timestamp}.jpg`
- EfficientNet-B3 via timm for age regression
- Target MAE < 4 years
- 60 epochs, early stopping patience=15
"""

CELL1 = """\
# ── Cell 1: Setup & paths ─────────────────────────────────────
import os, sys, torch, random, shutil

print(f'GPU:  {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
assert torch.cuda.is_available(), 'No GPU — enable GPU in Settings.'

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data/utk_age'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/age'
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
                       'timm', 'albumentations'])
assert ret == 0, f'pip install failed (exit {ret})'

import timm, albumentations
print(f'timm {timm.__version__}  albumentations {albumentations.__version__}  ready.')
print('Cell 2 OK.')
"""

CELL3 = """\
# ── Cell 3: Data setup ────────────────────────────────────────
import os, shutil, random, re
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import cv2, numpy as np, torch

# ── Locate UTKFace dataset ──
# UTKFace filenames: {age}_{gender}_{race}_{timestamp}.jpg
def is_utk_file(fn):
    fn = fn.replace('.chip.jpg', '.jpg')
    parts = fn.split('_')
    return len(parts) >= 4 and parts[0].isdigit()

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
    # Deeper search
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

# ── Parse UTKFace filenames ──
samples = []
for fn in os.listdir(utk_dir):
    if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    clean = fn.replace('.chip.jpg', '.jpg').replace('.chip.jpeg', '.jpg')
    parts = clean.split('_')
    if len(parts) < 1 or not parts[0].isdigit():
        continue
    age = int(parts[0])
    # Filter to reasonable age range
    if 0 <= age <= 116:
        samples.append((os.path.join(utk_dir, fn), age))

print(f'Total valid samples: {len(samples)}')
if len(samples) < 100:
    raise RuntimeError(f'Only {len(samples)} valid UTKFace samples found.')

# Age distribution
ages = [a for _, a in samples]
print(f'Age range: {min(ages)} - {max(ages)}, mean: {sum(ages)/len(ages):.1f}')

# ── Split train/val ──
random.seed(42)
random.shuffle(samples)
n_val   = max(100, int(len(samples) * 0.15))
val_s   = samples[:n_val]
train_s = samples[n_val:]
print(f'train: {len(train_s)} | val: {len(val_s)}')

assert len(train_s) >= 50, f'Too few training samples: {len(train_s)}'
assert len(val_s)   >= 20, f'Too few val samples: {len(val_s)}'

# ── Dataset class ──
class UTKAgeDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, age = self.samples[i]
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((200, 200, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)['image']
        return img, torch.tensor(age, dtype=torch.float32)

train_tf = A.Compose([
    A.RandomResizedCrop(200, 200, scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.4),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
val_tf = A.Compose([
    A.Resize(200, 200),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

train_ds = UTKAgeDataset(train_s, train_tf)
val_ds   = UTKAgeDataset(val_s,   val_tf)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True,  num_workers=2, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
print(f'\\nDataLoaders ready — train batches: {len(train_dl)} | val batches: {len(val_dl)}')
print('Cell 3 OK.')
"""

CELL4 = """\
# ── Cell 4: Model weights + resume check ──────────────────────
import os, torch, timm

os.chdir(WORKING_DIR)

print('Building EfficientNet-B3 for age regression...')
model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=1)
model = model.cuda()
print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M')

# ── Auto-detect resume checkpoint ──
RESUME_CKPT = None

for ckpt in [f'{CKPT_DIR}/age_model_best.pt',
             f'{CKPT_DIR}/age_model_last.pt']:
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
            if f.endswith('.pt') and ('age' in f.lower() or 'efficientnet' in f.lower()):
                p  = os.path.join(root, f)
                sz = os.path.getsize(p) / 1e6
                # Skip base pretrained weights — only pick fine-tuned >10 MB
                # with 'last', 'final', or 'epoch' in name
                base_names = {'efficientnet_b3.pt', 'efficientnet-b3.pt'}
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
    print('No resume checkpoint found — fresh start from ImageNet weights.')
print('Cell 4 OK.')
"""

CELL5 = """\
# ── Cell 5: Train (60 epochs, patience=15) ────────────────────
import os, glob, torch, torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

os.chdir(WORKING_DIR)

TOTAL_EPOCHS = 60
PATIENCE     = 15
BEST_CKPT    = f'{CKPT_DIR}/age_model_best.pt'
LAST_CKPT    = f'{CKPT_DIR}/age_model_last.pt'

if os.path.exists(BEST_CKPT) and START_EPOCH == 0:
    print(f'Training already complete: {BEST_CKPT}')
else:
    criterion = nn.SmoothL1Loss()
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

    # Advance scheduler if resuming
    for _ in range(START_EPOCH):
        scheduler.step()

    best_mae       = float('inf')
    patience_count = 0

    try:
        for epoch in range(START_EPOCH, TOTAL_EPOCHS):
            # ── Train ──
            model.train()
            total_loss = 0.0
            for imgs, ages in train_dl:
                imgs = imgs.cuda()
                ages = ages.cuda().unsqueeze(1)
                optimizer.zero_grad()
                preds = model(imgs)
                loss  = criterion(preds, ages)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            train_loss = total_loss / len(train_dl)

            # ── Validate ──
            model.eval()
            abs_errors = []
            with torch.no_grad():
                for imgs, ages in val_dl:
                    imgs = imgs.cuda()
                    ages = ages.cuda()
                    preds = model(imgs).squeeze(1)
                    abs_errors.extend((preds - ages).abs().cpu().tolist())
            mae = sum(abs_errors) / len(abs_errors) if abs_errors else float('inf')

            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            print(f'Epoch {epoch+1:3d}/{TOTAL_EPOCHS} | loss {train_loss:.4f} '
                  f'| MAE {mae:.2f} yr | lr {lr:.2e}')

            # Save last checkpoint every epoch
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'mae': mae}, LAST_CKPT)

            if mae < best_mae:
                best_mae       = mae
                patience_count = 0
                torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                            'mae': mae}, BEST_CKPT)
                print(f'  Best MAE: {best_mae:.2f} yr')
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

        print(f'\\nTraining complete. Best MAE: {best_mae:.2f} yr  (target <4 yr)')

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

os.chdir(WORKING_DIR)

BEST_CKPT    = f'{CKPT_DIR}/age_model_best.pt'
LAST_CKPT    = f'{CKPT_DIR}/age_model_last.pt'
OUTPUT_FINAL = f'{WORKING_DIR}/age_model_final.pt'
OUTPUT_LAST  = f'{WORKING_DIR}/age_model_last.pt'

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
            print(f'Loaded: {ckpt_to_eval}  (MAE={state.get("mae", "N/A")})')
        else:
            model.load_state_dict(state)

        # ── Full evaluation ──
        model.eval()
        abs_errors = []
        sq_errors  = []
        with torch.no_grad():
            for imgs, ages in val_dl:
                imgs = imgs.cuda()
                ages = ages.cuda()
                preds = model(imgs).squeeze(1)
                ae = (preds - ages).abs().cpu().tolist()
                se = ((preds - ages) ** 2).cpu().tolist()
                abs_errors.extend(ae)
                sq_errors.extend(se)

        mae  = sum(abs_errors) / len(abs_errors)
        rmse = (sum(sq_errors) / len(sq_errors)) ** 0.5

        print('\\n=== FINAL EVALUATION ===')
        print(f'MAE:  {mae:.2f} years  (target <4 yr)')
        print(f'RMSE: {rmse:.2f} years')
        print(f'N:    {len(abs_errors)} samples')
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
print('Promote this output as dataset "age-model-checkpoint" to resume later.')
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

out = r'c:\skin analyser\colab\04_train_age_mivolo.ipynb'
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
