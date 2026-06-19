"""Rewrites notebook 02 as a clean, strategic self-contained notebook."""
import json

MARKDOWN_HEADER = """# Notebook 02 — Oily Region Segmentation: U-Net++ (Kaggle)

## Before running:
1. Right sidebar → Add Data → search **CelebAMask-HQ** (look for one with mask annotations)
   - Best match: `ipythonx/celebahq-img` + `ipythonx/celebamaskhq-mask-annotations`
   - Or any dataset containing `CelebA-HQ-img/` and `CelebAMask-HQ-mask-anno/`
2. Right sidebar → Add Data → **skin-analyzer-project**
3. Settings → Accelerator → **GPU T4** → Save
4. Top-right → **Save Version → Save & Run All**

> SAM 2 cannot be installed on Kaggle (build dependency issues).
> This notebook uses U-Net++ with EfficientNet-B4 backbone — same architecture as the fallback in `models/sam2_segmentation.py`.

## Resuming:
- Add your previous output dataset containing `seg_unetpp_final.pt` via right sidebar
- Cell 4 will auto-detect it
"""

CELL1 = r"""# ── Cell 1: Setup ─────────────────────────────────────────────
import os, sys, torch, random, shutil

print(f'GPU:  {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data/segmentation_prepared'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/seg'
for d in [DATA_DIR, CKPT_DIR]: os.makedirs(d, exist_ok=True)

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

PROJECT_DIR = find_in_input({'models', 'datasets', 'training'})
if not PROJECT_DIR:
    for slug in ['skin-analyzer-project', 'skin-analyser-project']:
        for base in ['/kaggle/input/datasets/shishiradhikari11', '/kaggle/input']:
            c = f'{base}/{slug}'
            if os.path.isdir(c) and os.path.isdir(f'{c}/models'):
                PROJECT_DIR = c; break
        if PROJECT_DIR: break
if PROJECT_DIR:
    sys.path.insert(0, PROJECT_DIR)
    print(f'Project: {PROJECT_DIR}')
else:
    print('[WARN] Project not found — segmentation training will still work.')
os.chdir(WORKING_DIR)
print('Setup done.')
"""

CELL2 = r"""# ── Cell 2: Install ───────────────────────────────────────────
import subprocess, sys
pkgs = [
    'segmentation-models-pytorch',
    'albumentations>=1.3.0',
    'timm',
    'opencv-python-headless',
]
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
import segmentation_models_pytorch as smp
print(f'SMP version: {smp.__version__}')
print('Dependencies ready.')
"""

CELL3 = r"""# ── Cell 3: Prepare segmentation data ────────────────────────
import os, sys, cv2, numpy as np, shutil
from pathlib import Path
from tqdm import tqdm

TRAIN_IMG = f'{DATA_DIR}/train/images'
TRAIN_MSK = f'{DATA_DIR}/train/masks'
VAL_IMG   = f'{DATA_DIR}/val/images'
VAL_MSK   = f'{DATA_DIR}/val/masks'

def count(d): return len(os.listdir(d)) if os.path.isdir(d) else 0

if count(TRAIN_IMG) > 100 and count(VAL_MSK) > 0:
    print(f'Data ready: {count(TRAIN_IMG)} train / {count(VAL_IMG)} val images.')
else:
    print('Preparing segmentation data from CelebAMask-HQ...')

    # Find CelebAMask-HQ image directory
    celeb_img_dir  = None
    celeb_mask_dir = None
    for root, dirs, files in os.walk('/kaggle/input'):
        if root.count('/') - '/kaggle/input'.count('/') > 5:
            dirs[:] = []
            continue
        if 'CelebA-HQ-img' in dirs:
            celeb_img_dir  = os.path.join(root, 'CelebA-HQ-img')
            anno = os.path.join(root, 'CelebAMask-HQ-mask-anno')
            if os.path.isdir(anno):
                celeb_mask_dir = anno
            break
        # Also accept flat jpg directories named celebahq or similar
        if any(f.endswith('.jpg') for f in files[:5]):
            if any(k in root.lower() for k in ['celeba', 'celebahq', 'celeb-hq']):
                celeb_img_dir = root; break

    if not celeb_img_dir:
        raise RuntimeError(
            'CelebAMask-HQ not found.\n'
            'Add a dataset containing CelebA-HQ-img/ folder via right sidebar.\n'
            'Search Kaggle for: celebahq-img or celebamaskhq')

    print(f'Images:  {celeb_img_dir}')
    print(f'Masks:   {celeb_mask_dir}')

    img_files = sorted(Path(celeb_img_dir).glob('*.jpg'))[:5000]  # use 5k for speed
    print(f'Using {len(img_files)} images')

    np.random.seed(42)
    idx = np.random.permutation(len(img_files))
    n_val  = int(len(idx) * 0.15)
    val_ids = set(idx[:n_val].tolist())

    for d in [TRAIN_IMG, TRAIN_MSK, VAL_IMG, VAL_MSK]:
        os.makedirs(d, exist_ok=True)

    CELEB_PARTS = ['skin', 'nose', 'l_brow', 'r_brow', 'l_eye', 'r_eye']
    skipped = 0

    for i, img_path in enumerate(tqdm(img_files, desc='Building masks')):
        img_id   = int(img_path.stem)
        split    = 'val' if i in val_ids else 'train'
        img_dir  = TRAIN_IMG if split == 'train' else VAL_IMG
        msk_dir  = TRAIN_MSK if split == 'train' else VAL_MSK

        img = cv2.imread(str(img_path))
        if img is None: skipped += 1; continue
        h, w = img.shape[:2]

        # Load part masks
        parts = {}
        if celeb_mask_dir:
            folder_id = img_id // 2000
            part_dir  = Path(celeb_mask_dir) / str(folder_id)
            for part in CELEB_PARTS:
                p = part_dir / f'{img_id:05d}_{part}.png'
                if p.exists():
                    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        parts[part] = (m > 128).astype(np.uint8)

        # Build T-zone mask: 0=bg, 1=t-zone, 2=general-oily
        output = np.zeros((h, w), dtype=np.uint8)
        skin = parts.get('skin', np.zeros((h, w), np.uint8))
        nose = parts.get('nose', np.zeros((h, w), np.uint8))

        if skin.shape != (h, w):
            skin = cv2.resize(skin, (w, h), interpolation=cv2.INTER_NEAREST)
        if nose.shape != (h, w):
            nose = cv2.resize(nose, (w, h), interpolation=cv2.INTER_NEAREST)

        skin_coords = np.where(skin > 0)
        if len(skin_coords[0]) == 0:
            # Fallback: proportional T-zone on whole image
            output[int(h*0.05):int(h*0.35), int(w*0.15):int(w*0.85)] = 1
            output[int(h*0.35):int(h*0.70), int(w*0.38):int(w*0.62)] = 1
        else:
            y_min, y_max = int(skin_coords[0].min()), int(skin_coords[0].max())
            fh = y_max - y_min
            forehead_end = y_min + int(fh * 0.35)
            forehead = np.zeros_like(skin)
            forehead[y_min:forehead_end, :] = skin[y_min:forehead_end, :]
            t_zone   = np.clip(forehead + nose, 0, 1)
            gen_mask = np.zeros_like(skin)
            gen_mask[y_min + int(fh*0.35):, :] = skin[y_min + int(fh*0.35):, :]
            general  = np.clip(gen_mask - t_zone, 0, 1)
            output[t_zone > 0]   = 1
            output[general > 0]  = 2

        if (output > 0).sum() < 100: skipped += 1; continue

        dst_img = f'{img_dir}/{img_path.name}'
        dst_msk = f'{msk_dir}/{img_path.stem}_mask.png'
        if not os.path.exists(dst_img):
            try:    os.symlink(str(img_path), dst_img)
            except: shutil.copy2(str(img_path), dst_img)
        cv2.imwrite(dst_msk, output)

    print(f'Done. Skipped: {skipped}')
    print(f'train: {count(TRAIN_IMG)} imgs / {count(TRAIN_MSK)} masks')
    print(f'val:   {count(VAL_IMG)} imgs / {count(VAL_MSK)} masks')

print(f'\nFinal — train: {count(TRAIN_IMG)} | val: {count(VAL_IMG)}')
"""

CELL4 = r"""# ── Cell 4: Build model + resume check ───────────────────────
import os
import segmentation_models_pytorch as smp
import torch

os.chdir(WORKING_DIR)

# U-Net++ with EfficientNet-B4 (same as SAM2 fallback in models/sam2_segmentation.py)
model = smp.UnetPlusPlus(
    encoder_name='efficientnet-b4',
    encoder_weights='imagenet',
    in_channels=3,
    classes=3,
)
model = model.cuda()
print(f'Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M')

# Resume check
RESUME_CKPT = None
FINAL_CKPT  = f'{CKPT_DIR}/seg_unetpp_best.pt'

for ckpt in [FINAL_CKPT, f'{CKPT_DIR}/seg_unetpp_last.pt']:
    if os.path.exists(ckpt):
        RESUME_CKPT = ckpt; break

if not RESUME_CKPT:
    for root, _, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith('.pt') and ('seg' in f.lower() or 'unet' in f.lower()):
                RESUME_CKPT = os.path.join(root, f); break
        if RESUME_CKPT: break

if RESUME_CKPT:
    state = torch.load(RESUME_CKPT, map_location='cuda')
    if 'model_state' in state:
        model.load_state_dict(state['model_state'])
        START_EPOCH = state.get('epoch', 0) + 1
    else:
        model.load_state_dict(state)
        START_EPOCH = 0
    print(f'Resumed from: {RESUME_CKPT}  (epoch {START_EPOCH})')
else:
    START_EPOCH = 0
    print('Fresh start from ImageNet weights.')
"""

CELL5 = r"""# ── Cell 5: Dataset + DataLoader ─────────────────────────────
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SegDataset(Dataset):
    def __init__(self, img_dir, msk_dir, transform=None):
        self.imgs = sorted([f for f in os.listdir(img_dir)
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.transform = transform

    def __len__(self): return len(self.imgs)

    def __getitem__(self, idx):
        fn   = self.imgs[idx]
        img  = cv2.imread(os.path.join(self.img_dir, fn))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        stem = os.path.splitext(fn)[0]
        msk  = cv2.imread(os.path.join(self.msk_dir, f'{stem}_mask.png'),
                          cv2.IMREAD_GRAYSCALE)
        if msk is None:
            msk = np.zeros(img.shape[:2], dtype=np.uint8)
        if self.transform:
            out = self.transform(image=img, mask=msk)
            img, msk = out['image'], out['mask']
        return img, msk.long()

train_tf = A.Compose([
    A.RandomResizedCrop(512, 512, scale=(0.7, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.5),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])
val_tf = A.Compose([
    A.Resize(512, 512),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

train_ds = SegDataset(f'{DATA_DIR}/train/images', f'{DATA_DIR}/train/masks', train_tf)
val_ds   = SegDataset(f'{DATA_DIR}/val/images',   f'{DATA_DIR}/val/masks',   val_tf)
train_dl = DataLoader(train_ds, batch_size=8, shuffle=True,  num_workers=2, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

print(f'Train: {len(train_ds)} images | Val: {len(val_ds)} images')
print(f'Train batches: {len(train_dl)} | Val batches: {len(val_dl)}')
"""

CELL6 = r"""# ── Cell 6: Train (80 epochs, resume-aware) ──────────────────
import os, torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

os.chdir(WORKING_DIR)

FINAL_CKPT = f'{CKPT_DIR}/seg_unetpp_best.pt'
LAST_CKPT  = f'{CKPT_DIR}/seg_unetpp_last.pt'
TOTAL_EPOCHS = 80

if os.path.exists(FINAL_CKPT) and START_EPOCH == 0:
    print(f'Training already complete: {FINAL_CKPT}')
else:
    ce_loss  = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

    # Advance scheduler if resuming
    for _ in range(START_EPOCH):
        scheduler.step()

    best_iou  = 0.0
    patience_count = 0
    PATIENCE  = 15

    for epoch in range(START_EPOCH, TOTAL_EPOCHS):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for imgs, msks in train_dl:
            imgs, msks = imgs.cuda(), msks.cuda()
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = ce_loss(preds, msks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # ── Validate ──
        model.eval()
        iou_sum = torch.zeros(3).cuda()
        with torch.no_grad():
            for imgs, msks in val_dl:
                imgs, msks = imgs.cuda(), msks.cuda()
                preds = model(imgs).argmax(1)
                for c in range(3):
                    inter = ((preds == c) & (msks == c)).sum().float()
                    union = ((preds == c) | (msks == c)).sum().float()
                    if union > 0:
                        iou_sum[c] += inter / union
        miou = (iou_sum / len(val_dl)).mean().item()

        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        print(f'Epoch {epoch+1:3d}/{TOTAL_EPOCHS} | loss {train_loss:.4f} | mIoU {miou:.4f} | lr {lr:.2e}')

        # Save last checkpoint every epoch
        torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'miou': miou}, LAST_CKPT)

        # Save best
        if miou > best_iou:
            best_iou = miou
            patience_count = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'miou': miou}, FINAL_CKPT)
            print(f'  ✓ Best mIoU: {best_iou:.4f}')
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f'Early stopping at epoch {epoch+1} (no improvement for {PATIENCE} epochs)')
                break

    print(f'\nTraining done. Best mIoU: {best_iou:.4f}  (target >0.85)')
"""

CELL7 = r"""# ── Cell 7: Evaluate + save to Output tab ────────────────────
import os, torch, shutil

os.chdir(WORKING_DIR)
FINAL_CKPT = f'{CKPT_DIR}/seg_unetpp_best.pt'
LAST_CKPT  = f'{CKPT_DIR}/seg_unetpp_last.pt'
OUTPUT_PT  = f'{WORKING_DIR}/seg_unetpp_final.pt'

best = (FINAL_CKPT if os.path.exists(FINAL_CKPT) else
        LAST_CKPT  if os.path.exists(LAST_CKPT)  else None)

if not best:
    print('No checkpoint found — run Cell 6.')
else:
    ckpt = torch.load(best, map_location='cuda')
    if 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
        print(f'Best mIoU from training: {ckpt.get("miou", "N/A"):.4f}')

    model.eval()
    iou_sum = torch.zeros(3).cuda()
    with torch.no_grad():
        for imgs, msks in val_dl:
            imgs, msks = imgs.cuda(), msks.cuda()
            preds = model(imgs).argmax(1)
            for c in range(3):
                inter = ((preds == c) & (msks == c)).sum().float()
                union = ((preds == c) | (msks == c)).sum().float()
                if union > 0:
                    iou_sum[c] += inter / union
    ious = (iou_sum / len(val_dl))
    print(f'\n=== EVALUATION ===')
    print(f'IoU background: {ious[0]:.4f}')
    print(f'IoU T-zone:     {ious[1]:.4f}')
    print(f'IoU General:    {ious[2]:.4f}')
    print(f'mIoU:           {ious.mean():.4f}  (target >0.85)')

    shutil.copy2(best, OUTPUT_PT)
    print(f'\nSaved: {OUTPUT_PT}  ({os.path.getsize(OUTPUT_PT)/1e6:.1f} MB)')
    print('Find it in the Output tab after Save Version completes.')
"""

def make_code(src):
    return {'cell_type': 'code', 'metadata': {}, 'outputs': [],
            'execution_count': None, 'source': src}

def make_md(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src}

nb = {
    'nbformat': 4, 'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12.0'}
    },
    'cells': [
        make_md(MARKDOWN_HEADER),
        make_code(CELL1),
        make_code(CELL2),
        make_code(CELL3),
        make_code(CELL4),
        make_code(CELL5),
        make_code(CELL6),
        make_code(CELL7),
    ]
}

out = r'c:\skin analyser\colab\02_train_segmentation_sam2.ipynb'
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f'Written {len(nb["cells"])} cells to {out}')
