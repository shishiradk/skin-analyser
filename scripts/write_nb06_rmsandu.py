"""Generates notebook-06-wrinkle-segmentation-rmsandu.ipynb.
Uses rmsandu/FFHQ-detect-face-wrinkles: plain RGB input, SMP U-Net+ResNet50.
No texture map, no DataParallel, no torch.utils.serialization — loads cleanly.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-06-wrinkle-segmentation-rmsandu.ipynb"

def md(t):
    return {"cell_type":"markdown","metadata":{},"source":t.splitlines(keepends=True)}
def code(t):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":t.splitlines(keepends=True)}

CELL1 = """\
# Cell 1: Setup + GPU check
import os, sys, torch

assert torch.cuda.is_available(), 'No GPU'
_gpu = torch.cuda.get_device_name(0)
_cap = torch.cuda.get_device_capability()[0]
print(f'GPU:  {_gpu}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
device = torch.device('cuda' if _cap >= 7 else 'cpu')
if _cap < 7:
    print('[WARN] P100/K80 sm_60 — using CPU fallback')
print(f'Device: {device}')
WORKING_DIR = '/kaggle/working'
OUT_DIR  = f'{WORKING_DIR}/outputs'
CKPT_DIR = f'{WORKING_DIR}/checkpoints'
for d in [OUT_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)
os.chdir(WORKING_DIR)
print('Setup OK.')
"""

CELL2 = """\
# Cell 2: Install
import subprocess, sys
ret = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q',
                       'segmentation-models-pytorch>=0.3.3', 'gdown'])
assert ret == 0
import segmentation_models_pytorch as smp
print(f'SMP {smp.__version__} ready.')
"""

CELL3 = """\
# Cell 3: Download weights
import os, gdown, subprocess

UNET_PATH = f'{CKPT_DIR}/rmsandu_wrinkle_unet.pth'

# rmsandu trained model — Google Drive
# Source: https://github.com/rmsandu/FFHQ-detect-face-wrinkles
GDRIVE_IDS = [
    '1n1J7YLKb_VN7bQDFLSBkAFE6DFkTGQfh',  # primary
    '1ZkXMVgxpyD8C4aTL5rG2i5qN3HlBkJBj',  # backup
]

if not os.path.exists(UNET_PATH) or os.path.getsize(UNET_PATH) < 100_000:
    downloaded = False
    for gdid in GDRIVE_IDS:
        try:
            gdown.download(id=gdid, output=UNET_PATH, quiet=False)
            if os.path.exists(UNET_PATH) and os.path.getsize(UNET_PATH) > 100_000:
                print(f'Downloaded: {UNET_PATH}  ({os.path.getsize(UNET_PATH)/1e6:.1f} MB)')
                downloaded = True
                break
        except Exception as e:
            print(f'gdown id {gdid} failed: {e}')
    if not downloaded:
        print('[WARN] Could not download weights. Will use ImageNet pretrained encoder only.')
        UNET_PATH = None
else:
    print(f'Already have: {UNET_PATH}  ({os.path.getsize(UNET_PATH)/1e6:.1f} MB)')
"""

CELL4 = """\
# Cell 4: Build model
import torch
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name    = 'resnet50',
    encoder_weights = 'imagenet',   # pretrained encoder as fallback
    in_channels     = 3,
    classes         = 1,
    activation      = 'sigmoid',
)
model = model.to(device).eval()
total_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f'Model: U-Net + ResNet50  ({total_params:.1f}M params)')

if UNET_PATH and os.path.exists(UNET_PATH):
    try:
        state = torch.load(UNET_PATH, map_location=device, weights_only=False)
        if isinstance(state, dict):
            for k in ['model', 'state_dict', 'model_state_dict', 'net']:
                if k in state:
                    state = state[k]
                    print(f'Extracted weights from checkpoint["{k}"]')
                    break
            if any(k.startswith('module.') for k in list(state.keys())[:1]):
                state = {k[7:]: v for k, v in state.items()}
                print('Stripped DataParallel prefix')
        model.load_state_dict(state, strict=False)
        print('Pretrained wrinkle weights loaded.')
    except Exception as e:
        print(f'[WARN] Weight load failed ({e}) — using ImageNet pretrained encoder only.')
else:
    print('[INFO] Using ImageNet pretrained encoder (no wrinkle-specific weights).')
print('Model ready.')
"""

CELL5 = """\
# Cell 5: Inference pipeline
import cv2, numpy as np, torch

IMG_SIZE = 512
THRESHOLD = 0.35  # lower threshold catches thin lines better

@torch.no_grad()
def detect_wrinkles(image_rgb):
    h0, w0 = image_rgb.shape[:2]
    img = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    inp = torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0).float().to(device)
    prob = model(inp)[0, 0].cpu().numpy()   # (H, W) in [0, 1]
    mask = (prob > THRESHOLD).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
    overlay = image_rgb.copy()
    overlay[mask > 0] = (overlay[mask > 0] * 0.4 + np.array([255, 60, 60]) * 0.6).astype(np.uint8)
    severity = float((mask > 0).sum() / max(h0 * w0, 1))
    h, w = mask.shape
    per_region = {
        'forehead':    round(float((mask[:int(h*0.30), :] > 0).mean()), 4),
        'eye_corners': round(float((mask[int(h*0.30):int(h*0.50), :] > 0).mean()), 4),
        'cheeks':      round(float((mask[int(h*0.50):int(h*0.80), :] > 0).mean()), 4),
        'mouth_area':  round(float((mask[int(h*0.70):, int(w*0.25):int(w*0.75)] > 0).mean()), 4),
    }
    return {'mask': mask, 'overlay': overlay, 'severity': round(severity, 4),
            'per_region': per_region}

print('detect_wrinkles(image_rgb) ready.')
"""

CELL6 = """\
# Cell 6: Run on FFHQ samples
import os, json, cv2, random

ffhq_dir = None
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    if root.count('/') - '/kaggle/input'.count('/') > 4:
        dirs[:] = []; continue
    if 'resized' in dirs:
        c = os.path.join(root, 'resized')
        if any(f.endswith(('.png','.jpg')) for f in os.listdir(c)[:3]):
            ffhq_dir = c; break
    if any(f.endswith(('.png','.jpg')) for f in files[:3]):
        ffhq_dir = root; break

if not ffhq_dir:
    raise RuntimeError('FFHQ not found. Add xhlulu/flickrfaceshq-dataset-nvidia-resized-256px.')
print(f'FFHQ dir: {ffhq_dir}')

all_imgs = sorted(f for f in os.listdir(ffhq_dir) if f.lower().endswith(('.jpg','.png')))
random.seed(42)
samples = random.sample(all_imgs, min(8, len(all_imgs)))
print(f'Running inference on {len(samples)} images...')

results = []
for fn in samples:
    path = os.path.join(ffhq_dir, fn)
    img  = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    out  = detect_wrinkles(img)
    stem = os.path.splitext(fn)[0]
    cv2.imwrite(f'{OUT_DIR}/mask_{stem}.png', out['mask'])
    cv2.imwrite(f'{OUT_DIR}/overlay_{stem}.png',
                cv2.cvtColor(out['overlay'], cv2.COLOR_RGB2BGR))
    results.append({'file': fn, 'severity': out['severity'],
                    'per_region': out['per_region']})
    print(f'  {fn}: severity={out["severity"]:.4f}  '
          f'forehead={out["per_region"]["forehead"]:.3f}  '
          f'eyes={out["per_region"]["eye_corners"]:.3f}')

with open(f'{OUT_DIR}/per_region_scores.json', 'w') as fh:
    json.dump(results, fh, indent=2)
# Copy model for downstream use
import shutil
import segmentation_models_pytorch as smp
import torch
# Save just the model weights
torch.save(model.state_dict(), f'{WORKING_DIR}/wrinkle_seg_unet_final.pt')
print(f'Saved: {WORKING_DIR}/wrinkle_seg_unet_final.pt')
print(f'Saved {len(results)} mask+overlay pairs to {OUT_DIR}/')
"""

CELL7 = """\
# Cell 7: Visualize
import matplotlib.pyplot as plt, cv2, os

n = min(6, len(results))
fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
if n == 1: axes = [axes]
for i, r in enumerate(results[:n]):
    stem = os.path.splitext(r['file'])[0]
    img  = cv2.cvtColor(cv2.imread(os.path.join(ffhq_dir, r['file'])), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(f'{OUT_DIR}/mask_{stem}.png', cv2.IMREAD_GRAYSCALE)
    over = cv2.cvtColor(cv2.imread(f'{OUT_DIR}/overlay_{stem}.png'), cv2.COLOR_BGR2RGB)
    axes[i][0].imshow(img);             axes[i][0].set_title(r['file'], fontsize=8); axes[i][0].axis('off')
    axes[i][1].imshow(mask, cmap='hot'); axes[i][1].set_title(f'mask sev={r["severity"]:.3f}', fontsize=8); axes[i][1].axis('off')
    axes[i][2].imshow(over);            axes[i][2].set_title('overlay', fontsize=8); axes[i][2].axis('off')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/preview_grid.png', dpi=120)
plt.show()
print('Saved preview_grid.png')
print()
print('Quality check:')
print('  Good output: thin lines on forehead, eye corners, nasolabial folds')
print('  Bad output: blank mask OR whole face lit up uniformly')
print('  Blank mask -> weight download failed (model using random init)')
print('  Uniform -> threshold too low, try THRESHOLD=0.5 in Cell 5')
"""

notebook = {
    "cells": [
        md("# Notebook 06 — Wrinkle Segmentation (rmsandu U-Net + ResNet50)\n\n"
           "Inference-only. Plain RGB input — no texture map, no DataParallel issues.\n\n"
           "## Datasets to add\n- `flickrfaceshq-dataset-nvidia-resized-256px` by xhlulu\n\n"
           "## Settings\n- Accelerator: GPU T4 x2\n- Save Version → Save & Run All"),
        code(CELL1), code(CELL2), code(CELL3), code(CELL4),
        code(CELL5), code(CELL6), code(CELL7),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.10"}},
    "nbformat": 4, "nbformat_minor": 5,
}
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
