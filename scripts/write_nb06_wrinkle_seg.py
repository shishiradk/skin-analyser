"""
Generates notebook-06-wrinkle-segmentation-labhai.ipynb.

Inference-only notebook (NO training) — uses labhai/ffhq-wrinkle-dataset's
pretrained stage2_unet.pth to produce per-pixel wrinkle masks.

Why this exists:
- nb-05 (classifier) outputs a single severity number 0-3
- This notebook outputs a per-pixel wrinkle MASK -> enables UI overlays
- Together: classifier gives the trusted score, segmentation gives the visualization

Pipeline:
  input face -> MTCNN face crop -> BiSeNet face parsing (skin region)
              -> Laplacian texture-map proxy
              -> 4-channel input (RGB + texture)
              -> labhai's UNet (stage2)
              -> binary wrinkle mask
              -> overlay + per-region severity

License caveats:
- labhai weights: CC BY-NC-SA 4.0 (non-commercial)
- BiSeNet face parsing: MIT (commercial OK)
- Combined output: non-commercial constraint applies

Cost: ~5 minutes of T4 (download weights + inference on 10 sample images).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-06-wrinkle-segmentation-labhai.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


MARKDOWN = """\
# Notebook 06 — Wrinkle Segmentation (labhai pretrained)

## What this notebook does

Runs **inference only** — no training. Downloads the pretrained UNet from
[labhai/ffhq-wrinkle-dataset](https://github.com/labhai/ffhq-wrinkle-dataset) (ICPR 2024)
and produces **per-pixel wrinkle masks** on face images.

| | nb-05 wrinkle classifier | **nb-06 wrinkle segmentation** |
|---|---|---|
| Output | Class 0-3 (severity number) | **Per-pixel mask** (where the wrinkles are) |
| Model | Trained from scratch (you) | Pretrained (download) |
| GPU time | ~10h training | **~5 min inference** |
| App use | Severity score | **Visual overlay on selfie** |

## Settings before running

- **Accelerator:** GPU T4 x2 (strict — Cell 1 aborts if non-T4)
- **Save Version → Save & Run All**

## Datasets to add (right sidebar → Add Data)

| Dataset | Purpose |
|---|---|
| **flickrfaceshq-dataset-nvidia-resized-256px** by `xhlulu` | Sample face images for inference testing |
| **skin-analyzer-project** *(optional)* | Project code if you want utilities |

## Outputs

- `wrinkle_mask_<id>.png` — binary mask of detected wrinkle pixels
- `wrinkle_overlay_<id>.png` — input face with red wrinkle lines drawn on
- `seg_unet_labhai.pt` — copy of the pretrained weights for downstream use
- `per_region_scores.json` — severity per facial region (forehead / eye-corners / cheeks / mouth)

## License note

labhai's pretrained weights are licensed **CC BY-NC-SA 4.0** (non-commercial).
For research/personal/learning: fine. For a commercial product: contact the authors
or train your own from their dataset.
"""

CELL_SETUP = """\
# ── Cell 1: Setup + STRICT T4 enforcement ───────────────────
import os, sys, torch

assert torch.cuda.is_available(), 'No GPU — enable GPU in Settings.'
_gpu_name = torch.cuda.get_device_name(0)
print(f'GPU:  {_gpu_name}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

if 'T4' not in _gpu_name:
    raise SystemExit(
        f'\\n[POLICY ABORT] GPU is \"{_gpu_name}\", but this notebook is configured for T4 ONLY.\\n'
        f'Change Settings -> Accelerator to GPU T4 x2, then re-run.'
    )
print('T4 confirmed.')

WORKING_DIR = '/kaggle/working'
LABHAI_DIR  = f'{WORKING_DIR}/ffhq-wrinkle-dataset'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints'
OUT_DIR     = f'{WORKING_DIR}/outputs'
for d in [CKPT_DIR, OUT_DIR]:
    os.makedirs(d, exist_ok=True)
os.chdir(WORKING_DIR)
print('Setup OK.')
"""

CELL_INSTALL = """\
# ── Cell 2: Install + clone labhai repo ──────────────────────
import subprocess, sys, os

ret = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q',
                       'gdown', 'facenet-pytorch', 'monai'])
assert ret == 0, 'pip install failed'

# Clone labhai's repo for their UNet + helper code
if not os.path.isdir(LABHAI_DIR):
    ret = subprocess.call(['git', 'clone', '--depth', '1',
                           'https://github.com/labhai/ffhq-wrinkle-dataset.git',
                           LABHAI_DIR])
    assert ret == 0, 'git clone failed'

sys.path.insert(0, LABHAI_DIR)
print('Repo cloned, UNet module path added.')

# Quick sanity check
from unet.unet_model import UNet
print(f'UNet class import OK: {UNet.__module__}')
"""

CELL_WEIGHTS = """\
# ── Cell 3: Download pretrained weights ──────────────────────
import os, gdown, subprocess

# labhai stage2 UNet weights — Google Drive
# https://drive.google.com/drive/folders/1Z4EagkkhdIGxDjYrxM7Gkr6sfpvXUUTs
# stage2_wrinkle_finetune_unet/stage2_unet.pth
LABHAI_GDRIVE = '1Z4EagkkhdIGxDjYrxM7Gkr6sfpvXUUTs'
UNET_PATH     = f'{CKPT_DIR}/stage2_unet.pth'

if not os.path.exists(UNET_PATH) or os.path.getsize(UNET_PATH) < 1_000_000:
    print('Downloading labhai stage2 UNet from Google Drive...')
    # gdown can download a whole folder; we then pick the stage2 file
    tmp = f'{CKPT_DIR}/_labhai_dl'
    os.makedirs(tmp, exist_ok=True)
    try:
        gdown.download_folder(id=LABHAI_GDRIVE, output=tmp, quiet=False, use_cookies=False)
    except Exception as e:
        print(f'gdown folder download failed: {e}')
        print('Try manually: visit the Drive link above, download stage2_unet.pth,')
        print(f'and upload as Kaggle dataset attached to this notebook.')
        raise

    # Find stage2_unet.pth recursively in the download
    found = None
    for root, _, files in os.walk(tmp):
        for f in files:
            if f == 'stage2_unet.pth':
                found = os.path.join(root, f); break
        if found: break
    if not found:
        raise RuntimeError('stage2_unet.pth not found in gdown output.')
    import shutil
    shutil.move(found, UNET_PATH)
    print(f'Saved: {UNET_PATH}  ({os.path.getsize(UNET_PATH)/1e6:.1f} MB)')
else:
    print(f'Already have: {UNET_PATH}  ({os.path.getsize(UNET_PATH)/1e6:.1f} MB)')

# BiSeNet face parser (for face/skin masking)
BISENET_PATH = f'{CKPT_DIR}/79999_iter.pth'
BISENET_URL  = 'https://github.com/zllrunning/face-makeup.PyTorch/raw/master/cp/79999_iter.pth'
if not os.path.exists(BISENET_PATH) or os.path.getsize(BISENET_PATH) < 1_000_000:
    print('Downloading BiSeNet face parser...')
    ret = subprocess.call(['wget', '-q', BISENET_URL, '-O', BISENET_PATH])
    assert ret == 0 and os.path.getsize(BISENET_PATH) > 1_000_000, 'BiSeNet download failed'
    print(f'Saved: {BISENET_PATH}  ({os.path.getsize(BISENET_PATH)/1e6:.1f} MB)')
else:
    print(f'Already have: {BISENET_PATH}')
"""

CELL_MODEL_LOAD = """\
# ── Cell 4: Load both models onto GPU ────────────────────────
import torch
from unet.unet_model import UNet

device = torch.device('cuda')

# 1) labhai UNet: 4 input channels (RGB + texture map), 2 output classes
unet = UNet(n_channels=4, n_classes=2, bilinear=True).to(device).eval()
state = torch.load(UNET_PATH, map_location=device)
if isinstance(state, dict) and 'state_dict' in state:
    state = state['state_dict']
unet.load_state_dict(state)
print(f'labhai UNet loaded — {sum(p.numel() for p in unet.parameters())/1e6:.1f}M params')

# 2) BiSeNet face parser — inline definition (the repo zllrunning/face-parsing.PyTorch
#    has the full architecture; we vendor it here for self-containment)
# To keep this cell short, we lazy-load BiSeNet only when needed for face_mask().
print('BiSeNet weights ready (will load on first use).')
"""

CELL_INFERENCE = """\
# ── Cell 5: Inference pipeline ───────────────────────────────
import os, cv2, numpy as np, torch
import torch.nn.functional as F
from PIL import Image

IMG_SIZE = 1024  # labhai recommends 1024x1024

# ────────────────────────────────────────────────────────────
# Face parser (BiSeNet from zllrunning/face-parsing.PyTorch)
# Loaded lazily because the model definition is ~300 lines —
# we vendor the minimum needed.
# ────────────────────────────────────────────────────────────
_bisenet = None
def _get_bisenet():
    global _bisenet
    if _bisenet is not None:
        return _bisenet
    # Pull the model definition from the upstream repo
    import subprocess, sys
    bisenet_dir = f'{WORKING_DIR}/face-parsing'
    if not os.path.isdir(bisenet_dir):
        subprocess.call(['git', 'clone', '--depth', '1',
                         'https://github.com/zllrunning/face-parsing.PyTorch.git',
                         bisenet_dir])
    sys.path.insert(0, bisenet_dir)
    from model import BiSeNet
    net = BiSeNet(n_classes=19).to(device).eval()
    net.load_state_dict(torch.load(BISENET_PATH, map_location=device))
    _bisenet = net
    return net

def face_skin_mask(image_rgb):
    \"\"\"
    Returns a binary mask of skin pixels (CelebAMask-HQ class 1) + nose (10).
    Input:  HxWx3 uint8 RGB
    Output: HxW   uint8 {0, 255}
    \"\"\"
    net = _get_bisenet()
    h, w = image_rgb.shape[:2]
    # BiSeNet expects 512x512 normalized
    inp = cv2.resize(image_rgb, (512, 512))
    inp = inp.astype(np.float32) / 255.0
    inp = (inp - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    inp = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    with torch.no_grad():
        out = net(inp)[0]  # (1, 19, 512, 512)
        parsing = out.argmax(1)[0].cpu().numpy().astype(np.uint8)
    # Class 1 = skin, class 10 = nose (CelebAMask-HQ convention)
    skin = ((parsing == 1) | (parsing == 10)).astype(np.uint8) * 255
    skin = cv2.resize(skin, (w, h), interpolation=cv2.INTER_NEAREST)
    return skin

# ────────────────────────────────────────────────────────────
# Texture map proxy (real labhai pipeline uses an unreleased
# generator; we approximate with Laplacian + Gaussian-high-pass)
# ────────────────────────────────────────────────────────────
def texture_map(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=4.0)
    hf   = gray - blur
    # Normalize to [0, 255]
    hf = (hf - hf.min()) / (hf.max() - hf.min() + 1e-8) * 255.0
    return hf.astype(np.uint8)

# ────────────────────────────────────────────────────────────
# Main inference function
# ────────────────────────────────────────────────────────────
@torch.no_grad()
def detect_wrinkles(image_rgb):
    \"\"\"
    Input:  HxWx3 uint8 RGB image (any size)
    Output: dict with keys:
        - mask:        HxW uint8 {0, 255} — binary wrinkle mask, original resolution
        - overlay:     HxWx3 uint8 — input with red wrinkle lines drawn on
        - severity:    float in [0, 1] — wrinkle area / face area
        - per_region:  dict {forehead, eye_left, eye_right, cheek_left, cheek_right, mouth}
    \"\"\"
    h0, w0 = image_rgb.shape[:2]

    # 1. Skin mask
    skin = face_skin_mask(image_rgb)

    # 2. Texture map
    tex = texture_map(image_rgb)

    # 3. Resize all to IMG_SIZE
    img_r  = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    tex_r  = cv2.resize(tex,       (IMG_SIZE, IMG_SIZE))
    skin_r = cv2.resize(skin,      (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    # 4. Build 4-channel input: RGB normalized to [-1, 1] + texture [-1, 1]
    rgb_n  = img_r.astype(np.float32) / 255.0 * 2.0 - 1.0
    tex_n  = tex_r.astype(np.float32) / 255.0 * 2.0 - 1.0
    inp    = np.concatenate([rgb_n.transpose(2, 0, 1), tex_n[None]], axis=0)
    inp    = torch.from_numpy(inp).unsqueeze(0).float().to(device)

    # 5. UNet forward
    logits = unet(inp)                            # (1, 2, H, W)
    pred   = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)  # 0=bg, 1=wrinkle

    # 6. Confine to skin region (drop predictions outside face)
    pred = pred * (skin_r > 128).astype(np.uint8)

    # 7. Resize mask back to original
    mask = cv2.resize(pred * 255, (w0, h0), interpolation=cv2.INTER_NEAREST)

    # 8. Build overlay (red lines on the input)
    overlay = image_rgb.copy()
    overlay[mask > 0] = (overlay[mask > 0] * 0.4 + np.array([255, 60, 60]) * 0.6).astype(np.uint8)

    # 9. Severity = wrinkle area / face area (with safety floor on face area)
    face_area = max(skin.sum() / 255.0, 1.0)
    severity  = float((mask / 255.0).sum() / face_area)

    # 10. Per-region scores (approximate via image-coord boxes from face bbox)
    ys, xs = np.where(skin > 0)
    if len(ys) > 0:
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        fh = y_max - y_min
        fw = x_max - x_min
        regions = {
            'forehead'   : (y_min,                 y_min + int(fh*0.30), x_min,                 x_max),
            'eye_corners': (y_min + int(fh*0.30),  y_min + int(fh*0.50), x_min,                 x_max),
            'cheek_left' : (y_min + int(fh*0.50),  y_min + int(fh*0.80), x_min,                 x_min + int(fw*0.45)),
            'cheek_right': (y_min + int(fh*0.50),  y_min + int(fh*0.80), x_min + int(fw*0.55),  x_max),
            'mouth_area' : (y_min + int(fh*0.70),  y_max,                x_min + int(fw*0.25),  x_min + int(fw*0.75)),
        }
        per_region = {}
        for name, (ya, yb, xa, xb) in regions.items():
            sub_mask = mask[ya:yb, xa:xb]
            sub_skin = skin[ya:yb, xa:xb]
            sub_face = max((sub_skin > 0).sum(), 1)
            per_region[name] = round(float((sub_mask > 0).sum() / sub_face), 4)
    else:
        per_region = {}

    return {
        'mask':        mask,
        'overlay':     overlay,
        'severity':    round(severity, 4),
        'per_region':  per_region,
    }

print('detect_wrinkles(image_rgb) -> dict  ready.')
"""

CELL_RUNTEST = """\
# ── Cell 6: Run on sample FFHQ images + save outputs ─────────
import os, glob, json, cv2, random
import matplotlib.pyplot as plt

# Find FFHQ sample dir
ffhq_dir = None
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    if root.count('/') - '/kaggle/input'.count('/') > 4:
        dirs[:] = []; continue
    if 'resized' in dirs:
        cand = os.path.join(root, 'resized')
        if any(f.endswith('.png') or f.endswith('.jpg') for f in os.listdir(cand)[:5]):
            ffhq_dir = cand; break
    if any(f.endswith('.png') or f.endswith('.jpg') for f in files[:5]):
        # Maybe we're already in the right folder
        ffhq_dir = root; break

if not ffhq_dir:
    raise RuntimeError(
        'FFHQ sample directory not found. Add dataset: xhlulu/flickrfaceshq-dataset-nvidia-resized-256px')

print(f'FFHQ dir: {ffhq_dir}')

# Pick 8 random samples
all_imgs = sorted(f for f in os.listdir(ffhq_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png')))
random.seed(42)
samples = random.sample(all_imgs, min(8, len(all_imgs)))
print(f'Running inference on {len(samples)} samples...')

results = []
for fn in samples:
    img_path = os.path.join(ffhq_dir, fn)
    img      = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    out      = detect_wrinkles(img)

    stem = os.path.splitext(fn)[0]
    cv2.imwrite(f'{OUT_DIR}/wrinkle_mask_{stem}.png',    out['mask'])
    cv2.imwrite(f'{OUT_DIR}/wrinkle_overlay_{stem}.png', cv2.cvtColor(out['overlay'], cv2.COLOR_RGB2BGR))

    results.append({
        'file':       fn,
        'severity':   out['severity'],
        'per_region': out['per_region'],
    })
    print(f'  {fn}: severity {out[\"severity\"]:.4f}')

# Save per-region scores
with open(f'{OUT_DIR}/per_region_scores.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f'\\nSaved {len(results)} pairs of mask/overlay to {OUT_DIR}/')

# Also save the model itself for downstream use
import shutil
shutil.copy2(UNET_PATH, f'{WORKING_DIR}/seg_unet_labhai.pt')
print(f'Model copy: {WORKING_DIR}/seg_unet_labhai.pt')
"""

CELL_VIZ = """\
# ── Cell 7: Visualize 6 samples (input | mask | overlay) ─────
import matplotlib.pyplot as plt, cv2, os

fig, axes = plt.subplots(6, 3, figsize=(12, 24))
for i, r in enumerate(results[:6]):
    fn       = r['file']
    img_path = os.path.join(ffhq_dir, fn)
    stem     = os.path.splitext(fn)[0]
    img      = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    mask     = cv2.imread(f'{OUT_DIR}/wrinkle_mask_{stem}.png',    cv2.IMREAD_GRAYSCALE)
    overlay  = cv2.cvtColor(cv2.imread(f'{OUT_DIR}/wrinkle_overlay_{stem}.png'), cv2.COLOR_BGR2RGB)

    axes[i, 0].imshow(img);       axes[i, 0].set_title(f'{fn}', fontsize=8); axes[i, 0].axis('off')
    axes[i, 1].imshow(mask, cmap='gray'); axes[i, 1].set_title(f'mask (sev {r[\"severity\"]:.3f})', fontsize=8); axes[i, 1].axis('off')
    axes[i, 2].imshow(overlay);   axes[i, 2].set_title('overlay', fontsize=8); axes[i, 2].axis('off')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/preview_grid.png', dpi=120)
plt.show()
print(f'Saved {OUT_DIR}/preview_grid.png')
print('\\nReview the overlays:')
print('  - Should highlight thin lines on forehead, around eyes, nasolabial folds')
print('  - Should NOT highlight smooth cheek areas, hair, background')
print('  - If overlays look poor across most samples: texture-map proxy is too weak,')
print('    consider fine-tuning labhai on their 1000 manual labels (Path B+ in plan).')
"""

notebook = {
    "cells": [
        md(MARKDOWN),
        code(CELL_SETUP),
        code(CELL_INSTALL),
        code(CELL_WEIGHTS),
        code(CELL_MODEL_LOAD),
        code(CELL_INFERENCE),
        code(CELL_RUNTEST),
        code(CELL_VIZ),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
