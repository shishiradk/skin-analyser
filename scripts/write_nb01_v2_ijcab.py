"""
Generates notebook-01-acne-1class-v2-ijcab.ipynb.

What changed vs notebook-01-acne-1class-yolov8l.ipynb (v1, mAP@0.5 = 0.193):

1. **Dataset:** acne-ijcab (9,462 images, Roboflow) instead of ACNE04 (~1,457).
   - 6.5x more training data closes the data gap that capped v1.
   - All multi-class labels collapsed to class-0 ("acne") for 1-class detection.

2. **Image size:** 1024 instead of 640.
   - Acne lesions are tiny (often <8 px at 640). 1024 = 2.6x more pixels.
   - Single biggest lever for small-object detection accuracy.

3. **Batch size:** 8 (was 16). Required for 1024 imgsz on a T4 (15.6 GB).

4. **Augmentation:** copy_paste=0.5 (was 0.3), multi_scale=True (was off).
   - copy_paste +1-2 mAP on small-object datasets per YOLO docs.
   - multi_scale jitters image scale per batch — helps when lesion sizes vary.

5. **Epochs/patience:** 120/30 (was 150/50). Fits 12h T4 budget at imgsz=1024.

6. **Eval TTA:** augment=True at val time. Free +2-4 mAP at inference.

Expected mAP@0.5: 0.40-0.55 (vs v1's 0.193). Published research-grade
on clean ACNE04 is 0.73-0.84 with curated data; we won't hit that
because acne-ijcab has mixed annotation quality (mostly per-lesion,
some region-level), but we should comfortably double v1.

Datasets to add via Kaggle right sidebar -> Add Data:
- acne-ijcab-yolov8 (user-uploaded Roboflow export)
- skin-analyzer-project (optional)
- acne-yolov8-1class-checkpoint (if resuming)
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-01-acne-1class-v2-ijcab.ipynb"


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
# Notebook 01 — Acne Detection v2 (acne-ijcab + YOLO26-L)

## What's new in v2

| | v1 (current Kaggle result) | **v2 (this notebook)** |
|---|---|---|
| Dataset | ACNE04 (~1,457 images) | **acne-ijcab (9,462 images)** |
| Image size | 640 | **1024** |
| Batch size | 16 | 8 |
| copy_paste aug | 0.3 | **0.5** |
| multi_scale | off | **on** |
| Eval TTA | off | **on** |
| **Final mAP@0.5** | **0.193** | **target 0.40-0.55** |

## Datasets to add (right sidebar → Add Data)

| Dataset | Purpose |
|---|---|
| **acne-ijcab-yolov8** *(your private upload from Roboflow)* | Main training data |
| **skin-analyzer-project** | Project code (optional) |
| **acne-yolov8-1class-checkpoint** | Resume from v1 checkpoint (optional) |

## Settings before running
- **Accelerator:** GPU T4 x2 (we use one, the other sits idle)
- **Save Version → Save & Run All**

## License note

Roboflow datasets without explicit licenses default to "all rights reserved."
The `acne-ijcab` dataset has no license declared — fine for research/personal
training, but for any commercial product, contact the dataset owner ("Runner")
or use an explicitly-licensed alternative.
"""

CELL_SETUP = """\
# ── Cell 1: Setup + STRICT T4 enforcement ───────────────────
import os, sys, torch, random, shutil

assert torch.cuda.is_available(), 'No GPU — enable GPU in Settings before running.'
_gpu_name = torch.cuda.get_device_name(0)
print(f'GPU:  {_gpu_name}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

# HARD ABORT if not T4 — user policy.
# P100 (sm_60) is incompatible with current PyTorch; A100/L4/V100 also rejected to keep runs reproducible.
if 'T4' not in _gpu_name:
    raise SystemExit(
        f'\\n[POLICY ABORT] GPU is \"{_gpu_name}\", but this notebook is configured for T4 ONLY.\\n'
        f'Stop the session, change Settings -> Accelerator to GPU T4 x2, and re-run.\\n'
        f'(Kaggle sometimes assigns a different GPU when T4 quota is exhausted — wait for quota to reset.)'
    )
print('T4 confirmed — proceeding.')

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/acne'
for d in [DATA_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)

def find_in_input(markers, max_depth=4):
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base, followlinks=True):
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
                PROJECT_DIR = c
                break
        if PROJECT_DIR:
            break

if PROJECT_DIR:
    sys.path.insert(0, PROJECT_DIR)
    print(f'Project: {PROJECT_DIR}')
else:
    print('[INFO] skin-analyzer-project not added — training works without it.')

os.chdir(WORKING_DIR)
print('Cell 1 OK.')
"""

CELL_INSTALL = """\
# ── Cell 2: Install ───────────────────────────────────────────
import subprocess, sys
ret = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                       'ultralytics>=8.4.0', 'pycocotools'])
assert ret == 0, f'pip install failed (exit {ret})'
from ultralytics import YOLO, __version__
print(f'Ultralytics {__version__} ready.')
"""

CELL_DATA = """\
# ── Cell 3: Data setup (acne-ijcab Roboflow format) ──────────
import os, yaml, shutil, random

ACNE_PREP = f'{DATA_DIR}/acne_prepared_1class_v2'
TRAIN_IMG = f'{ACNE_PREP}/train/images'
VAL_IMG   = f'{ACNE_PREP}/val/images'
TRAIN_LBL = f'{ACNE_PREP}/train/labels'
VAL_LBL   = f'{ACNE_PREP}/val/labels'

def count(d):
    return len(os.listdir(d)) if os.path.isdir(d) else 0

print('=== /kaggle/input tree (depth<=4) ===')
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    rel = root[len('/kaggle/input'):].strip('/')
    depth = (rel.count('/') + 1) if rel else 0
    if depth > 4:
        dirs[:] = []; continue
    print(f"{'  ' * depth}{os.path.basename(root) or 'input'}/  [{len(dirs)} dirs, {len(files)} files]")
print('=== end tree ===\\n')

if count(TRAIN_IMG) > 100 and count(VAL_LBL) > 0:
    print(f'Data already prepared — train: {count(TRAIN_IMG)} / val: {count(VAL_IMG)}')
else:
    print('Locating acne-ijcab dataset...')

    # Roboflow YOLOv8 export structure: train/images, train/labels, valid/images, valid/labels, data.yaml
    ds_root = None
    for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
        if root.count('/') - '/kaggle/input'.count('/') > 6:
            dirs[:] = []; continue
        if 'data.yaml' in files and 'train' in dirs:
            train_imgs = os.path.join(root, 'train', 'images')
            if os.path.isdir(train_imgs):
                ds_root = root; break

    # Fallback: ACNE04 layout
    if not ds_root:
        for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
            if root.count('/') - '/kaggle/input'.count('/') > 5:
                dirs[:] = []; continue
            if 'Images' in dirs and os.path.isdir(os.path.join(root, 'Images', 'train')):
                ds_root = root
                ds_format = 'acne04'
                break
    else:
        ds_format = 'roboflow'

    if not ds_root:
        raise RuntimeError(
            'No acne dataset found.\\n'
            'Upload acne-ijcab YOLOv8 export to Kaggle as a private dataset\\n'
            '(see notebook header for instructions), then attach it via right sidebar.')

    print(f'  Dataset format: {ds_format}')
    print(f'  Dataset root:   {ds_root}')

    all_pairs = []
    if ds_format == 'roboflow':
        # Roboflow already provides train/valid/test splits — use them.
        for split_name in ['train', 'valid', 'test']:
            img_dir = os.path.join(ds_root, split_name, 'images')
            lbl_dir = os.path.join(ds_root, split_name, 'labels')
            if not os.path.isdir(img_dir):
                continue
            imgs = sorted(f for f in os.listdir(img_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            for fn in imgs:
                stem = os.path.splitext(fn)[0]
                lbl_path = os.path.join(lbl_dir, f'{stem}.txt') if os.path.isdir(lbl_dir) else None
                if lbl_path and not os.path.exists(lbl_path):
                    lbl_path = None
                all_pairs.append((os.path.join(img_dir, fn), lbl_path, split_name))
            print(f'  {split_name}: {len(imgs)} images')
    else:  # acne04
        for split_folder in ['train', 'test']:
            img_dir = os.path.join(ds_root, 'Images', split_folder)
            if not os.path.isdir(img_dir): continue
            lbl_dir = None
            for lc in [os.path.join(ds_root, 'labels', split_folder),
                       os.path.join(ds_root, 'labels')]:
                if os.path.isdir(lc):
                    lbl_dir = lc; break
            imgs = sorted(f for f in os.listdir(img_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            for fn in imgs:
                lbl_path = None
                if lbl_dir:
                    stem = os.path.splitext(fn)[0]
                    cand = os.path.join(lbl_dir, f'{stem}.txt')
                    if os.path.exists(cand): lbl_path = cand
                all_pairs.append((os.path.join(img_dir, fn), lbl_path, split_folder))
            print(f'  {split_folder}: {len(imgs)} images')

    labelled = [p for p in all_pairs if p[1] is not None]
    print(f'  Total labelled: {len(labelled)} images')
    if len(labelled) < 100:
        raise RuntimeError(f'Only {len(labelled)} labelled images — dataset incomplete.')

    # Use Roboflow splits if present, else 90/10 split
    if ds_format == 'roboflow' and any(p[2] == 'valid' for p in labelled):
        train_pairs = [p for p in labelled if p[2] == 'train']
        val_pairs   = [p for p in labelled if p[2] in ('valid', 'test')]
    else:
        random.seed(42)
        random.shuffle(labelled)
        n_val = max(100, int(len(labelled) * 0.10))
        val_pairs   = labelled[:n_val]
        train_pairs = labelled[n_val:]
    print(f'  Split: {len(train_pairs)} train / {len(val_pairs)} val')

    for split, pairs in [('train', train_pairs), ('val', val_pairs)]:
        img_out = f'{ACNE_PREP}/{split}/images'
        lbl_out = f'{ACNE_PREP}/{split}/labels'
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        ci = cl = 0
        for img_src, lbl_src, _ in pairs:
            fn = os.path.basename(img_src)
            dst_img = os.path.join(img_out, fn)
            if not os.path.exists(dst_img):
                try:    os.symlink(img_src, dst_img)
                except OSError: shutil.copy2(img_src, dst_img)
                ci += 1
            stem = os.path.splitext(fn)[0]
            dst_lbl = os.path.join(lbl_out, f'{stem}.txt')
            if lbl_src and not os.path.exists(dst_lbl):
                # Collapse all classes -> class 0 for 1-class detection
                with open(lbl_src) as fh: lines = fh.readlines()
                with open(dst_lbl, 'w') as fh:
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            fh.write('0 ' + ' '.join(parts[1:]) + '\\n')
                cl += 1
        print(f'  {split}: {ci} images, {cl} labels written (all classes collapsed to 0)')

n_ti, n_tl = count(TRAIN_IMG), count(TRAIN_LBL)
n_vi, n_vl = count(VAL_IMG),   count(VAL_LBL)
print(f'\\ntrain: {n_ti} imgs / {n_tl} labels')
print(f'val:   {n_vi} imgs / {n_vl} labels')

CFG_PATH = f'{WORKING_DIR}/acne_1class_v2.yaml'
with open(CFG_PATH, 'w') as f:
    yaml.dump({
        'path':  ACNE_PREP,
        'train': 'train/images',
        'val':   'val/images',
        'nc':    1,
        'names': ['acne'],
    }, f)
print(f'Config: {CFG_PATH}')
"""

CELL_DIST = """\
# ── Cell 4: Class distribution / box density ─────────────────
import os
from collections import defaultdict

print('=== BOX DENSITY (key sanity check) ===')
for split in ['train', 'val']:
    lbl_dir = f'{ACNE_PREP}/{split}/labels'
    total_imgs = 0; total_boxes = 0; empty_imgs = 0
    box_counts = []
    for fn in os.listdir(lbl_dir):
        if not fn.endswith('.txt'): continue
        total_imgs += 1
        n = 0
        with open(os.path.join(lbl_dir, fn)) as fh:
            for line in fh:
                if len(line.strip().split()) >= 5: n += 1
        box_counts.append(n)
        total_boxes += n
        if n == 0: empty_imgs += 1
    if not box_counts:
        print(f'{split}: no labels'); continue
    avg = total_boxes / total_imgs if total_imgs else 0
    med = sorted(box_counts)[len(box_counts)//2]
    mx  = max(box_counts)
    print(f'{split}: {total_imgs} imgs | {total_boxes} boxes | '
          f'avg {avg:.1f} | med {med} | max {mx} | empty {empty_imgs} ({100*empty_imgs/total_imgs:.1f}%)')
"""

CELL_RESUME = """\
# ── Cell 5: Base weights + resume detection ──────────────────
import os
os.chdir(WORKING_DIR)

BASE_WEIGHTS = 'yolo26l.pt'
BASE_NAMES = {'yolo26l.pt','yolo26x.pt','yolo26m.pt','yolo26s.pt','yolo26n.pt',
              'yolov8l.pt','yolov8x.pt','yolov8m.pt','yolov8s.pt','yolov8n.pt'}
OWN_TAG = '1class'

RESUME_CKPT = None
for ckpt in [f'{CKPT_DIR}/final_1class_v2/weights/last.pt',
             f'{CKPT_DIR}/final_1class_v2/weights/best.pt']:
    if os.path.exists(ckpt):
        RESUME_CKPT = ckpt; break

if not RESUME_CKPT:
    candidates = []
    for root, _, files in os.walk('/kaggle/input', followlinks=True):
        for f in files:
            if not f.endswith('.pt') or f in BASE_NAMES: continue
            full = os.path.join(root, f)
            fl = f.lower()
            if 'rtdetr' in full.lower() or OWN_TAG not in full.lower(): continue
            if any(kw in fl for kw in ['acne', 'final', 'last', 'epoch']):
                sz = os.path.getsize(full) / 1e6
                if sz > 10: candidates.append((full, sz))
    candidates.sort(key=lambda x: (0 if 'last' in x[0] else
                                   1 if 'final' in x[0] else
                                   2 if 'best' in x[0] else 3))
    if candidates:
        RESUME_CKPT = candidates[0][0]

if RESUME_CKPT:
    print(f'Resume from: {RESUME_CKPT}  ({os.path.getsize(RESUME_CKPT)/1e6:.1f} MB)')
else:
    print(f'Fresh start from {BASE_WEIGHTS}.')
"""

CELL_TRAIN = """\
# ── Cell 6: Train — YOLO26-L v2 (imgsz=1024, multi_scale, copy_paste) ──
from ultralytics import YOLO
import os, glob
os.chdir(WORKING_DIR)

FINAL_BEST = f'{CKPT_DIR}/final_1class_v2/weights/best.pt'
is_resume  = RESUME_CKPT is not None

if os.path.exists(FINAL_BEST) and not is_resume:
    print(f'Training already complete: {FINAL_BEST}')
else:
    weights = RESUME_CKPT if is_resume else BASE_WEIGHTS
    print(f'Starting from: {weights}  (resume={is_resume})')

    try:
        model = YOLO(weights)
        model.train(
            data            = CFG_PATH,
            epochs          = 120,
            imgsz           = 1024,
            batch           = 8,
            multi_scale     = False,   # disabled: at imgsz=1024 it jitters to 1536 -> OOM on T4 even at batch=1

            optimizer       = 'SGD',
            lr0             = 0.01,
            lrf             = 0.01,
            warmup_epochs   = 3,
            warmup_bias_lr  = 0.1,
            weight_decay    = 5e-4,
            momentum        = 0.937,
            amp             = True,

            mosaic          = 1.0,
            close_mosaic    = 20,
            mixup           = 0.1,
            copy_paste      = 0.5,
            fliplr          = 0.5,
            degrees         = 10.0,
            scale           = 0.5,
            hsv_h           = 0.015,
            hsv_s           = 0.7,
            hsv_v           = 0.4,
            translate       = 0.1,
            shear           = 2.0,

            iou             = 0.7,

            name            = 'final_1class_v2',
            project         = CKPT_DIR,
            exist_ok        = True,
            device          = 0,
            patience        = 30,
            save            = True,
            save_period     = 10,
            plots           = True,
            verbose         = True,
        )
        print(f'\\nTraining complete -> {FINAL_BEST}')
    except Exception as e:
        print(f'[ERROR] Training failed: {e}')
        saved = glob.glob(f'{CKPT_DIR}/final_1class_v2/weights/*.pt')
        if saved:
            for p in sorted(saved):
                print(f'  Partial ckpt: {p}  ({os.path.getsize(p)/1e6:.1f} MB)')
        raise
"""

CELL_EVAL = """\
# ── Cell 7: Evaluate with TTA + save to Output ───────────────
from ultralytics import YOLO
import shutil, os, glob
os.chdir(WORKING_DIR)

CKPT_WEIGHTS = f'{CKPT_DIR}/final_1class_v2/weights'
OUTPUT_BEST  = f'{WORKING_DIR}/acne_yolov8_1class_v2_final.pt'
OUTPUT_LAST  = f'{WORKING_DIR}/acne_yolov8_1class_v2_last.pt'

best_ckpt = None
for name in ['best.pt', 'last.pt']:
    p = f'{CKPT_WEIGHTS}/{name}'
    if os.path.exists(p): best_ckpt = p; break

if best_ckpt:
    model = YOLO(best_ckpt)

    print('=== Standard evaluation (no TTA) ===')
    m1 = model.val(data=CFG_PATH, split='val', imgsz=1024, batch=8, device=0)
    print(f'  mAP@0.5       : {m1.box.map50:.4f}')
    print(f'  mAP@0.5:0.95  : {m1.box.map:.4f}')
    print(f'  Precision     : {m1.box.mp:.4f}')
    print(f'  Recall        : {m1.box.mr:.4f}')

    print('\\n=== With TTA (augment=True) ===')
    m2 = model.val(data=CFG_PATH, split='val', imgsz=1024, batch=4, device=0, augment=True)
    print(f'  mAP@0.5       : {m2.box.map50:.4f}')
    print(f'  mAP@0.5:0.95  : {m2.box.map:.4f}')
    print(f'  Precision     : {m2.box.mp:.4f}')
    print(f'  Recall        : {m2.box.mr:.4f}')

print('\\n=== SAVING ===')
if os.path.exists(f'{CKPT_WEIGHTS}/best.pt'):
    shutil.copy2(f'{CKPT_WEIGHTS}/best.pt', OUTPUT_BEST)
    print(f'best -> {OUTPUT_BEST}  ({os.path.getsize(OUTPUT_BEST)/1e6:.1f} MB)')
if os.path.exists(f'{CKPT_WEIGHTS}/last.pt'):
    shutil.copy2(f'{CKPT_WEIGHTS}/last.pt', OUTPUT_LAST)
    print(f'last -> {OUTPUT_LAST}  ({os.path.getsize(OUTPUT_LAST)/1e6:.1f} MB)')
print('\\nPromote output as dataset "acne-yolov8-1class-v2-checkpoint" to resume.')
"""

CELL_VIZ = """\
# ── Cell 8: Visualize predictions ────────────────────────────
from ultralytics import YOLO
import os, random
CKPT_WEIGHTS = f'{CKPT_DIR}/final_1class_v2/weights'
best = (f'{CKPT_WEIGHTS}/best.pt' if os.path.exists(f'{CKPT_WEIGHTS}/best.pt')
        else f'{CKPT_WEIGHTS}/last.pt' if os.path.exists(f'{CKPT_WEIGHTS}/last.pt') else None)

if not best:
    print('No model yet — run Cell 6 first.')
else:
    try:
        import matplotlib.pyplot as plt
        model = YOLO(best)
        val_imgs = [f for f in os.listdir(VAL_IMG)
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        sample = random.sample(val_imgs, min(6, len(val_imgs)))
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, fn in zip(axes.flatten(), sample):
            res = model.predict(os.path.join(VAL_IMG, fn),
                                conf=0.25, iou=0.5, imgsz=1024, verbose=False)
            ax.imshow(res[0].plot()[..., ::-1])
            ax.set_title(f'{fn}  ({len(res[0].boxes)} det)', fontsize=9)
            ax.axis('off')
        plt.tight_layout()
        out_png = f'{WORKING_DIR}/predictions_1class_v2.png'
        plt.savefig(out_png, dpi=150)
        print(f'Saved: {out_png}')
        plt.show()
    except Exception as e:
        print(f'Visualization skipped: {e}')
"""

CELL_CURVES = """\
# ── Cell 9: Training curves ──────────────────────────────────
import os
results_png = f'{CKPT_DIR}/final_1class_v2/results.png'
if os.path.exists(results_png):
    try:
        import matplotlib.pyplot as plt
        from PIL import Image
        img = Image.open(results_png)
        plt.figure(figsize=(16, 10))
        plt.imshow(img); plt.axis('off')
        plt.title('YOLO26-L v2 Training Curves', fontsize=14)
        plt.tight_layout()
        plt.show()
        print('Look for: box_loss/cls_loss/dfl_loss DOWN, mAP@0.5 UP')
    except Exception as e:
        print(f'Plot skipped: {e}')
else:
    print('results.png not found — training may still be running.')
"""

notebook = {
    "cells": [
        md(MARKDOWN),
        code(CELL_SETUP),
        code(CELL_INSTALL),
        code(CELL_DATA),
        code(CELL_DIST),
        code(CELL_RESUME),
        code(CELL_TRAIN),
        code(CELL_EVAL),
        code(CELL_VIZ),
        code(CELL_CURVES),
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
