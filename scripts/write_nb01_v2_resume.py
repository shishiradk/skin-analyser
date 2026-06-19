"""Generates notebook-01-acne-1class-v2-resume.ipynb.

Resumes nb-01 v2 training from the epoch-43 checkpoint (mAP 0.268).
Target: 0.35-0.45 mAP after another 50+ epochs.

The v2 base training hit epoch 43 before Kaggle's 12h limit killed it.
This notebook loads the last.pt checkpoint and continues training.

Datasets to add:
- acne-ijcab-dataset-roboflow (same as v2 base)
- acne-yolov8-1class-v2-checkpoint (the epoch-43 checkpoint)
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebook-01-acne-1class-v2-resume.ipynb"

def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": t.splitlines(keepends=True)}

MARKDOWN = """\
# Notebook 01 — Acne Detection v2 RESUME (from epoch 43)

## Status
- v2 base training: epoch 43, mAP@0.5 = **0.268**
- Target: mAP@0.5 = **0.35-0.45** after +50 more epochs
- Published SOTA on ACNE04: 0.70-0.84 (clean labels)
- Our ceiling with mixed-quality acne-ijcab: ~0.45-0.55

## Datasets to add (right sidebar → Add Data)

| Dataset | Purpose |
|---|---|
| **acne-ijcab-dataset-roboflow** | Training data (9.4k images) |
| **acne-yolov8-1class-v2-checkpoint** | **Required** — epoch 43 checkpoint |

## Settings
- **Accelerator:** GPU T4 x2 (strict — Cell 1 aborts if non-T4)
- **Save Version → Save & Run All**
"""

CELL1 = """\
# Cell 1: Setup + STRICT T4 enforcement
import os, sys, torch, random, shutil

assert torch.cuda.is_available(), 'No GPU'
_gpu_name = torch.cuda.get_device_name(0)
print(f'GPU:  {_gpu_name}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')

if 'T4' not in _gpu_name:
    raise SystemExit(
        f'[POLICY ABORT] GPU is "{_gpu_name}", configured for T4 ONLY.\\n'
        f'Change Settings -> Accelerator to GPU T4 x2 and re-run.\\n'
        f'(If T4 quota exhausted, wait for weekly reset.)'
    )
print('T4 confirmed.')

WORKING_DIR = '/kaggle/working'
DATA_DIR    = f'{WORKING_DIR}/data'
CKPT_DIR    = f'{WORKING_DIR}/checkpoints/acne'
for d in [DATA_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)
os.chdir(WORKING_DIR)
print('Cell 1 OK.')
"""

CELL2 = """\
# Cell 2: Install
import subprocess, sys
ret = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                       'ultralytics>=8.4.0', 'pycocotools'])
assert ret == 0
from ultralytics import YOLO, __version__
print(f'Ultralytics {__version__} ready.')
"""

CELL3 = """\
# Cell 3: Locate dataset + build data.yaml
import os, yaml, shutil, random

ACNE_PREP = f'{DATA_DIR}/acne_prepared_1class_v2'
TRAIN_IMG = f'{ACNE_PREP}/train/images'
VAL_IMG   = f'{ACNE_PREP}/val/images'
TRAIN_LBL = f'{ACNE_PREP}/train/labels'
VAL_LBL   = f'{ACNE_PREP}/val/labels'

def count(d): return len(os.listdir(d)) if os.path.isdir(d) else 0

print('=== /kaggle/input tree ===')
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    rel = root[len('/kaggle/input'):].strip('/')
    depth = (rel.count('/') + 1) if rel else 0
    if depth > 4: dirs[:] = []; continue
    print(f"{'  '*depth}{os.path.basename(root) or 'input'}/  [{len(dirs)} dirs, {len(files)} files]")
print('=== end tree ===\\n')

if count(TRAIN_IMG) > 100 and count(VAL_LBL) > 0:
    print(f'Data ready: {count(TRAIN_IMG)} train / {count(VAL_IMG)} val')
else:
    print('Building dataset...')
    ds_root = None
    for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
        if root.count('/') - '/kaggle/input'.count('/') > 6:
            dirs[:] = []; continue
        if 'data.yaml' in files and 'train' in dirs:
            if os.path.isdir(os.path.join(root, 'train', 'images')):
                ds_root = root; break
    if not ds_root:
        raise RuntimeError('acne-ijcab-dataset-roboflow not found. Add via right sidebar.')
    print(f'Dataset: {ds_root}')

    all_pairs = []
    for split in ['train', 'valid', 'test']:
        img_dir = os.path.join(ds_root, split, 'images')
        lbl_dir = os.path.join(ds_root, split, 'labels')
        if not os.path.isdir(img_dir): continue
        imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.jpeg','.png')))
        for fn in imgs:
            stem = os.path.splitext(fn)[0]
            lp = os.path.join(lbl_dir, f'{stem}.txt') if os.path.isdir(lbl_dir) else None
            if lp and not os.path.exists(lp): lp = None
            all_pairs.append((os.path.join(img_dir, fn), lp, split))
        print(f'  {split}: {len(imgs)} images')

    labelled = [p for p in all_pairs if p[1]]
    if ds_root and any(p[2] == 'valid' for p in labelled):
        train_pairs = [p for p in labelled if p[2] == 'train']
        val_pairs   = [p for p in labelled if p[2] in ('valid', 'test')]
    else:
        random.seed(42); random.shuffle(labelled)
        n_val = max(100, int(len(labelled)*0.10))
        val_pairs, train_pairs = labelled[:n_val], labelled[n_val:]
    print(f'Split: {len(train_pairs)} train / {len(val_pairs)} val')

    for split, pairs in [('train', train_pairs), ('val', val_pairs)]:
        ii = f'{ACNE_PREP}/{split}/images'
        ll = f'{ACNE_PREP}/{split}/labels'
        os.makedirs(ii, exist_ok=True); os.makedirs(ll, exist_ok=True)
        for img_src, lbl_src, _ in pairs:
            fn = os.path.basename(img_src)
            di = os.path.join(ii, fn)
            if not os.path.exists(di):
                try: os.symlink(img_src, di)
                except OSError: shutil.copy2(img_src, di)
            if lbl_src:
                stem = os.path.splitext(fn)[0]
                dl = os.path.join(ll, f'{stem}.txt')
                if not os.path.exists(dl):
                    with open(lbl_src) as fh: lines = fh.readlines()
                    with open(dl, 'w') as fh:
                        for line in lines:
                            p = line.strip().split()
                            if len(p) >= 5: fh.write('0 ' + ' '.join(p[1:]) + '\\n')
    print(f'Built: {count(TRAIN_IMG)} train / {count(VAL_IMG)} val')

CFG_PATH = f'{WORKING_DIR}/acne_1class_v2.yaml'
with open(CFG_PATH, 'w') as f:
    yaml.dump({'path': ACNE_PREP, 'train': 'train/images', 'val': 'val/images',
               'nc': 1, 'names': ['acne']}, f)
print(f'Config: {CFG_PATH}')
"""

CELL4 = """\
# Cell 4: Find v2 checkpoint to resume from
import os

RESUME_CKPT = None

# Priority 1: local working dir from a previous run
for p in [f'{CKPT_DIR}/final_1class_v2/weights/last.pt',
          f'{CKPT_DIR}/final_1class_v2/weights/best.pt']:
    if os.path.exists(p):
        RESUME_CKPT = p; break

# Priority 2: mounted checkpoint dataset
if not RESUME_CKPT:
    for root, _, files in os.walk('/kaggle/input', followlinks=True):
        for fn in files:
            if fn.endswith('.pt') and '1class' in fn.lower() and 'v2' in fn.lower():
                full = os.path.join(root, fn)
                sz = os.path.getsize(full) / 1e6
                if sz > 10:
                    RESUME_CKPT = full
                    print(f'Found checkpoint: {full}  ({sz:.1f} MB)')
                    break
        if RESUME_CKPT: break

if not RESUME_CKPT:
    # Also accept any acne v2 checkpoint by size/name
    for root, _, files in os.walk('/kaggle/input', followlinks=True):
        for fn in files:
            full = os.path.join(root, fn)
            if fn.endswith('.pt') and os.path.getsize(full) > 50e6:
                if any(k in fn.lower() for k in ['acne', '1class']):
                    RESUME_CKPT = full
                    print(f'Found checkpoint: {full}  ({os.path.getsize(full)/1e6:.1f} MB)')
                    break
        if RESUME_CKPT: break

if RESUME_CKPT:
    print(f'Will resume from: {RESUME_CKPT}')
else:
    raise RuntimeError(
        'No v2 checkpoint found!\\n'
        'Add dataset "acne-yolov8-1class-v2-checkpoint" via right sidebar.'
    )
"""

CELL5 = """\
# Cell 5: Resume training
from ultralytics import YOLO
import os, glob
os.chdir(WORKING_DIR)

print(f'Resuming from: {RESUME_CKPT}')
print(f'Config: {CFG_PATH}')

try:
    model = YOLO(RESUME_CKPT)
    model.train(
        data            = CFG_PATH,
        epochs          = 120,      # total; YOLO will skip already-done epochs
        imgsz           = 1024,
        batch           = 8,
        multi_scale     = False,    # disabled: OOM at 1024 even at batch=1

        optimizer       = 'SGD',
        lr0             = 0.005,    # lower LR for fine-tuning (was 0.01)
        lrf             = 0.01,
        warmup_epochs   = 0,        # no warmup when resuming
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
        resume          = True,     # YOLO resume flag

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
    print('Training complete.')
except Exception as e:
    print(f'[ERROR] {e}')
    saved = glob.glob(f'{CKPT_DIR}/final_1class_v2/weights/*.pt')
    for p in sorted(saved):
        print(f'  Saved: {p}  ({os.path.getsize(p)/1e6:.1f} MB)')
    raise
"""

CELL6 = """\
# Cell 6: Evaluate + save
from ultralytics import YOLO
import shutil, os, glob
os.chdir(WORKING_DIR)

CKPT_WEIGHTS = f'{CKPT_DIR}/final_1class_v2/weights'
OUTPUT_BEST  = f'{WORKING_DIR}/acne_yolov8_1class_v2_resumed_final.pt'

best_ckpt = None
for name in ['best.pt', 'last.pt']:
    p = f'{CKPT_WEIGHTS}/{name}'
    if os.path.exists(p): best_ckpt = p; break

if best_ckpt:
    model = YOLO(best_ckpt)
    print('=== Standard evaluation ===')
    m1 = model.val(data=CFG_PATH, split='val', imgsz=1024, batch=8, device=0)
    print(f'  mAP@0.5:     {m1.box.map50:.4f}')
    print(f'  mAP@0.5:0.95:{m1.box.map:.4f}')
    print(f'  Precision:   {m1.box.mp:.4f}')
    print(f'  Recall:      {m1.box.mr:.4f}')

    print('\\n=== With TTA ===')
    m2 = model.val(data=CFG_PATH, split='val', imgsz=1024, batch=4, device=0, augment=True)
    print(f'  mAP@0.5 TTA: {m2.box.map50:.4f}')

    shutil.copy2(best_ckpt, OUTPUT_BEST)
    print(f'\\nSaved: {OUTPUT_BEST}  ({os.path.getsize(OUTPUT_BEST)/1e6:.1f} MB)')
    print('Promote as dataset: acne-yolov8-1class-v2-checkpoint (overwrite)')
"""

notebook = {
    "cells": [md(MARKDOWN), code(CELL1), code(CELL2), code(CELL3),
              code(CELL4), code(CELL5), code(CELL6)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.10"}},
    "nbformat": 4, "nbformat_minor": 5,
}
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
