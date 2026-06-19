"""Write notebook 00 — Setup & Data Checklist (Kaggle)."""
import json, ast

MARKDOWN = """# Notebook 00 — Setup & Data Checklist (Kaggle)

## Purpose:
Verify all required datasets are accessible before running training notebooks.

## Datasets to add (right sidebar → Add Data):
| Dataset | Notebooks that need it |
|---------|------------------------|
| **acne04-yolov8** by shreyash1110 | NB 01 (acne detection) |
| **utkface-new** (search Kaggle) | NB 04 (age), NB 05 (wrinkle) |
| **CelebAMask-HQ** (search: celebamaskhq) | NB 02 (segmentation) |
| **skin-type-dataset** (search: skin type oily dry normal) | NB 03 (classifier) |

## How to run:
**Settings → Accelerator → GPU T4 → Save**
**Save Version → Save & Run All** — never run interactively

## Output:
A checklist confirming which datasets are found/missing.
No heavy data preparation — each training notebook handles its own data setup inline.
"""

CELL1 = """\
# ── Cell 1: GPU check + list mounted datasets ─────────────────
import os, sys, torch

print(f'PyTorch {torch.__version__}')
if torch.cuda.is_available():
    print(f'GPU:  {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
else:
    print('[WARN] No GPU — enable GPU in Settings → Accelerator.')

WORKING_DIR = '/kaggle/input'
print(f'\\nDatasets mounted under {WORKING_DIR}:')
for item in sorted(os.listdir(WORKING_DIR)):
    path = os.path.join(WORKING_DIR, item)
    try:
        n = sum(len(files) for _, _, files in os.walk(path))
        print(f'  {item}  ({n} files)')
    except Exception:
        print(f'  {item}  (unreadable)')
print('Cell 1 OK.')
"""

CELL2 = """\
# ── Cell 2: Locate datasets (depth-limited walk) ──────────────
import os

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

def find_utk(max_depth=5):
    \"\"\"UTKFace: look for directory with many age_gender_race_ts.jpg files.\"\"\"
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        utk = [f for f in files
               if f.lower().endswith(('.jpg', '.jpeg'))
               and f.replace('.chip.jpg', '.jpg').split('_')[0:1]
               and f.replace('.chip.jpg', '.jpg').split('_')[0].isdigit()
               and len(f.split('_')) >= 4]
        if len(utk) >= 100:
            return root, len(utk)
    return None, 0

def find_acne(max_depth=5):
    \"\"\"ACNE04-yolov8: look for directory with Images/ subdir or YOLO data.yaml.\"\"\"
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        if 'data.yaml' in files:
            try:
                txt = open(os.path.join(root, 'data.yaml')).read().lower()
                if any(k in txt for k in ['acne', 'comedone', 'papule', 'pustule']):
                    return root
            except Exception:
                pass
        if 'Images' in dirs or 'images' in dirs:
            img_d = os.path.join(root, 'Images' if 'Images' in dirs else 'images')
            try:
                n = len([f for f in os.listdir(img_d)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                if n >= 50:
                    return root
            except Exception:
                pass
    return None

def find_celeba(max_depth=5):
    \"\"\"CelebAMask-HQ: look for CelebA-HQ-img directory.\"\"\"
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        if 'CelebA-HQ-img' in dirs:
            return root
    return None

def find_skin_type(max_depth=5):
    \"\"\"Skin-type: look for Oily/, Dry/, Normal/ class folders.\"\"\"
    base = '/kaggle/input'
    bd   = base.count('/')
    for root, dirs, files in os.walk(base):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        dl = {d.lower() for d in dirs}
        if len(dl & {'oily', 'dry', 'normal'}) >= 2:
            return root
    return None

print('Searching for datasets (depth-limited to 5 levels)...')
acne_dir   = find_acne()
utk_dir, n_utk = find_utk()
celeba_dir = find_celeba()
skin_dir   = find_skin_type()

print(f'  acne04-yolov8:  {acne_dir   or "NOT FOUND"}')
print(f'  utkface-new:    {utk_dir    or "NOT FOUND"}  ({n_utk} images)' if utk_dir
      else f'  utkface-new:    NOT FOUND')
print(f'  celebamaskhq:   {celeba_dir or "NOT FOUND"}')
print(f'  skin-type:      {skin_dir   or "NOT FOUND"}')
print('Cell 2 OK.')
"""

CELL3 = """\
# ── Cell 3: Detailed checklist ────────────────────────────────
import os

CHECKS = {
    'acne04-yolov8 (NB01)':        acne_dir   is not None,
    'utkface-new   (NB04, NB05)':  utk_dir    is not None,
    'celebamaskhq  (NB02)':        celeba_dir is not None,
    'skin-type     (NB03)':        skin_dir   is not None,
}

all_found = True
print('=== DATASET CHECKLIST ===')
for name, found in CHECKS.items():
    status   = '[FOUND]' if found else '[MISSING]'
    all_found = all_found and found
    print(f'  {status:9s}  {name}')

print()
if all_found:
    print('All datasets found. You can run NB 01 through NB 06 in order.')
else:
    print('Some datasets are missing. Add them via right sidebar → Add Data.')
    print()
    if not acne_dir:
        print('  [NB01] Search Kaggle for: acne04-yolov8  (by shreyash1110)')
    if not celeba_dir:
        print('  [NB02] Search Kaggle for: celebamaskhq  or  celebahq-img')
    if not skin_dir:
        print('  [NB03] Search Kaggle for: skin type oily dry normal')
    if not utk_dir:
        print('  [NB04/05] Search Kaggle for: utkface-new')

print()
print('NOTE: NB 00 does not prepare data.')
print('Each training notebook handles its own data setup inline.')
print('Cell 3 OK.')
"""

CELL4 = """\
# ── Cell 4: Quick file count summary ─────────────────────────
import os

WORKING_DIR = '/kaggle/working'
os.chdir(WORKING_DIR)

def quick_count(path, max_depth=3):
    if path is None or not os.path.isdir(path):
        return 0
    bd    = path.count('/')
    total = 0
    for root, dirs, files in os.walk(path):
        if root.count('/') - bd >= max_depth:
            dirs[:] = []
            continue
        total += len(files)
    return total

rows = [
    ('acne04-yolov8',  acne_dir),
    ('utkface-new',    utk_dir),
    ('celebamaskhq',   celeba_dir),
    ('skin-type',      skin_dir),
]

print('=== FILE COUNT SUMMARY ===')
for name, path in rows:
    if path:
        n = quick_count(path)
        print(f'  {name:20s}  {n:6d} files  at {path}')
    else:
        print(f'  {name:20s}  NOT MOUNTED')

print()
print('Setup checklist complete. Proceed to training notebooks.')
print('Cell 4 OK.')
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
    ],
}

out = r'c:\skin analyser\colab\00_setup_and_data.ipynb'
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
    print('Syntax check: all 4 code cells OK.')
