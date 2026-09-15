"""
Record a crop regime in a checkpoint, so serving feeds that model that crop.

    python serve/stamp_crop_regime.py checkpoints/wrinkle_seg_1024_final.pt sq1.0
    python serve/stamp_crop_regime.py checkpoints/wrinkle_seg_1024_final.pt --show

WHY A CHECKPOINT FIELD AND NOT A PYTHON CONSTANT
serve/analyzer.py feeds every model the crop its checkpoint names (`crop_regime`), falling back
to the historical `serve` geometry for checkpoints that predate the field. nb-09 measured what a
wrong crop costs (+0.67 y MAE for age - the same as no face detection at all), so the geometry
is data that travels WITH the weights: auditable in the .pt, copied by the fp16 shrink, and
impossible to drift from the model it was measured for. A regime is stamped only after
notebooks/10-serving-crop-audit-all.ipynb (or nb-09 for age) says ADOPT for that model.

The name must be one serve/analyzer.py knows, or the analyzer will warn and serve the default -
so the check is done here, at write time, where it can refuse.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("regime", nargs="?", help="e.g. serve, box, sq1.0, sq1.4, aligned1.0")
    ap.add_argument("--show", action="store_true", help="print the current field and exit")
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()

    import torch
    # `python serve/stamp_crop_regime.py` puts serve/ first on sys.path, not the project root;
    # make the package importable either way (also fine under `python -m serve.stamp_crop_regime`)
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from serve.analyzer import _CROP_REGIMES, DEFAULT_CROP_REGIME

    p = Path(a.checkpoint)
    if not p.is_file():
        print(f"no such file: {p}"); return 2
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not any(k in ck for k in ("model_state", "model_state_dict", "state_dict")):
        print("checkpoint is a bare state dict with no metadata wrapper; wrap it as "
              "{'model_state': sd, ...} first"); return 2

    current = ck.get("crop_regime")
    print(f"{p.name}: crop_regime = {current!r}"
          + ("" if current else f"  (absent -> analyzer serves {DEFAULT_CROP_REGIME!r})"))
    if a.show or a.regime is None:
        return 0
    if a.regime not in _CROP_REGIMES:
        print(f"refusing: {a.regime!r} is not a regime serve/analyzer.py knows "
              f"({', '.join(sorted(_CROP_REGIMES))})"); return 2
    if current == a.regime:
        print("already set; nothing to do"); return 0

    if not a.no_backup:
        bak = p.with_suffix(p.suffix + ".bak")
        shutil.copy2(p, bak); print(f"backup -> {bak.name}")
    ck["crop_regime"] = a.regime
    ck.setdefault("crop_regime_history", []).append({"from": current, "to": a.regime})
    torch.save(ck, str(p))
    print(f"stamped crop_regime = {a.regime!r}. Re-run serve/shrink_checkpoints_fp16.py before deploying.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
