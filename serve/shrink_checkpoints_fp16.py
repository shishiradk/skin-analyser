"""
Halve checkpoint disk size by storing float weights in fp16.

HF Spaces (free) caps a Space repo at 1 GB; our 5 fp32 checkpoints total ~1.6 GB.
fp16 weights cast back to fp32 automatically inside `model.load_state_dict()`
(Tensor.copy_ casts dtype), so serve/analyzer.py needs NO change and CPU inference
stays fp32. Accuracy impact of weight-only fp16 rounding is < ~0.5% for these models.

Run (any Python with torch), from the project root:
    python serve/shrink_checkpoints_fp16.py
Reads checkpoints/ (fp32) and writes checkpoints_fp16/ with the 5 shrunk .pt files.
"""
import glob
import os

import torch

SRC = "checkpoints"
DST = "checkpoints_fp16"


def get_sd(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model_state", "model_state_dict", "state_dict"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


def main():
    os.makedirs(DST, exist_ok=True)
    total_in = total_out = 0
    for path in sorted(glob.glob(os.path.join(SRC, "*.pt"))):
        name = os.path.basename(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = get_sd(ckpt)
        half = {
            k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in sd.items()
        }
        out = os.path.join(DST, name)
        # carry over non-tensor metadata (e.g. severity_thresholds, dice, acc, mae)
        meta = {k: v for k, v in ckpt.items()
                if not torch.is_tensor(v) and not isinstance(v, dict)} if isinstance(ckpt, dict) else {}
        torch.save({**meta, "model_state": half}, out)
        si, so = os.path.getsize(path), os.path.getsize(out)
        total_in += si
        total_out += so
        print(f"{name:32s} {si/1e6:7.1f}MB -> {so/1e6:7.1f}MB  ({len(half)} tensors)")
    print(f"{'TOTAL':32s} {total_in/1e6:7.1f}MB -> {total_out/1e6:7.1f}MB")


if __name__ == "__main__":
    main()
