"""
Download the 5 trained checkpoints from the PUBLIC Hugging Face Space into checkpoints/.

This is the no-credentials alternative to fetch_checkpoints.py (which needs Kaggle creds).
The weights are the fp16 copies already hosted on the live Space, so no token is required.
Used by the GitHub Actions image build (.github/workflows/build-and-push.yml) and handy
locally too.

Run from the project root:
    pip install huggingface_hub
    python serve/fetch_checkpoints_hf.py
"""
import os

REPO_ID = "shishir11/skin-analyser-api"   # the live HF Space (public)
REVISION = "6230ea99422fe5d02c9e453cb0053f75fb1d192e"  # reviewed immutable model release
DEST = "checkpoints"
# Must match what is actually deployed. This list went stale once already (it named the
# retired age_vitb16 and wrinkle_best) and silently fetched nothing useful.
FILES = [
    "checkpoints/classifier_dinov2_final.pt",       # skin_type
    "checkpoints/acne_severity_dinov2_final.pt",    # acne_severity
    "checkpoints/seg_unetpp_final.pt",              # oily_seg (T-zone)
    "checkpoints/age_volo_mivolo_final.pt",         # age v2 (fallback)
    "checkpoints/wrinkle_seg_1024_final.pt",        # wrinkle
    "models/yunet.onnx",                            # face detector
]
# Newer checkpoints the analyzer prefers when present. Fetched if the Space has them, skipped
# without failing if it does not yet - so a build can run before and after a model upgrade.
OPTIONAL = [
    "checkpoints/age_volo_v3_final.pt",             # age v3: serving-crop trained, MAE 4.15
    "checkpoints/age_volo_v3_sq1.0_final.pt",       # age v3b: second ensemble member -> 4.07 together
]


def main() -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    import shutil

    for remote in FILES + OPTIONAL:
        # keep the Space's layout: checkpoints/*.pt and models/yunet.onnx, exactly where
        # serve/analyzer.py looks for them
        local = remote
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        if os.path.exists(local):
            print(f"[have] {local}", flush=True)
            continue
        print(f"[get ] {local}  <-  {REPO_ID}", flush=True)
        try:
            path = hf_hub_download(repo_id=REPO_ID, repo_type="space", filename=remote, revision=REVISION)
        except EntryNotFoundError:
            if remote in OPTIONAL:
                print(f"[skip] {local} not on the Space yet (optional)", flush=True)
                continue
            raise
        shutil.copy2(path, local)          # hf_hub_download caches; copy out flat

    have = sorted(f for f in os.listdir(DEST) if f.endswith(".pt"))
    print("checkpoints present:", have, flush=True)
    if len(have) < 5:
        raise SystemExit(f"Expected 5 .pt, got {len(have)}")


if __name__ == "__main__":
    main()
