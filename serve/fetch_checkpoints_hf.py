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
DEST = "checkpoints"
# Must match what is actually deployed. This list went stale once already (it named the
# retired age_vitb16 and wrinkle_best) and silently fetched nothing useful.
FILES = [
    "checkpoints/classifier_dinov2_final.pt",       # skin_type
    "checkpoints/acne_severity_dinov2_final.pt",    # acne_severity
    "checkpoints/seg_unetpp_final.pt",              # oily_seg (T-zone)
    "checkpoints/age_volo_mivolo_final.pt",         # age
    "checkpoints/wrinkle_seg_1024_final.pt",        # wrinkle
    "models/yunet.onnx",                            # face detector
]


def main() -> None:
    from huggingface_hub import hf_hub_download

    import shutil

    for remote in FILES:
        # keep the Space's layout: checkpoints/*.pt and models/yunet.onnx, exactly where
        # serve/analyzer.py looks for them
        local = remote
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        if os.path.exists(local):
            print(f"[have] {local}", flush=True)
            continue
        print(f"[get ] {local}  <-  {REPO_ID}", flush=True)
        path = hf_hub_download(repo_id=REPO_ID, repo_type="space", filename=remote)
        shutil.copy2(path, local)          # hf_hub_download caches; copy out flat

    have = sorted(f for f in os.listdir(DEST) if f.endswith(".pt"))
    print("checkpoints present:", have, flush=True)
    if len(have) < 5:
        raise SystemExit(f"Expected 5 .pt, got {len(have)}")


if __name__ == "__main__":
    main()
