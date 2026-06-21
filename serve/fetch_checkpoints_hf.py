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
FILES = [
    "checkpoints/classifier_dinov2_final.pt",
    "checkpoints/acne_severity_dinov2_final.pt",
    "checkpoints/seg_unetpp_final.pt",
    "checkpoints/age_vitb16_final.pt",
    "checkpoints/wrinkle_best.pt",
]


def main() -> None:
    from huggingface_hub import hf_hub_download

    os.makedirs(DEST, exist_ok=True)
    for remote in FILES:
        name = os.path.basename(remote)
        local = os.path.join(DEST, name)
        if os.path.exists(local):
            print(f"[have] {name}", flush=True)
            continue
        print(f"[get ] {name}  <-  {REPO_ID}", flush=True)
        path = hf_hub_download(repo_id=REPO_ID, repo_type="space", filename=remote)
        # hf_hub_download caches; copy into checkpoints/ with a flat name
        import shutil
        shutil.copy2(path, local)

    have = sorted(f for f in os.listdir(DEST) if f.endswith(".pt"))
    print("checkpoints present:", have, flush=True)
    if len(have) < 5:
        raise SystemExit(f"Expected 5 .pt, got {len(have)}")


if __name__ == "__main__":
    main()
