"""
Create the Hugging Face Space and upload everything (Docker SDK, CPU).

Prereqs:
  1. Auth (one-time, in YOUR terminal so the token never lands in chat):
         python -c "from huggingface_hub import login; login()"   # paste a WRITE token
  2. fp16 weights present in checkpoints_fp16/  (HF free Spaces cap a repo at 1 GB;
     our fp32 weights are ~1.6 GB, so we ship fp16 ~0.8 GB). Generate them with:
         python serve/shrink_checkpoints_fp16.py

Then, from the project root:
    python serve/deploy_hf.py

Uploads handle large files via LFS automatically. HF then builds the image and the
API goes live at  https://<user>-skin-analyser-api.hf.space
"""
import glob
import os
import sys

SPACE_NAME = "skin-analyser-api"
PRIVATE = False  # public = open endpoint (simplest for the app); weights become downloadable
WEIGHTS_DIR = "checkpoints_fp16"  # fp16, fits the 1 GB Space cap (see shrink_checkpoints_fp16.py)


def main() -> None:
    from huggingface_hub import HfApi, whoami

    try:
        user = whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run "
                 '`python -c "from huggingface_hub import login; login()"` (write token) and retry.')

    pts = glob.glob(os.path.join(WEIGHTS_DIR, "**", "*.pt"), recursive=True)
    if len(pts) < 5:
        sys.exit(f"Only {len(pts)} .pt found in {WEIGHTS_DIR}/ — run "
                 "`python serve/shrink_checkpoints_fp16.py` first (needs a Python with torch).")

    api = HfApi()
    repo_id = f"{user}/{SPACE_NAME}"
    print(f"User: {user}  ->  Space: {repo_id}  (private={PRIVATE})")

    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker",
                    private=PRIVATE, exist_ok=True)

    print("Uploading Dockerfile + README...")
    api.upload_file(path_or_fileobj="deploy/Dockerfile", path_in_repo="Dockerfile",
                    repo_id=repo_id, repo_type="space")
    api.upload_file(path_or_fileobj="deploy/README.md", path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space")

    print("Uploading serve/ ...")
    api.upload_folder(folder_path="serve", path_in_repo="serve", repo_id=repo_id,
                      repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc", "fetch_checkpoints.py",
                                       "deploy_hf.py", "smoke_test.py",
                                       "shrink_checkpoints_fp16.py"])

    # allow_patterns must include "*.pt" — files sit at the top level of the folder,
    # so "**/*.pt" alone (which requires a sub-directory) silently matches nothing.
    print(f"Uploading {len(pts)} fp16 checkpoints (LFS, ~0.8 GB)...")
    api.upload_folder(folder_path=WEIGHTS_DIR, path_in_repo="checkpoints", repo_id=repo_id,
                      repo_type="space", allow_patterns=["*.pt", "**/*.pt"])

    api_host = f"{user}-{SPACE_NAME}".lower().replace("_", "-")
    print("\nDONE. HF is now building the image.")
    print(f"  Space page : https://huggingface.co/spaces/{repo_id}")
    print(f"  API URL    : https://{api_host}.hf.space   (POST /analyze, GET /health)")
    print("  Watch the Space 'Logs' tab until status = Running (~a few min for first build).")


if __name__ == "__main__":
    main()
