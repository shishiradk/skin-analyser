"""
Create the Hugging Face Space and upload everything (Docker SDK, CPU).

Auth (one-time, in YOUR terminal so the token never lands in chat):
    huggingface-cli login          # paste a WRITE token from hf.co/settings/tokens
    # or:  python -c "from huggingface_hub import login; login()"

Then, from the project root:
    python serve/deploy_hf.py

Uploads handle large files via LFS automatically. After it finishes, HF builds the image
and the API goes live at  https://<user>-skin-analyser-api.hf.space
"""
import glob
import os
import sys

SPACE_NAME = "skin-analyser-api"
PRIVATE = False  # public = open endpoint (simplest for the app); weights become downloadable


def main() -> None:
    from huggingface_hub import HfApi, whoami

    try:
        user = whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run `huggingface-cli login` (write token) and retry.")

    # weights must be present
    pts = glob.glob(os.path.join("checkpoints", "**", "*.pt"), recursive=True)
    if len(pts) < 5:
        sys.exit(f"Only {len(pts)} .pt found in checkpoints/ — run `python serve/fetch_checkpoints.py` first.")

    api = HfApi()
    repo_id = f"{user}/{SPACE_NAME}"
    print(f"User: {user}  ->  Space: {repo_id}  (private={PRIVATE})")

    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker",
                    private=PRIVATE, exist_ok=True)

    print("Uploading Dockerfile + README...")
    api.upload_file(path_or_fileobj="hf-space/Dockerfile", path_in_repo="Dockerfile",
                    repo_id=repo_id, repo_type="space")
    api.upload_file(path_or_fileobj="hf-space/README.md", path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space")

    print("Uploading serve/ ...")
    api.upload_folder(folder_path="serve", path_in_repo="serve", repo_id=repo_id,
                      repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc", "fetch_checkpoints.py",
                                       "deploy_hf.py", "smoke_test.py"])

    print(f"Uploading {len(pts)} checkpoints (LFS, ~1.6 GB)...")
    api.upload_folder(folder_path="checkpoints", path_in_repo="checkpoints", repo_id=repo_id,
                      repo_type="space", allow_patterns=["*.pt", "**/*.pt"])

    api_host = f"{user}-{SPACE_NAME}".lower().replace("_", "-")
    print("\nDONE. HF is now building the image.")
    print(f"  Space page : https://huggingface.co/spaces/{repo_id}")
    print(f"  API URL    : https://{api_host}.hf.space   (POST /analyze, GET /health)")
    print("  Watch the Space 'Logs' tab until status = Running (~a few min for first build).")


if __name__ == "__main__":
    main()
