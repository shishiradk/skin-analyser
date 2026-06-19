"""
Download the 5 trained checkpoints from your Kaggle datasets into checkpoints/.

Uses the Kaggle Python API directly (no reliance on the `kaggle` CLI being on PATH).

Prereqs:
    pip install kaggle
    Kaggle API creds: ~/.kaggle/kaggle.json (kaggle.com -> Settings -> API -> Create New Token),
    or env KAGGLE_USERNAME / KAGGLE_KEY.

Run from the project root:
    python serve/fetch_checkpoints.py

~1.6 GB total. Files land in checkpoints/ (nested is fine — the analyzer rglobs).
"""
import glob
import os
import zipfile

DEST = "checkpoints"
TARGETS = [
    ("shishiradhikari11/classifier-dinov2-checkpoint", "classifier_dinov2_final.pt"),
    ("shishiradhikari11/age-vitb16-checkpoint", "age_vitb16_final.pt"),
    ("shishiradhikari11/wrinkle-efficientv2l-checkpoint", "checkpoints/wrinkle/wrinkle_best.pt"),
    ("shishiradhikari11/acne-severity-checkpoint", "acne_severity_dinov2_final.pt"),
    ("shishiradhikari11/seg-unetpp-checkpoint", "seg_unetpp_final.pt"),
]


def _extract_zips(d: str) -> None:
    for z in glob.glob(os.path.join(d, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(os.path.dirname(z))
            os.remove(z)
        except Exception as e:
            print(f"   unzip failed {z}: {e}")


def main() -> None:
    os.makedirs(DEST, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    for slug, remote in TARGETS:
        base = os.path.basename(remote)
        if glob.glob(os.path.join(DEST, "**", base), recursive=True):
            print(f"[have]  {base}", flush=True)
            continue
        print(f"[get ]  {base}  <-  {slug}", flush=True)
        try:
            api.dataset_download_file(slug, remote, path=DEST, force=False, quiet=False)
        except Exception as e:
            print(f"   FAILED: {e}", flush=True)
            continue
        _extract_zips(DEST)

    found = sorted({os.path.basename(p) for p in glob.glob(os.path.join(DEST, "**", "*.pt"), recursive=True)})
    print("\ncheckpoints present:", found, flush=True)


if __name__ == "__main__":
    main()
