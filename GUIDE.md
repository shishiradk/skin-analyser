# Project Guide — Train → Serve → Deploy

This guide takes you end to end: train the models on Kaggle, run the API locally, and deploy
it to Hugging Face Spaces for free. The **Deploy** section documents the exact errors that
broke the first attempt and how each was fixed — read it before you push.

- **Live result of this guide:** https://shishir11-skin-analyser-api.hf.space
- **Code map:** see [README.md](README.md#repository-layout).

---

## 0. Prerequisites

| Need | For |
|------|-----|
| Python 3.10+ | running the API / deploy script locally |
| A Kaggle account + API token (`~/.kaggle/kaggle.json`) | downloading trained weights |
| A Hugging Face account + **Write** token | deploying the Space |
| `git` (optional) | version control / pushing to GitHub |

```bash
pip install -r requirements.txt
```

> A Python with **torch** is needed only for the fp16 weight-shrink step (deploy). On Windows
> with Anaconda, `torch` is already in the base env; everything else runs on any Python 3.10+.

---

## 1. Get the trained weights

The 5 checkpoints are hosted as private Kaggle datasets and are **not** in this repo.

```bash
python serve/fetch_checkpoints.py
```
This downloads into `checkpoints/`:

| File | Model | Size (fp32) |
|------|-------|------|
| `classifier_dinov2_final.pt` | skin type | 347 MB |
| `acne_severity_dinov2_final.pt` | acne severity | 347 MB |
| `seg_unetpp_final.pt` | oily segmentation | 84 MB |
| `age_volo_v3_final.pt` | age (serving-crop trained) | 104 MB |
| `age_volo_mivolo_final.pt` | age v2 (fallback) | 104 MB |
| `wrinkle_seg_1024_final.pt` | wrinkle | 84 MB |

(v3b, trained on `sq1.0`, tied v3 within noise and was not deployed — `reports/age-v3/README.md`.)
`serve/analyzer.py` finds these by name, with fallbacks, anywhere under `checkpoints/`.)

---

## 2. Run the API locally

```bash
uvicorn serve.api:app --host 0.0.0.0 --port 8000
```
- `GET  http://localhost:8000/health`  → which models loaded + device
- `POST http://localhost:8000/analyze` → multipart form field `file` = a face image
- `GET  http://localhost:8000/docs`    → Swagger UI (upload an image in the browser)

Quick smoke test without the server:
```bash
python -m serve.smoke_test path/to/face.jpg
```

---

## 3. (Re)train a model on Kaggle

Each notebook in `notebooks/` is self-contained and runs on Kaggle. There is **no Colab
version** — everything was done on Kaggle.

| Notebook | Add these Kaggle datasets | Produces |
|----------|---------------------------|----------|
| `01-acne-severity-classification-dinov2.ipynb` | `shreyash1110/acne04-yolov8` | `acne_severity_dinov2_final.pt` |
| `02-oily-region-segmentation.ipynb` | `ipythonx/celebamaskhq` | `seg_unetpp_final.pt` |
| `03-skin-type-classification-dinov2.ipynb` | `shakyadissanayake/oily-dry-and-normal-skin-types-dataset` | `classifier_dinov2_final.pt` |
| `04-age-estimation-v3-serving-crop.ipynb` | `sebastiendelprat/utk-head-data-set` + `abhikjha/appa-real-face-cropped` | `age_volo_v3_final.pt` |
| `05-wrinkle-severity-efficientnetv2l.ipynb` | `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` | `wrinkle_efficientv2l_final.pt` |

**Kaggle settings for every notebook:** Accelerator = **GPU T4 ×2**, Internet = **ON**
(DINOv2 loads from `torch.hub`), then **Save Version → Save & Run All** (don't run
interactively). After a run, open the **Output** tab and **promote it to a Dataset** so the
next session can resume and so `fetch_checkpoints.py` can download it.

> Cell-by-cell explanations of what each notebook does and why are in [`docs/`](docs/).

---

## 4. Deploy to Hugging Face Spaces (free CPU) — step by step

> The same `serve/` code runs locally, on HF CPU now, and on a GPU host later with no changes.

### 4.1 Authenticate (do this in YOUR terminal, never paste a token into a chat)
```bash
python -c "from huggingface_hub import login; login()"   # paste a WRITE token (hidden)
```
Get a Write token at https://huggingface.co/settings/tokens. Verify:
```bash
python -c "from huggingface_hub import whoami; print(whoami()['name'])"
```

### 4.2 Make the fp16 weights (this is the step that the 1 GB cap forces)
HF **free Spaces cap a repo at 1 GB**, but the fp32 weights total ~1.6 GB. Shrink them to fp16
(~0.8 GB) — they up-cast back to fp32 automatically at load, so nothing else changes:
```bash
python serve/shrink_checkpoints_fp16.py     # checkpoints/ → checkpoints_fp16/
```

### 4.3 Push the Space
```bash
python serve/deploy_hf.py
```
This creates/updates `‹you›/skin-analyser-api`, then uploads `deploy/Dockerfile`,
`deploy/README.md`, `serve/`, and the **fp16** `checkpoints_fp16/` → `checkpoints/` (large
files via LFS, automatic). It prints your live URL.

### 4.4 Watch the build & verify
On the Space page, the status goes **Building → App starting → Running** (first build is a few
minutes; later builds reuse cached layers). Then:
```bash
curl https://‹you›-skin-analyser-api.hf.space/health
# {"status":"ok","loaded":["skin_type","acne_severity","oily_seg","age","wrinkle"],"missing":[]}
curl -F "file=@face.jpg" https://‹you›-skin-analyser-api.hf.space/analyze
```

### 4.5 Visibility
`deploy_hf.py` requests **public** (simplest — your app calls it with no token). A **private**
Space's public URL returns **404** to anyone without the token, so for an app you either keep
it public or front it with a small backend that holds the token. To flip an existing Space:
```python
from huggingface_hub import HfApi
HfApi().update_repo_settings("‹you›/skin-analyser-api", repo_type="space", private=False)
```

---

## 5. Troubleshooting — the exact failures from the first deploy

| Symptom | Cause | Fix |
|---------|-------|-----|
| Build error: `COPY checkpoints/ … "/checkpoints": not found` | Weights never uploaded — the deploy "succeeded" but committed 0 checkpoints | The upload pattern `"**/*.pt"` requires a sub-folder and silently matched **nothing** (files are top-level). Use `["*.pt", "**/*.pt"]` (already fixed in `deploy_hf.py`). |
| `403 Forbidden: Repository storage limit reached (Max: 1 GB)` | fp32 weights are ~1.6 GB | Ship **fp16** weights (`shrink_checkpoints_fp16.py`, ~0.8 GB). §4.2. |
| Space says **Running** but the URL returns a Hugging Face **404** page | The Space is **private** | Make it public, or send `Authorization: Bearer <token>`. §4.5. |
| `/analyze` → `503 No models loaded` | `checkpoints/` didn't reach the image | Confirm the 5 `.pt` are committed (`HfApi().list_repo_files(...)`); rebuild. |
| `No files have been modified… Skipping` during upload | The upload matched 0 files | Same root cause as the first row — check `allow_patterns` vs where the files actually sit. |
| Build is slow / model load takes a minute on wake | Free CPU + cold start | Expected. The image is cached, so waking reloads models (~1 min), not a full rebuild. Add a spinner in the app. |

---

## 6. Deploy to Salad / any GPU host (sub-second responses)

When you outgrow the free CPU tier, the **same `serve/` code** runs on GPU with no changes —
`serve/analyzer.py` auto-selects CUDA when available. Use the GPU Dockerfile
[`deploy/Dockerfile.gpu`](deploy/Dockerfile.gpu) (CUDA base, port 8000).

### 6.0 Recommended: build in the cloud (GitHub Actions → GHCR)

Building the ~6 GB image locally needs ~15 GB of free disk and a slow ~6 GB upload. Instead,
let GitHub build and host it — the workflow
[`.github/workflows/build-and-push.yml`](.github/workflows/build-and-push.yml) does it on
GitHub's runners and pushes to **GHCR** (GitHub's registry; no Docker Hub needed). Weights are
fetched from the public HF Space at build time, so no Kaggle creds are required in CI.

1. **Push this repo to GitHub** (create an empty repo at github.com/new, then):
   ```bash
   git remote add origin https://github.com/<you>/skin-analyser.git
   git push -u origin main
   ```
2. The Action runs automatically (watch the **Actions** tab). On success it publishes
   `ghcr.io/<you>/skin-analyser:latest`.
3. **Make the package public** so Salad can pull it without a token: your GitHub profile →
   **Packages** → `skin-analyser` → **Package settings** → **Change visibility → Public**.
   (Or keep it private and give Salad a GHCR read token.)
4. Skip to **§6.3** and use `ghcr.io/<you>/skin-analyser:latest` as the Salad image.

### 6.1 Alternative: build + smoke-test locally
```powershell
python serve/fetch_checkpoints.py                       # weights into checkpoints/ (if not already)
docker build -f deploy/Dockerfile.gpu -t <dockerhub-user>/skin-analyser:v1 .
docker run --rm -p 8000:8000 <dockerhub-user>/skin-analyser:v1   # CPU is fine just to confirm it serves
curl http://localhost:8000/health                       # all 5 models under "loaded"
```
First build is large (~5 GB CUDA base + ~1.6 GB weights baked in → ~7 GB image).

### 6.2 Push to a registry
```powershell
docker login
docker push <dockerhub-user>/skin-analyser:v1
```
Keep the repo **private** if you don't want the weights public (Salad can pull private images with creds).

### 6.3 Create the Salad Container Group (portal.salad.com)
1. **Container Groups → Deploy a Container Group.**
2. **Image:** `<dockerhub-user>/skin-analyser:v1` (add Docker Hub user + token if private).
3. **Resources:** 4 vCPU · 16 GB RAM · **GPU with ≥ 8 GB VRAM** (our models use ~2–3 GB).
4. **Replicas:** start at 1 (nodes are interruptible; the service is stateless, so 2–3 adds resilience).
5. **Networking → enable Container Gateway, port `8000`** → gives a public HTTPS URL that load-balances replicas.
6. **Health probes** → HTTP GET `/health` on port 8000. Use a **generous startup grace**
   (period 15 s, failure threshold ~40 ≈ 10 min) because the first boot pulls a 7 GB image + loads weights.
7. **Deploy**, then watch the logs until uvicorn starts and `/health` succeeds.

### 6.4 Test + call
```powershell
curl https://<your-salad-url>/health
curl -F "file=@face.jpg" https://<your-salad-url>/analyze
```
Same JSON shape as everywhere else. From Flutter, just point `apiBase` at the Salad URL.

### 6.5 Salad notes
- **Cost:** GPU billed per second while replicas run — scale to 0 / delete the group when idle.
- **Interruptibility:** Salad can reclaim a node anytime; stateless service handles it — keep ≥1 replica.
- **Cold start:** the 7 GB image pull + model load takes a few minutes on a fresh replica (the startup probe covers it).
- **Smaller image:** to avoid baking 1.6 GB of weights in, change `Dockerfile.gpu` to run
  `serve/fetch_checkpoints.py` at startup with `KAGGLE_USERNAME`/`KAGGLE_KEY` as Salad env vars.

> **Alternative GPU hosts:** the same image runs on Modal, RunPod, or a paid HF Spaces GPU tier
> (Settings → Hardware) — no code change. Salad is just the cheapest pay-per-second option here.
