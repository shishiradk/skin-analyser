# Deploying the Skin Analyser API to Salad

A start-to-finish guide: build the container, push it to a registry, run it on
SaladCloud GPU, and call it from your app. No prior container experience assumed.

The service (`serve/api.py`) exposes:
- `GET /health` → which models loaded + device
- `POST /analyze` → multipart form field `file` = a face image → analysis JSON

---

## 0. One-time prerequisites

Install / create accounts for:
1. **Docker Desktop** — https://www.docker.com/products/docker-desktop/ (the build tool). After install, `docker --version` should work.
2. **A container registry** — easiest is **Docker Hub** (free): https://hub.docker.com → sign up → note your username.
3. **A SaladCloud account** — https://portal.salad.com → sign up, add billing (GPU is pay-per-second).
4. **Kaggle API token** (to fetch checkpoints) — kaggle.com → Settings → API → **Create New Token** → saves `kaggle.json`. Put it at `C:\Users\<you>\.kaggle\kaggle.json`.

---

## 1. Get the trained weights into `checkpoints/`

From the project root (`c:\skin analyser`):

```powershell
pip install kaggle
python serve/fetch_checkpoints.py
```

This pulls the 5 `.pt` files (~1.6 GB) from your Kaggle datasets. When it finishes,
`checkpoints/` should contain (nested is fine):
`classifier_dinov2_final.pt`, `acne_severity_dinov2_final.pt`, `seg_unetpp_final.pt`,
`age_vitb16_final.pt`, `wrinkle_best.pt`.

> If `kaggle` can't authenticate, double-check `kaggle.json` is in `~/.kaggle/` (or set
> `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars).

---

## 2. Build the image

```powershell
# replace <dockerhub-user> with your Docker Hub username
docker build -t <dockerhub-user>/skin-analyser:v1 .
```

First build is slow (downloads a ~5 GB PyTorch CUDA base + bakes in the 1.6 GB weights →
final image ≈ 7 GB). Subsequent builds are cached.

**Smoke-test it locally** (CPU is fine just to confirm it serves):
```powershell
docker run --rm -p 8000:8000 <dockerhub-user>/skin-analyser:v1
# in another terminal:
curl http://localhost:8000/health
curl -F "file=@path\to\face.jpg" http://localhost:8000/analyze
```
`/health` should list all 5 models under `loaded`.

---

## 3. Push to Docker Hub

```powershell
docker login                                   # enter Docker Hub user + password/token
docker push <dockerhub-user>/skin-analyser:v1
```

Pushing ~7 GB takes a while on home upload speeds — let it run. Keep the repo **private**
if you don't want the weights public (Salad can pull private images with creds, see below).

---

## 4. Create the Salad Container Group

In the **Salad Portal** (portal.salad.com):

1. **Container Groups** → **Deploy a Container Group**.
2. **Configure Container:**
   - **Image Source** → Docker Hub → image name: `<dockerhub-user>/skin-analyser:v1`
   - If the repo is **private**: expand the registry-auth section and enter your Docker Hub username + an access token.
3. **Resources:**
   - **vCPU:** 4   **Memory:** 16 GB (the weights + PyTorch need headroom)
   - **GPU:** pick any with **≥ 8 GB VRAM** (e.g. RTX 3060 12 GB / 3090 / 4090). Our 5 models need ~2–3 GB VRAM, so 8 GB is plenty.
4. **Replica count:** start with **1** (Salad nodes are interruptible; bump to 2–3 later for resilience — the service is stateless so replicas are independent).
5. **Networking → enable Container Gateway:**
   - **Port:** `8000`
   - This gives you a public **HTTPS** URL that load-balances across replicas.
   - (Optional) require Salad token auth on the gateway if you don't want it open.
6. **Health Probes** (so Salad only routes to ready replicas):
   - **Startup probe:** HTTP GET, path `/health`, port `8000`. Set a generous grace — period `15s`, failure threshold `40` (≈10 min) because the first boot pulls a 7 GB image and loads 1.5 GB of weights.
   - **Readiness / Liveness:** HTTP GET `/health`, port `8000`, period `30s`.
7. **Deploy.**

The group will pull the image and start. First start is slow (big image + model load);
watch the **logs** tab — you want to see uvicorn start and `/health` succeed.

---

## 5. Test the live endpoint

Once a replica is **Running** and the gateway shows a URL (e.g. `https://xxxx.salad.cloud`):

```powershell
curl https://<your-salad-url>/health
curl -F "file=@path\to\face.jpg" https://<your-salad-url>/analyze
```

You should get the same JSON shape the validation produced:
```json
{ "status": "success",
  "skin_type": {"label": "oily", "confidence": 0.87, ...},
  "acne": {"grade": 1, "label": "moderate", "confidence": 0.83, ...},
  "wrinkle": {"severity_class": 1, "label": "mild", ...},
  "age": {"predicted_age": 18.7, "mae_years": 4.4},
  "oily_regions": {"oily_percentage": 34.3, ...} }
```

---

## 6. Call it from Flutter

```dart
import 'package:http/http.dart' as http;

Future<Map<String, dynamic>> analyzeFace(String imagePath) async {
  final uri = Uri.parse('https://<your-salad-url>/analyze');
  final req = http.MultipartRequest('POST', uri)
    ..files.add(await http.MultipartFile.fromPath('file', imagePath));
  final res = await http.Response.fromStream(await req.send());
  return jsonDecode(res.body) as Map<String, dynamic>;
}
```

---

## Notes & troubleshooting

- **Cost:** GPU billed per second while replicas run. Scale replicas to 0 (or delete the group) when idle. A mid-tier GPU is roughly a few cents/hour — check current Salad pricing.
- **Interruptibility:** Salad reclaims nodes; a replica can restart anytime. The service is stateless so this is fine — keep ≥1 replica (or 2+) for availability.
- **Cold start latency:** the 7 GB image pull + model load means a fresh replica takes a few minutes before it's ready. The startup probe covers this; just don't expect instant first response.
- **Smaller image option:** if 7 GB is painful to push/pull, I can rework the Dockerfile to download checkpoints from Kaggle at container startup (image drops to ~5 GB, but needs `KAGGLE_USERNAME`/`KAGGLE_KEY` set as Salad env vars). Ask and I'll switch it.
- **No `/analyze` response / 503:** means models didn't load — check the logs; usually `checkpoints/` wasn't baked in (rebuild after step 1) or VRAM too small (use an 8 GB+ GPU).
- **`face not detected`-type oddities:** the models run on the whole uploaded image. For best results send a reasonably tight, front-facing face crop (same as the training data).
