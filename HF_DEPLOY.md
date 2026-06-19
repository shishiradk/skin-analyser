# Deploying the Skin Analyser API to Hugging Face Spaces (free CPU)

Start-to-finish, no prior experience assumed. End result: a public HTTPS endpoint your
Flutter app can call, for **$0**. ~10–15 s per image on the free CPU tier.

The same `serve/` code as the Salad path — only the host changes.

---

## 0. Prerequisites (one-time)

1. **Hugging Face account** — https://huggingface.co/join
2. **HF access token** — https://huggingface.co/settings/tokens → New token → **Write** role. Copy it.
3. **Git + Git LFS** on your machine:
   ```powershell
   git --version
   git lfs install        # if missing: https://git-lfs.com
   ```
4. **Kaggle token** (to download the weights) — kaggle.com → Settings → API → Create New Token → put `kaggle.json` at `C:\Users\<you>\.kaggle\kaggle.json`.

---

## 1. Get the weights locally

From the project root (`c:\skin analyser`):
```powershell
pip install kaggle
python serve/fetch_checkpoints.py
```
`checkpoints/` now holds the 5 `.pt` files (~1.6 GB).

---

## 2. Create the Space

1. https://huggingface.co/new-space
2. **Owner:** you · **Space name:** `skin-analyser-api`
3. **SDK:** **Docker** → **Blank**
4. **Visibility:** Public is simplest (weights become downloadable — fine for a demo). Choose Private if you want them hidden (free tier allows it).
5. **Create Space.**

---

## 3. Put your files in the Space repo

Clone the (empty) Space repo somewhere **outside** this project:
```powershell
cd C:\Users\<you>
git clone https://huggingface.co/spaces/<user>/skin-analyser-api
cd skin-analyser-api
```
(When git asks for a password, paste your **HF write token**.)

Copy these in from `c:\skin analyser`:
- the whole **`serve\`** folder
- the whole **`checkpoints\`** folder
- **`hf-space\Dockerfile`**  → save as `Dockerfile` (repo root)
- **`hf-space\README.md`**   → save as `README.md` (repo root)

Your Space repo should look like:
```
skin-analyser-api/
├── Dockerfile
├── README.md
├── serve/         (analyzer.py, api.py, __init__.py, ...)
└── checkpoints/   (the 5 .pt files)
```

---

## 4. Track the weights with Git LFS, then push

```powershell
git lfs track "*.pt"
git add .gitattributes
git add Dockerfile README.md serve checkpoints
git commit -m "Skin Analyser API"
git push
```
The push uploads ~1.6 GB via LFS — let it finish (one-time). If push asks for credentials,
username = your HF username, password = your **write token**.

---

## 5. Watch it build & go live

On the Space page, the **Building** status appears automatically. Open the **Logs** tab:
- Docker build runs (installs torch CPU + deps, bakes the weights).
- Then uvicorn starts and loads the 5 models (~30–60 s).
- Status flips to **Running**.

Your API base URL is:
```
https://<user>-skin-analyser-api.hf.space
```

---

## 6. Test it

```powershell
curl https://<user>-skin-analyser-api.hf.space/health
curl -F "file=@path\to\face.jpg" https://<user>-skin-analyser-api.hf.space/analyze
```
`/health` should list all 5 models in `loaded`; `/analyze` returns the analysis JSON.

---

## 7. Call from Flutter

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;

const apiBase = 'https://<user>-skin-analyser-api.hf.space';

Future<Map<String, dynamic>> analyzeFace(String imagePath) async {
  final req = http.MultipartRequest('POST', Uri.parse('$apiBase/analyze'))
    ..files.add(await http.MultipartFile.fromPath('file', imagePath));
  final res = await http.Response.fromStream(await req.send());
  if (res.statusCode != 200) {
    throw Exception('analyze failed: ${res.statusCode} ${res.body}');
  }
  return jsonDecode(res.body) as Map<String, dynamic>;
}
```

---

## Notes & troubleshooting

- **Free tier:** 2 vCPU, **16 GB RAM** (our models ~1.5 GB fit comfortably), runs the Docker container at $0.
- **Sleeping:** free Spaces sleep after inactivity. First request after sleep is a **cold start** — the image is cached so it's ~1 min to reload models, not a full rebuild. Add a loading spinner in the app.
- **Build fails on disk/size:** keep the Space **public** (more generous), and make sure only `serve/` + `checkpoints/` are in the repo (the `.dockerignore` in this project already excludes notebooks/old code if you build locally).
- **`503` from `/analyze`:** models didn't load → check Logs; usually `checkpoints/` didn't get committed (verify `git lfs ls-files` shows the 5 `.pt`).
- **Faster later:** when you want <1 s responses, the *same container* goes to a GPU host — switch the Space to a paid GPU hardware tier in Settings, or move to Salad/Modal (see `DEPLOY.md`). No code changes.
- **Privacy/licensing:** a public Space exposes the weights, which are derivatives of non-commercial datasets — keep it Private if you plan to commercialise.
