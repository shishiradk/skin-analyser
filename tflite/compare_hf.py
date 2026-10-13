"""Real-photo check: HF Space (PyTorch) vs local PyTorch vs local TFLite, same serving pipeline.
Read-only against the Space (POST /v2/scans stores no image). Pushes nothing anywhere."""
import sys, json, time, glob, os, urllib.request
import numpy as np, cv2, torch, torch.nn as nn
import tensorflow as tf
sys.path.insert(0, ".")
from serve.analyzer import SkinAnalyzer

BASE = "https://shishir11-skin-analyser-api.hf.space"
OUT = "tflite/out"
TFL = {"oily_seg": "oily_seg_float32.tflite", "wrinkle": "wrinkle_float32.tflite"}

class TFLiteModule(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.it = tf.lite.Interpreter(model_path=path); self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]; self.o = self.it.get_output_details()[0]
    def forward(self, x):                      # NCHW torch -> NHWC tflite -> back to torch
        a = x.permute(0, 2, 3, 1).contiguous().numpy().astype(np.float32)
        self.it.set_tensor(self.i["index"], a); self.it.invoke()
        y = torch.from_numpy(self.it.get_tensor(self.o["index"]).copy())
        return y.permute(0, 3, 1, 2) if y.ndim == 4 else y

def hf_scan(path):
    import uuid
    b = uuid.uuid4().hex
    data = open(path, "rb").read()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"f.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(BASE + "/v2/scans", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    sid = json.load(urllib.request.urlopen(req, timeout=120))["scan_id"]
    for _ in range(60):
        r = json.load(urllib.request.urlopen(f"{BASE}/v2/scans/{sid}", timeout=60))
        if r["status"] != "pending": return r
        time.sleep(2)
    return {"status": "timeout"}

def rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        from PIL import Image; im = np.array(Image.open(path).convert("RGB")); return im
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

an = SkinAnalyzer(checkpoint_dir="checkpoints", device="cpu")
pt = {}
imgs = sorted(p for p in glob.glob("faces/*") if p.lower().endswith((".jpg",".jpeg",".png",".webp")))
for p in imgs:
    pt[p] = an.analyze(rgb(p))
pt512 = {}
sv = an.sizes['wrinkle']; an.sizes['wrinkle'] = 512
for p in imgs: pt512[p] = an.analyze(rgb(p))
an.sizes['wrinkle'] = 512  # tflite export size
tfl = {}
orig = {k: an.models[k] for k in TFL}
for k, f in TFL.items(): an.models[k] = TFLiteModule(os.path.join(OUT, f))
for p in imgs: tfl[p] = an.analyze(rgb(p))
for k in TFL: an.models[k] = orig[k]

rows = []
for p in imgs:
    hf = hf_scan(p)
    json.dump(hf, open(f"tflite/out/hf_{os.path.basename(p)}.json", "w"), indent=1)
    rows.append(dict(file=os.path.basename(p), hf_status=hf.get("status"),
        face=pt[p]["face_detected"],
        wr_pt=pt[p]["wrinkle"]["coverage_percent"], wr_pt512=pt512[p]["wrinkle"]["coverage_percent"], wr_tfl=tfl[p]["wrinkle"]["coverage_percent"],
        wr_served_size=sv, wr_sev_pt=pt[p]["wrinkle"]["label"], wr_sev_tfl=tfl[p]["wrinkle"]["label"],
        oily_pt=pt[p]["oily_regions"]["class_areas"], oily_tfl=tfl[p]["oily_regions"]["class_areas"],
        st_pt=pt[p]["skin_type"]))
json.dump(rows, open("tflite/out/compare_rows.json", "w"), indent=1, default=str)
for r in rows: print(json.dumps(r, default=str))
