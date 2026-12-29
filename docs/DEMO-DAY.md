# Demo day runbook

The backend runs on a laptop in the room. Phones join the laptop's hotspot and the app points
at the laptop's IP. No college wifi, no internet, no cold start, ~5 s per scan.

The public Space is the **fallback**, not the plan: it sleeps when idle (first request 30–60 s),
its CPU is slower than a laptop, and college internet is the single most likely thing to fail.

---

## The day before

```bash
cd "skin analyser"
pip install -r requirements.txt
python serve/fetch_checkpoints_hf.py          # 5 checkpoints + yunet.onnx, ~580 MB, once
python -m uvicorn serve.api:app --host 0.0.0.0 --port 8000
```

Then, from a **phone on the same hotspot**, open `http://<laptop-ip>:8000/health` in the
browser. You must see `"status":"ok"` and five models in `loaded`. If the phone cannot reach
it, it is Windows Firewall — see below. Do this the day before, not in the room.

Open `http://<laptop-ip>:8000/` on the phone as well: the bundled test page uses the camera
and is the fastest way to confirm the whole pipeline works on a real face before the app is
involved.

### Finding the laptop's IP

```
ipconfig            → look for the adapter named "Local Area Connection* N" (the hotspot)
                      or "Wi-Fi", line "IPv4 Address"
```

With Windows Mobile Hotspot on, the laptop is normally `192.168.137.1`. Put it in the app's
base-URL setting — the app must not hard-code it.

### Windows Firewall (the usual reason a phone can't connect)

Run once, as Administrator:

```
netsh advfirewall firewall add rule name="Skin Analyser API" dir=in action=allow protocol=TCP localport=8000
```

---

## In the room

1. Plug the laptop in. Power settings → **never sleep, never turn off display** while
   plugged in. A sleeping laptop is a dead backend.
2. Turn on **Mobile Hotspot** (Settings → Network → Mobile hotspot). Note the network name
   and password; write them on the table.
3. Start the server:
   ```
   python -m uvicorn serve.api:app --host 0.0.0.0 --port 8000
   ```
   Wait for the models to load (~15 s). Confirm `/health` from a phone.
4. Set the app's base URL to `http://192.168.137.1:8000` (or whatever `ipconfig` said).
5. Do one scan yourself before anyone else does.

---

## When a crowd forms

Nothing is broken. One laptop CPU does one scan at a time, ~5 s each, and the server queues
everyone in order. The app shows `queue.ahead` and an ETA — **the countdown is real**. Eight
people at once means the last one waits ~40 s and is told so from the moment they tap.

What makes it worse: re-tapping. Every new submit goes to the back of the line. If the app
is showing a position, tell people to wait for it.

Watch the queue from the laptop: `http://127.0.0.1:8000/v2/queue`.

If it is genuinely too slow for the size of the crowd, the lever is the wrinkle model
(3.4 s of the 5 s — it runs at 1024 px). There is no switch for it yet; ask the backend owner
before the day if you expect 20+ people at once.

---

## If the laptop fails

Fallback to the public Space:

```
https://shishir11-skin-analyser-api.hf.space
```

**Warm it up 10 minutes before you need it** — open `/health` in a browser and wait for it
to answer. The first request after it has been asleep takes 30–60 s, and it will look dead
until then. It is slower per scan (~6–8 s) and depends on college internet.

---

## What to say if someone asks "is it accurate?"

Honest answers are on the `/v2/metrics` page and in every result's `models` block. The short
version: real human labels for every deployed model; validation numbers are on each dataset's
own held-out split, not on phone selfies; age is ±3 y for young faces and ±6–9 y for older
ones and the API says so per prediction; skin type is not read from the photo, because that was right only 36.5%
of the time on photos it had never seen, so three optional questions ask the person instead; it never stores a photo and never names a disease.
