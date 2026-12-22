"""
Train and evaluate one face concern (dark circles first), with per-skin-tone checks.

    # pilot / real data, on Kaggle (GPU, internet on for the DINOv2 download):
    python -m train.train_concern --attr dark_circles --source collect \
        --labels labels_mean.csv --images collect_data/images --photos collect_data/photos.jsonl \
        --mode probe            # frozen DINOv2 + ordinal head: fast, the pilot check
    python -m train.train_concern ... --mode finetune   # whole backbone, once the pilot passes

    # pipeline shake-out on public data (Apache 2.0, 200 graded images, NOT for shipping):
    python -m train.train_concern --attr dark_circles --source killa92 --grade-max 5 \
        --labels data/killa92/<sheet>.xlsx --images data/killa92 --mode probe

What it writes to --out (default runs/<attr>-<mode>):
    model.pt              head (+ backbone when fine-tuned) and everything needed to load it
    predictions_test.csv  file, person, monk_group, true, pred (held-out people only)
    report.json           metrics, baselines, per-tone report, repeatability, ship verdict

The test people are chosen before training (train/data.split_by_person) and touched once, at
the end. Nothing here decides to ship: report.json says whether the pre-registered bar in
docs/TRAINING-PLAN.md section 5 is met, and a person decides.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import data as D  # noqa: E402
from train import model as Mdl  # noqa: E402
from eval import per_tone_report as PT  # noqa: E402
from eval.probe_new_concerns import spearman  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _size(attr: str, side: int) -> Tuple[int, int]:
    """(width, height), multiples of 14 for ViT-B/14. The eye strip is about 2:1."""
    w = side // 14 * 14
    h = (side // 2) // 14 * 14 if attr in D.EYE_ATTRS else w
    return w, h


class CropSet(Dataset):
    def __init__(self, items: Sequence[Tuple[D.Record, Path]], wh: Tuple[int, int], train: bool):
        self.items, self.wh, self.train = list(items), wh, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, p = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.train:
            # geometry and brightness only: hue / saturation jitter would teach the model to
            # ignore the very colour that dark circles and redness are made of
            if random.random() < 0.5:
                img = img[:, ::-1]
            h, w = img.shape[:2]
            s = random.uniform(0.88, 1.0)
            ch, cw = int(h * s), int(w * s)
            y, x = random.randint(0, h - ch), random.randint(0, w - cw)
            img = img[y:y + ch, x:x + cw]
            img = np.clip(img * random.uniform(0.9, 1.1), 0, 1)
        img = cv2.resize(np.ascontiguousarray(img), self.wh, interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())
        return x, torch.tensor(r.grade, dtype=torch.float32), i


def _sampler(items) -> WeightedRandomSampler:
    """Every Monk group equally often per epoch (unknown tone counts as its own group)."""
    groups = [r.monk_group or "unknown" for r, _ in items]
    counts = {g: groups.count(g) for g in set(groups)}
    w = [1.0 / counts[g] for g in groups]
    return WeightedRandomSampler(w, num_samples=len(items), replacement=True)


@torch.no_grad()
def predict(model, items, wh, device, batch) -> np.ndarray:
    model.eval()
    dl = DataLoader(CropSet(items, wh, False), batch_size=batch, shuffle=False)
    out = np.zeros(len(items), np.float32)
    for x, _, idx in dl:
        out[idx.numpy()] = Mdl.expected_grade(model(x.to(device))).cpu().numpy()
    return out


def _metrics(true: np.ndarray, pred: np.ndarray) -> Dict:
    if len(true) == 0:
        return {}
    rho = spearman(true, pred)
    return {"n": int(len(true)), "mae": round(float(np.abs(true - pred).mean()), 3),
            "within_1": round(float((np.abs(true - pred) <= 1.0).mean()), 3),
            "spearman": None if rho is None else round(rho, 3)}


def _rule_baseline(attr: str, train_items, test_items) -> Optional[Dict]:
    """The current beta measurement, mapped to the grade scale by a straight line fitted on the
    TRAIN people. A trained model has to beat this to be worth shipping."""
    if attr != "dark_circles":
        return None
    from serve import concerns as C

    def feat(items):
        xs = []
        for r, _ in items:
            bgr = cv2.imread(str(r.path))
            if bgr is None:
                xs.append(np.nan)
                continue
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lm = r.landmarks if r.landmarks is not None else D.detect_landmarks(img)
            b = C.measure(img, lm, None, overlays=False)["beta"]["under_eye_darkness"] if lm is not None else {}
            xs.append(float(b["darker_by_L"]) if b.get("status") == "ok" else np.nan)
        return np.array(xs, np.float32)

    xtr, xte = feat(train_items), feat(test_items)
    ytr = np.array([r.grade for r, _ in train_items], np.float32)
    yte = np.array([r.grade for r, _ in test_items], np.float32)
    ok = ~np.isnan(xtr)
    if ok.sum() < 5:
        return {"note": "the rule-based measure abstained on too many training photos"}
    a, b = np.polyfit(xtr[ok], ytr[ok], 1)
    okt = ~np.isnan(xte)
    pred = np.where(okt, a * np.nan_to_num(xte) + b, ytr.mean())
    return {"measured_share_test": round(float(okt.mean()), 3), **_metrics(yte, pred),
            "fit": {"slope": round(float(a), 4), "intercept": round(float(b), 3)}}


def _repeatability(items, pred) -> Optional[float]:
    by: Dict[str, List[float]] = {}
    for (r, _), p in zip(items, pred):
        by.setdefault(r.person, []).append(float(p))
    sds = [float(np.std(v, ddof=1)) for v in by.values() if len(v) >= 2]
    return round(float(np.mean(sds)), 3) if sds else None


def _label_flags(a) -> List[str]:
    """Reasons a run can never ship, read from the data itself: draft (model) grades in the
    labels file, or photos imported as research-prototype only."""
    flags = []
    try:
        with open(a.labels, newline="", encoding="utf-8") as fh:
            if any((r.get("label_kind") or "") == "model_draft" for r in csv.DictReader(fh)):
                flags.append("trained on draft model grades, not human grades")
    except (OSError, UnicodeDecodeError):
        pass
    if a.photos and Path(a.photos).exists():
        for ln in Path(a.photos).read_text(encoding="utf-8").splitlines():
            if '"use": "prototype_only"' in ln:
                flags.append("includes photos licensed or consented for research prototypes only")
                break
    return flags


def train(a) -> Dict:
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out or f"runs/{a.attr}-{a.mode}")
    out.mkdir(parents=True, exist_ok=True)

    if a.source == "collect":
        recs = D.load_collect(Path(a.labels), Path(a.images), Path(a.photos) if a.photos else None, a.attr)
    else:
        recs = D.load_killa92(Path(a.labels), Path(a.images), a.attr)
    if not recs:
        raise SystemExit("no graded photos found")
    label_flags = _label_flags(a)
    crops = D.build_crops(recs, a.attr, out / "crops", width=max(a.size, 448))
    split = D.split_by_person([r for r, _ in crops], a.test_frac, a.val_frac, a.seed)
    where = {id(r): k for k, v in split.items() for r in v}
    items: Dict[str, List] = {"train": [], "val": [], "test": []}
    for r, p in crops:
        items[where[id(r)]].append((r, p))
    print({k: len(v) for k, v in items.items()}, "photos;", len(recs) - len(crops), "dropped (no face)")

    wh = _size(a.attr, a.size)
    n_grades = a.grade_max + 1
    backbone, dim = Mdl.build_backbone(a.backbone, a.init_from)
    model = Mdl.ConcernModel(backbone, dim, n_grades).to(device)
    if a.mode == "probe":
        for p in model.backbone.parameters():
            p.requires_grad = False
        params = [{"params": model.head.parameters(), "lr": a.lr_head}]
    else:
        params = [{"params": model.head.parameters(), "lr": a.lr_head},
                  {"params": model.backbone.parameters(), "lr": a.lr_backbone}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    dl = DataLoader(CropSet(items["train"], wh, True), batch_size=a.batch, sampler=_sampler(items["train"]),
                    num_workers=a.workers, drop_last=len(items["train"]) > a.batch)

    best, best_state, history, bad = math.inf, None, [], 0
    yv = np.array([r.grade for r, _ in items["val"]], np.float32)
    for ep in range(a.epochs):
        model.train()
        if a.mode == "probe":
            model.backbone.eval()
        tot, n = 0.0, 0
        for x, y, _ in dl:
            x, y = x.to(device), y.to(device)
            loss = Mdl.ordinal_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        sched.step()
        val = _metrics(yv, predict(model, items["val"], wh, device, a.batch)) if items["val"] else {}
        history.append({"epoch": ep + 1, "train_loss": round(tot / max(n, 1), 4), **{f"val_{k}": v for k, v in val.items()}})
        print(history[-1])
        score = val.get("mae", tot / max(n, 1))
        if score < best - 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- the one look at the held-out people ----
    test = items["test"]
    yt = np.array([r.grade for r, _ in test], np.float32)
    pt = predict(model, test, wh, device, a.batch)
    ytr = np.array([r.grade for r, _ in items["train"]], np.float32)
    const = float(ytr.mean())
    scale = 4.0 / a.grade_max                     # per-tone bar is written for a 0-4 scale
    rows = [{"true": float(t) * scale, "pred": float(p) * scale, "group": r.monk_group,
             "pid": r.person} for (r, _), t, p in zip(test, yt, pt)]
    tone = PT.report(rows, const * scale) if rows else {"verdict": "no test photos"}
    model_m = _metrics(yt, pt)
    const_m = _metrics(yt, np.full_like(yt, const))
    rule = _rule_baseline(a.attr, items["train"], test) if not a.skip_rule_baseline else None
    rep_sd = _repeatability(test, pt)
    reasons = []
    if not model_m or model_m["mae"] > 0.8 * const_m["mae"]:
        reasons.append("does not beat the constant guess by 20%")
    if rule and "mae" in rule and model_m and model_m["mae"] >= rule["mae"]:
        reasons.append("does not beat the rule-based beta measurement")
    if tone.get("verdict") != "PASS":
        reasons.append("per-skin-tone check: " + str(tone.get("verdict")))
    if rep_sd is not None and rep_sd * scale > 0.5:
        reasons.append("the same person's photos disagree by more than 0.5 grade")
    if a.source != "collect":
        reasons.append("trained on public prototype data, not the consented global set")
    reasons += label_flags
    report = {
        "attr": a.attr, "mode": a.mode, "backbone": a.backbone, "source": a.source, "label_flags": label_flags,
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "grade_max": a.grade_max,
        "input_wh": list(wh), "split_photos": {k: len(v) for k, v in items.items()},
        "split_people": {k: len({r.person for r, _ in v}) for k, v in items.items()},
        "history": history, "test": model_m, "constant_baseline": const_m, "rule_baseline": rule,
        "repeatability_sd": rep_sd, "per_tone": tone,
        "ship_ready": not reasons, "not_ready_because": reasons,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    with open(out / "predictions_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "participant_id", "monk_group", "true", "pred"])
        for (r, _), t, p in zip(test, yt, pt):
            w.writerow([r.path.name, r.person, r.monk_group or "", round(float(t), 3), round(float(p), 3)])
    state = model.state_dict() if a.mode == "finetune" else {"head." + k: v for k, v in model.head.state_dict().items()}
    torch.save({"model_state": state, "attr": a.attr, "backbone": a.backbone, "mode": a.mode,
                "n_grades": n_grades, "input_wh": list(wh),
                "crop": "eye_strip" if a.attr in D.EYE_ATTRS else "face_crop",
                "label_provenance": ("consented global collection, mean of 3 graders" if a.source == "collect"
                                     else "killa92: one unnamed annotator, prototype only"),
                "report": {k: report[k] for k in ("test", "constant_baseline", "per_tone", "ship_ready", "not_ready_because")}},
               out / "model.pt")
    print(json.dumps({k: report[k] for k in ("test", "constant_baseline", "rule_baseline", "ship_ready", "not_ready_because")}, indent=1))
    return report


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr", required=True, choices=list(D.EYE_ATTRS + D.FACE_ATTRS))
    ap.add_argument("--source", choices=["collect", "killa92"], default="collect")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--photos", default=None, help="collect_data/photos.jsonl (landmarks, person, tone)")
    ap.add_argument("--grade-max", type=int, default=4)
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--init-from", default="", help="start from the app's acne or skin-type checkpoint backbone")
    ap.add_argument("--mode", choices=["probe", "finetune"], default="probe")
    ap.add_argument("--size", type=int, default=448, help="input width in px (eye strip height is half)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-rule-baseline", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse())
