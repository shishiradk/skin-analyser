"""The concern training pipeline (train/), run end to end on synthetic faces with a tiny CNN.

This proves the plumbing: person-level split, crops, tone-balanced training, ordinal head,
held-out evaluation, baselines, per-tone report, saved model. It says nothing about how good a
real DINOv2 model on real graded photos will be."""
from __future__ import annotations

import csv
import json

import cv2
import numpy as np
import pytest
import torch

from eval import synthetic_face as S
from serve import concerns as C
from train import data as D
from train import model as Mdl
from train import train_concern as T

TONES = {"1-3": (72.0, 9.0, 15.0), "4-5": (60.0, 12.0, 19.0), "6-7": (48.0, 13.0, 20.0), "8-10": (36.0, 11.0, 16.0)}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    (root / "images").mkdir()
    photos, rows = [], []
    rng = np.random.default_rng(0)
    i = 0
    for g, lab in TONES.items():
        for k in range(8):
            pid = f"p{i:03d}"
            i += 1
            grade = int(rng.integers(0, 5))
            for n in (1, 2):
                img, lm = S.synthetic_face(lab, scale=1.0, seed=i * 7 + n)
                M, _ = C.align(lm)
                img = S.shift_lab(img, S.under_eye_weight(M, img.shape), dL=-2.5 * grade)
                img = S.phone_pipeline(img, seed=n)
                f = f"{pid}_{n}.jpg"
                cv2.imwrite(str(root / "images" / f), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                photos.append({"participant_id": pid, "file": f, "landmarks": lm.tolist(),
                               "self_reported": {"self_tone_monk": {"1-3": "2", "4-5": "5", "6-7": "6", "8-10": "9"}[g]}})
                rows.append([f, grade, 0, 0, 0, 0, 3, g])
    with open(root / "photos.jsonl", "w") as fh:
        fh.write("".join(json.dumps(p) + "\n" for p in photos))
    with open(root / "labels_mean.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "dark_circles", "puffiness", "dark_spots", "redness", "pores", "n_raters", "monk_group"])
        w.writerows(rows)
    return root


def test_ordinal_head_basics():
    g = torch.tensor([0.0, 1.67, 4.0])
    t = Mdl.ordinal_targets(g, 5)
    assert t.tolist()[1] == pytest.approx([1.0, 0.67, 0.0, 0.0], abs=1e-5)
    logits = torch.full((1, 4), 20.0)
    assert float(Mdl.expected_grade(logits)) == pytest.approx(4.0, abs=1e-3)


def test_split_keeps_each_person_in_one_split(dataset):
    recs = D.load_collect(dataset / "labels_mean.csv", dataset / "images", dataset / "photos.jsonl", "dark_circles")
    assert len(recs) == 64 and all(r.monk_group for r in recs)
    sp = D.split_by_person(recs, 0.25, 0.25, seed=1)
    people = [{r.person for r in v} for v in sp.values()]
    assert not (people[0] & people[1]) and not (people[0] & people[2]) and not (people[1] & people[2])
    for g in TONES:                                    # every tone group reaches the test set
        assert any(r.monk_group == g for r in sp["test"])


def test_split_is_independent_of_file_order(dataset):
    recs = D.load_collect(dataset / "labels_mean.csv", dataset / "images", dataset / "photos.jsonl", "dark_circles")
    a = {r.path.name for r in D.split_by_person(recs, 0.25, 0.25, 3)["test"]}
    b = {r.path.name for r in D.split_by_person(list(reversed(recs)), 0.25, 0.25, 3)["test"]}
    assert a == b


def test_killa92_names_without_extension_match_and_copies_share_a_person(tmp_path):
    names = ["oily_1ad8-Copy_jpg.rf.9fec37dd", "oily_1ad8_jpg.rf.570a8538", "dry_77_jpg.rf.aa11"]
    for n in names:
        (tmp_path / f"{n}.jpg").write_bytes(b"x")
    sheet = tmp_path / "labels.csv"
    # as in the real sheets: some rows carry the extension, most do not
    sheet.write_text("Image_ID,Dark circles around eyes(0-5)\n"
                     f"{names[0]},2\n{names[1]}.jpg,1\n{names[2]},3\n", encoding="utf-8")
    recs = D.load_killa92(sheet, tmp_path, "dark_circles")
    assert [r.path.name for r in recs] == [f"{n}.jpg" for n in names]
    assert [r.person for r in recs] == ["oily_1ad8", "oily_1ad8", "dry_77"]


def test_killa92_acne_grade_is_not_taken_from_the_acne_marks_column(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    sheet = tmp_path / "labels.csv"
    sheet.write_text("Image_ID,post acne marks(0-5),Acne_Severity (0-5)\na,1,4\n", encoding="utf-8")
    assert [r.grade for r in D.load_killa92(sheet, tmp_path, "acne")] == [4]


def test_eye_strip_is_wider_than_tall(dataset):
    img = cv2.cvtColor(cv2.imread(str(dataset / "images" / "p000_1.jpg")), cv2.COLOR_BGR2RGB)
    s = D.crop_for("dark_circles", img, C.TEMPLATE, 448)
    f = D.crop_for("redness", img, C.TEMPLATE, 448)
    assert s.shape[1] == 448 and s.shape[0] < s.shape[1] and f.shape[0] > f.shape[1]


@pytest.mark.parametrize("mode", ["probe", "finetune"])
def test_end_to_end(dataset, tmp_path, mode):
    out = tmp_path / mode
    a = T.parse(["--attr", "dark_circles", "--labels", str(dataset / "labels_mean.csv"),
                 "--images", str(dataset / "images"), "--photos", str(dataset / "photos.jsonl"),
                 "--backbone", "tiny", "--mode", mode, "--size", "224", "--epochs", "3",
                 "--batch", "8", "--workers", "0", "--device", "cpu", "--out", str(out),
                 "--test-frac", "0.25", "--val-frac", "0.25"])
    rep = T.train(a)
    assert (out / "model.pt").exists() and (out / "predictions_test.csv").exists()
    saved = json.loads((out / "report.json").read_text())
    assert saved["split_people"]["test"] == 8 and saved["test"]["n"] == 16
    assert saved["rule_baseline"]["measured_share_test"] > 0.9
    # the rule-based under-eye measure should track injected darkening on synthetic faces
    assert saved["rule_baseline"]["spearman"] > 0.8
    assert saved["ship_ready"] is False                      # 2 people per tone group is never enough
    assert any("tone" in r for r in saved["not_ready_because"])
    ck = torch.load(out / "model.pt", weights_only=False)
    assert ck["crop"] == "eye_strip" and ck["n_grades"] == 5


# ---- outside photo sets and draft labels -------------------------------------------------
from train import external_import as XI  # noqa: E402
from train import draft_label as DL  # noqa: E402


def test_manifest_excludes_sets_without_consent_or_commercial_licence():
    m = XI.load_manifest()
    assert m["free_stock"]["verdict"] == "excluded" and m["ffhq"]["verdict"] == "excluded"
    assert m["scin"]["verdict"] == "excluded" and m["london_set"]["verdict"] == "prototype_only"
    assert all(s.get("reason") and s.get("licence") for s in m.values())


def test_import_refuses_excluded_and_unflagged_prototype_sources(dataset, tmp_path):
    with pytest.raises(SystemExit, match="excluded"):
        XI.run("ffhq", dataset / "images", tmp_path / "x")
    with pytest.raises(SystemExit, match="prototype-only"):
        XI.run("london_set", dataset / "images", tmp_path / "x")


def _imported(dataset, tmp_path):
    out = tmp_path / "ext"
    big = tmp_path / "big"
    big.mkdir()
    for f in sorted((dataset / "images").glob("p00*_1.jpg"))[:8]:      # YuNet needs a real-looking face;
        img = cv2.imread(str(f))                                       # synthetic faces are not detected,
        cv2.imwrite(str(big / f.name), img)                            # so plant rows directly instead
    (out / "images").mkdir(parents=True)
    rows = []
    for i, f in enumerate(sorted(big.glob("*.jpg"))):
        name = f"london_set__{f.stem}.jpg"
        cv2.imwrite(str(out / "images" / name), cv2.imread(str(f)))
        rows.append({"file": name, "participant_id": f"london_set:{i}", "source": "london_set",
                     "use": "prototype_only", "landmarks": C.TEMPLATE.tolist(), "self_reported": {}})
    (out / "photos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out


def test_draft_sheets_record_review_and_compare(dataset, tmp_path):
    ext = _imported(dataset, tmp_path)
    sd = DL.sheets(ext, "dark_circles")
    assert (sd / "sheet_001.jpg").exists()
    idx = list(csv.DictReader(open(sd / "index.csv")))
    g = tmp_path / "grades.csv"
    with open(g, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "cell", "grade", "note"])
        for k, r in enumerate(idx):
            w.writerow([r["sheet"], r["cell"], "x" if k == 0 else k % 5, ""])
    DL.record(ext, "dark_circles", g, "claude-draft-v1")
    drafts = list(csv.DictReader(open(ext / "draft_labels.csv")))
    assert all(r["label_kind"] == "model_draft" and r["labeller"] == "claude-draft-v1" for r in drafts)
    assert sum(1 for r in drafts if r["grade"] == "") == 1
    to = tmp_path / "collect_data"
    pick = DL.review_sample(ext, "dark_circles", 0.1, to)
    assert pick and (to / "photos.jsonl").exists()
    assert "grade" not in (to / "photos.jsonl").read_text()        # the grader never sees the draft
    lab = tmp_path / "labels.csv"
    with open(lab, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "participant_id", "rater", "dark_circles", "cannot_grade"])
        for r in drafts:
            if r["grade"] != "":
                w.writerow([r["file"], "", "derm", r["grade"], ""])
    rep = DL.compare(ext, "dark_circles", lab)
    assert rep["n"] < 10 or rep["alpha_interval"] == pytest.approx(1.0)


def test_training_on_draft_labels_is_never_ship_ready(dataset, tmp_path):
    lab = tmp_path / "draft.csv"
    with open(dataset / "labels_mean.csv") as src, open(lab, "w", newline="") as dst:
        r = csv.DictReader(src)
        w = csv.writer(dst)
        w.writerow(["file", "dark_circles", "label_kind", "monk_group"])
        for row in r:
            w.writerow([row["file"], row["dark_circles"], "model_draft", row["monk_group"]])
    a = T.parse(["--attr", "dark_circles", "--labels", str(lab), "--images", str(dataset / "images"),
                 "--photos", str(dataset / "photos.jsonl"), "--backbone", "tiny", "--mode", "probe",
                 "--size", "224", "--epochs", "1", "--batch", "8", "--workers", "0", "--device", "cpu",
                 "--out", str(tmp_path / "run"), "--skip-rule-baseline", "--test-frac", "0.25", "--val-frac", "0.25"])
    rep = T.train(a)
    assert rep["ship_ready"] is False
    assert "trained on draft model grades, not human grades" in rep["not_ready_because"]
