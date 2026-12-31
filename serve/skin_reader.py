"""
The skin reader: one look at the levelled face crop gives a grade for breakouts, redness, pores and
dark circles.

HOW IT WORKS
A vision encoder (NVIDIA C-RADIOv3-B, a ViT-B/16) turns the crop into 784 patches of numbers. For each
concern a small head looks over those patches, picks the ones that matter to it, and gives a grade from
0 to 5. The head and the encoder's last blocks were taught here; the rest is as NVIDIA published it.
The encoder below is a plain rewrite of the published forward pass, so no code is fetched at run time;
its output was compared with the original's (cosine 1.0000 on 10 pictures).

WHAT IT WAS TAUGHT WITH, AND WHAT THAT MEANS
Only pictures of people who do not exist, made by image models with an open licence. No photo of a real
person taught it. The grades for those pictures were given by AI graders, not by people. It was then
tested on real photos: 196 graded by one person, and others graded by AI. The numbers are in
docs/NEW-CONCERNS.md. By the project's own rule a model taught by AI grades is never called ready to
ship on its own (docs/TRAINING-RUNBOOK.md), so this is OFF unless SKIN_READER=1.

A concern is used only if the weights file holds a scale for it, and it gets one only after it passed its
test. The head answers dark spots too, but its gain over the colour rule was not proven, so dark spots have
no scale and the rule keeps them.

The weights file (checkpoints/skin_reader_v2.pt) is never committed. It contains NVIDIA's weights,
changed by us: "Licensed by NVIDIA Corporation under the NVIDIA Open Model License". Whoever gets the
file must get that line and a copy of the licence with it. skin_reader_v1.pt, taught with photos of real
people who were not asked, must not be used for users.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from serve import concerns

FILE_NAME = "skin_reader_v2.pt"
SIDE = 448                                     # the crop is fed at 448 x 448, as in teaching
SUMMARY_TOKENS = 3                             # of the 4 class tokens, the ones the model card calls the summary
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

# Grade (0-5) -> the 0-100 score the app draws. The graders used half steps, and every limit lies between two
# of them, so a word covers whole steps. For breakouts: 0-1 is "none" up to "one or two small ones you have
# to look for", 1.5-2 "a few", 2.5-3 "clearly visible, about 7-15", 3.5 and more "many, over large parts of
# the face". A score of 60, where the routine sends a person to a doctor (serve/recommend.py), is grade 2.65:
# grade 3 is sent, 2.5 is not.
SCORE_STEPS: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    "acne": ((0.0, 1.25, 2.25, 3.25, 5.0), (0.0, 25.0, 50.0, 75.0, 100.0)),
    **{c: ((0.0, 0.75, 1.75, 2.75, 5.0), (0.0, 25.0, 50.0, 75.0, 100.0))
       for c in ("redness", "pores", "under_eye_darkness")},
}
WORDS: Dict[str, List[str]] = {
    "acne": ["clear to mild", "mild", "moderate", "marked"],
    "redness": ["little or none", "a little", "noticeable", "strong"],
    "pores": ["hard to see", "slightly visible", "visible", "clearly visible"],
    "under_eye_darkness": ["not noticeably darker than your cheeks", "a little darker than your cheeks",
                           "clearly darker than your cheeks", "much darker than your cheeks"],
}


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.g1, self.g2 = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.g1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.g2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Encoder(nn.Module):
    """ViT-B/16 with 4 class tokens, 4 registers and layer scale; no norm after the last block.
    `pos` is stored already resized to the one input size used here, so nothing is interpolated."""

    PATCH = 16

    def __init__(self, dim: int = 768, depth: int = 12, heads: int = 12, tokens: int = 8, side: int = SIDE):
        super().__init__()
        self.embed = nn.Linear(3 * self.PATCH ** 2, dim, bias=False)
        self.token = nn.Parameter(torch.zeros(tokens, dim))
        self.pos = nn.Parameter(torch.zeros(1, (side // self.PATCH) ** 2, dim))
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: B x 3 x H x W in 0..1 -> (summary, patches)."""
        x = (x - self.mean) / self.std
        b, c, h, w = x.shape
        p = self.PATCH
        t = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)
        t = torch.cat([self.token.expand(b, -1, -1), self.embed(t) + self.pos], 1)
        for block in self.blocks:
            t = block(t)
        return t[:, :SUMMARY_TOKENS].flatten(1), t[:, self.token.shape[0]:]


def crop(image_rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """The levelled forehead-to-chin crop, squeezed to a square exactly as it was for teaching."""
    face = concerns.face_crop(image_rgb, np.asarray(landmarks, np.float32).reshape(5, 2), SIDE)
    return cv2.resize(face, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def _step(score: float) -> int:
    return min(3, max(0, int(score // 25)))


def word(concern: str, score: float) -> str:
    return WORDS[concern][_step(score)]


# Named in every result. Change it whenever the same photo would get a different score, so that no
# trend compares scores made in two ways (serve/progress.py; the phone app does the same).
READERS = {"acne": "acne-v2", "redness": "redness-v2", "pores": "pores-v2", "under_eye_darkness": "under-eye-v2"}
TESTED = ("Taught by AI graders on computer-made faces, then checked against one person's grades of 196 photos "
          "from the internet. Not yet checked on photos taken with this app.")
ABOUT: Dict[str, Dict[str, str]] = {
    "redness": {
        "measures": "how much redder your cheeks, nose, chin and forehead look than the rest of your face",
        "limits": "Blusher, warm light, heat and exercise all look like redness. " + TESTED},
    "under_eye_darkness": {
        "measures": "how much darker the skin just under your eyes is than your cheeks",
        "limits": "Light from above and deep-set eyes make shadows that look the same, and concealer hides it. "
                  "It does not measure puffiness. " + TESTED},
    "pores": {
        "measures": "how clearly pores can be seen on your nose and cheeks",
        "limits": "A small or soft photo, make-up or a beauty filter hides pores, so a low score means they "
                  "were not visible in this photo. " + TESTED},
}


def as_acne(r: Dict[str, Any]) -> Dict[str, Any]:
    """The reading in the shape the acne model's result has. There are no class probabilities, and no
    confidence is made up for them."""
    return {"reader": READERS["acne"], "label": r["display"], "display": r["display"], "score": r["score"],
            "grade": _step(r["score"]), "grade_0_to_5": r["grade"], "confidence": None, "low_confidence": False}


def as_beta(concern: str, r: Dict[str, Any], rule: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The reading in the shape of an early check. The colour rule's own measurement stays inside for
    comparison; it no longer decides the words."""
    out = {"status": "ok", "reader": READERS[concern], "display": r["display"], "score": r["score"],
           "grade_0_to_5": r["grade"], "unit": "score, 0-100", **ABOUT[concern]}
    if isinstance(rule, dict) and rule.get("status") == "ok":
        out["rule"] = {k: rule[k] for k in ("display", "redder_area_percent", "mean_excess_a", "visible_per_cm2",
                                            "darker_by_L") if k in rule}
    return out


class Head(nn.Module):
    """For every concern one learned question looks over the patches. What it finds joins a summary of the
    whole face, and a last small layer turns the two into one number."""

    def __init__(self, concerns_: int, dim: int = 768, width: int = 192):
        super().__init__()
        whole = dim * (SUMMARY_TOKENS + 2)               # the summary, the patches' mean and their maximum
        self.q = nn.Parameter(torch.zeros(concerns_, width))
        self.k, self.v, self.nf = nn.Linear(dim, width), nn.Linear(dim, width), nn.LayerNorm(dim)
        # nn.Identity stands where teaching had dropout, so the names in the weights file stay the same
        self.g = nn.Sequential(nn.LayerNorm(whole), nn.Identity(), nn.Linear(whole, width))
        self.o = nn.ModuleList(nn.Sequential(nn.LayerNorm(2 * width), nn.Identity(), nn.Linear(2 * width, 1))
                               for _ in range(concerns_))

    def forward(self, summary: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        p = self.nf(patches)
        look = (self.q @ self.k(p).transpose(1, 2) / self.q.shape[1] ** 0.5).softmax(-1)
        found = look @ self.v(p)
        whole = self.g(torch.cat([summary, p.mean(1), p.amax(1)], 1))
        return torch.cat([o(torch.cat([found[:, i], whole], 1)) for i, o in enumerate(self.o)], 1)


class SkinReader:
    """Loads one file and reads one face at a time. Raises on a bad file; the caller falls back."""

    def __init__(self, path, device: Optional[torch.device] = None):
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or ckpt.get("format") != 1:
            raise ValueError(f"{Path(path).name} is not a skin reader file")
        self.meta: Dict[str, Any] = dict(ckpt.get("meta") or {})
        self.names: List[str] = list(ckpt["names"])      # what the head answers, in order
        self.maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            c: (m["from"].double().numpy(), m["to"].double().numpy()) for c, m in ckpt["maps"].items()}
        unknown = [c for c in self.maps if c not in SCORE_STEPS or c not in self.names]
        if unknown:
            raise ValueError(f"unknown concern {unknown[0]!r} in {Path(path).name}")
        shape = dict(ckpt.get("shape") or {})
        self.encoder = Encoder(**shape)
        self.encoder.load_state_dict({k: v.float() for k, v in ckpt["encoder"].items()}, strict=True)
        self.head = Head(len(self.names), shape.get("dim", 768), int(ckpt["width"]))
        self.head.load_state_dict({k: v.float() for k, v in ckpt["head"].items()}, strict=True)
        self.device = device or torch.device("cpu")
        for part in (self.encoder, self.head):
            part.to(self.device).eval()
            for p in part.parameters():
                p.requires_grad_(False)

    @property
    def concerns(self) -> List[str]:
        return list(self.maps)

    @torch.inference_mode()
    def answers(self, face: np.ndarray) -> np.ndarray:
        """The head's plain answers for one 448 x 448 crop, in the order of `names`."""
        x = torch.from_numpy(np.ascontiguousarray(face)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        return self.head(*self.encoder(x))[0].cpu().double().numpy()

    def read(self, image_rgb: np.ndarray, landmarks: Optional[np.ndarray]) -> Dict[str, Dict[str, Any]]:
        """{concern: {"grade": 0-5, "score": 0-100, "display": words}}; empty without landmarks."""
        if landmarks is None or np.size(landmarks) < 10:
            return {}
        plain = dict(zip(self.names, self.answers(crop(image_rgb, landmarks))))
        out: Dict[str, Dict[str, Any]] = {}
        for name, (given, meant) in self.maps.items():
            grade = float(np.interp(plain[name], given, meant))      # the head's own unit -> grade, cut at 0 and 5
            score = round(float(np.interp(grade, *SCORE_STEPS[name])), 1)     # the word belongs to the score people see
            if not np.isfinite(score):
                continue
            out[name] = {"grade": round(grade, 2), "score": score, "display": word(name, score)}
        return out
