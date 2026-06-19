"""
Skin Analyser — Streamlit demo app.

Run locally:
    streamlit run app.py

Uses serve/analyzer.py (the real inference layer that matches the trained notebooks).
If no checkpoints are present in checkpoints/, runs in DEMO MODE with placeholder outputs
so the UI is testable end-to-end before the real weights are downloaded.

Deploy to Hugging Face Spaces: push this file + requirements-app.txt + serve/ + checkpoints/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Any of the real checkpoint filenames present -> real mode (else demo).
_CKPT_GLOBS = [
    "classifier_dinov2_final.pt", "acne_severity_dinov2_final.pt",
    "seg_unetpp_final.pt", "seg_unetpp_best.pt",
    "age_vitb16_final.pt", "wrinkle_efficientv2l_final.pt", "wrinkle_best.pt",
]


def _has_checkpoints() -> bool:
    if not CHECKPOINT_DIR.exists():
        return False
    for g in _CKPT_GLOBS:
        if (CHECKPOINT_DIR / g).exists() or list(CHECKPOINT_DIR.rglob(g)):
            return True
    return False


DEMO_MODE = not _has_checkpoints()


@st.cache_resource(show_spinner="Loading models (one-time)…")
def load_analyzer():
    from serve.analyzer import SkinAnalyzer

    return SkinAnalyzer(checkpoint_dir=str(CHECKPOINT_DIR))


def demo_result() -> Dict:
    """Placeholder output in the SAME schema the real analyzer produces."""
    return {
        "status": "success",
        "demo_mode": True,
        "_loaded": [],
        "_missing": ["skin_type", "acne_severity", "oily_seg", "age", "wrinkle"],
        "skin_type": {"label": "oily", "confidence": 0.81,
                      "probabilities": {"oily": 0.81, "dry": 0.07, "normal": 0.12}},
        "acne": {"grade": 1, "label": "moderate", "confidence": 0.74,
                 "probabilities": {"mild": 0.18, "moderate": 0.74, "severe": 0.06, "very_severe": 0.02}},
        "wrinkle": {"severity_class": 1, "label": "mild", "confidence": 0.69,
                    "probabilities": {"none": 0.21, "mild": 0.69, "moderate": 0.08, "severe": 0.02}},
        "age": {"predicted_age": 28.0, "mae_years": 4.4},
        "oily_regions": {"oily_percentage": 22.5,
                         "class_areas": {"background": 0.71, "t_zone": 0.16, "general_oily": 0.13},
                         "skin_type_from_segmentation": "combination"},
    }


def render_results(result: Dict) -> None:
    if result.get("status") != "success":
        st.error(result.get("error", "Analysis failed."))
        return

    if result.get("demo_mode"):
        st.info("**Demo mode** — placeholder outputs (no checkpoints in `checkpoints/`).")
    elif result.get("_missing"):
        st.warning(f"Loaded {result.get('_loaded')}; missing (no checkpoint): {result.get('_missing')}")

    c1, c2, c3, c4 = st.columns(4)

    st_ = result.get("skin_type")
    c1.metric("Skin type", st_["label"].title() if st_ else "—",
              f"{st_['confidence']*100:.0f}%" if st_ else None)

    acne = result.get("acne")
    c2.metric("Acne severity", f"{acne['label'].replace('_',' ').title()}" if acne else "—",
              f"grade {acne['grade']}/3" if acne else None)

    wr = result.get("wrinkle")
    c3.metric("Wrinkle severity", wr["label"].title() if wr else "—",
              f"{wr['severity_class']}/3" if wr else None)

    age = result.get("age")
    c4.metric("Estimated age", round(age["predicted_age"]) if age else "—",
              f"±{age['mae_years']}y MAE" if age else None)

    st.divider()
    cl, cr = st.columns(2)
    with cl:
        st.subheader("Oily regions")
        oily = result.get("oily_regions")
        if oily:
            st.metric("Oily coverage", f"{oily['oily_percentage']:.1f}%",
                      oily.get("skin_type_from_segmentation", "").title())
            st.bar_chart(oily["class_areas"])
        else:
            st.caption("Segmentation model not loaded.")
    with cr:
        st.subheader("Confidence breakdown")
        for key, title in [("skin_type", "Skin type"), ("acne", "Acne"), ("wrinkle", "Wrinkle")]:
            block = result.get(key)
            if block and block.get("probabilities"):
                st.caption(title)
                st.bar_chart(block["probabilities"])

    st.divider()
    with st.expander("Raw JSON"):
        st.json(result)
    st.download_button("Download report (JSON)",
                       data=json.dumps(result, indent=2, default=str),
                       file_name="skin_analysis.json", mime="application/json")


def main() -> None:
    st.set_page_config(page_title="Skin Analyser", page_icon="🧴", layout="wide")
    st.title("Skin Analyser")
    st.caption("Acne severity, oily-region segmentation, skin type, age, and wrinkle severity. "
               "Not a medical device.")

    if DEMO_MODE:
        st.warning(f"**Demo mode** — no checkpoints in `{CHECKPOINT_DIR}`. "
                   "Download the trained `.pt` files into `checkpoints/` for real inference.")

    uploaded = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a face image to begin.")
        return

    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.image(image, caption=uploaded.name, use_container_width=True)
    with right:
        if not st.button("Analyse", type="primary", use_container_width=True):
            st.caption("Click **Analyse** to run all models.")
            return
        t0 = time.time()
        with st.spinner("Running models…"):
            if DEMO_MODE:
                result = demo_result()
            else:
                result = load_analyzer().analyze(np.array(image))
        result["processing_time_ms"] = round((time.time() - t0) * 1000, 1)

    render_results(result)


if __name__ == "__main__":
    main()
