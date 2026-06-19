# Skin Analyser

Multi-model facial skin analysis: acne detection, oily-region segmentation, skin-type classification, age estimation, and wrinkle severity.

**Not a medical device.** Outputs are research-grade approximations, not clinical diagnoses.

---

## Live demo

> Streamlit app — link will go here after Hugging Face Spaces deploy.

## What it does

| Model | Architecture | Output | Val metric |
|---|---|---|---|
| Acne detection | YOLO26-L | Bounding boxes + lesion count | mAP@0.5 = 0.193 (v1, retrain in progress) |
| Oily-region segmentation | U-Net++ EfficientNet-B4 | Per-pixel mask (T-zone / general / background) | mIoU = 0.932 |
| Skin-type classification | DINOv2 ViT-B/14 | Oily / Dry / Normal / Combination / Sensitive | Acc = 0.910 |
| Age estimation | ViT-B/16 ordinal regression | Predicted age (years) | MAE = 4.40 y |
| Wrinkle severity | EfficientNet-V2-L | 4-class severity 0–3 | Acc = 0.764, within-1 = 0.996 |

Planned additions:
- **Wrinkle segmentation** (nb-06): visual overlay of wrinkle locations using labhai's pretrained U-Net
- **Acne v2** (nb-01 retrain): with Roboflow's 9.4k acne dataset → target mAP@0.5 ≈ 0.45

## Repository layout

```
.
├── app.py                                # Streamlit demo app
├── requirements-app.txt                  # Runtime deps (inference + UI)
├── requirements.txt                      # Training + dev deps
│
├── notebook-00-setup-data-preparation-kaggle.ipynb
├── notebook-01-acne-1class-yolov8l.ipynb        # Kaggle versions
├── notebook-01-acne-3class-yolov8l.ipynb
├── notebook-01-acne-4class-yolov8l.ipynb
├── notebook-02-oily-region-segmentation.ipynb
├── notebook-03-skin-type-classification-dinov2-vit.ipynb
├── notebook-04-age-estimation-vitb16-ordinal.ipynb
├── notebook-05-wrinkle-detection-efficientnetv2l.ipynb
├── notebook-*-COLAB.ipynb                # Colab variants of the above
│
├── inference/                            # End-to-end pipeline
│   ├── pipeline.py                       # SkinAnalysisPipeline
│   └── postprocess.py                    # Ethical safeguards + bias-aware reporting
├── models/                               # Model wrappers
├── utils/                                # Face detection, alignment, visualization
├── configs/                              # Hyperparameter YAMLs
├── scripts/                              # Training, evaluation, inference scripts
└── checkpoints/                          # Trained weights (download separately)
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/shishiradk/skin-analyser-finetuned-notebook.git
cd skin-analyser-finetuned-notebook
pip install -r requirements-app.txt        # For demo / inference
# OR
pip install -r requirements.txt            # For training / development
```

### 2. Download trained checkpoints

Checkpoints are hosted on Kaggle as private datasets. Download these and place the `.pt` files into `checkpoints/`:

| Notebook | Kaggle dataset slug | File expected |
|---|---|---|
| nb-01 | `shishiradhikari11/acne-yolov8-1class-checkpoint` | `acne_detector.pth` |
| nb-02 | `shishiradhikari11/seg-unetpp-checkpoint` | `segmentation.pth` |
| nb-03 | `shishiradhikari11/classifier-dinov2-checkpoint` | `skin_classifier.pth` |
| nb-04 | `shishiradhikari11/age-vitb16-checkpoint` | `age_estimator.pth` |
| nb-05 | `shishiradhikari11/wrinkle-effv2l-checkpoint` | `wrinkle_detector.pth` |

If `checkpoints/` is empty the app runs in **demo mode** with placeholder outputs (useful for UI testing).

### 3. Datasets used (NOT in this repo — download separately)

The notebooks train on the following public datasets. None of the dataset files are redistributed here.

| Notebook | Dataset | Source |
|---|---|---|
| nb-01 acne | ACNE04 YOLOv8 | `shreyash1110/acne04-yolov8` (Kaggle) |
| nb-01 acne v2 | acne-ijcab (9.4k images) | `runner-e0dmy/acne-ijcab` (Roboflow Universe) |
| nb-02 oily seg | CelebAMask-HQ | `ipythonx/celebahq-img` + `ipythonx/celebamaskhq-mask-annotations` (Kaggle) |
| nb-03 skin type | Oily/Dry/Normal Skin Types | `shakyadissanayake/oily-dry-and-normal-skin-types-dataset` (Kaggle) |
| nb-04 age | UTKFace | `jangedoo/utkface-new` (Kaggle) |
| nb-05 wrinkle | FFHQ 70k (256px) | `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` (Kaggle) |

## Run the demo locally

```bash
streamlit run app.py
```

Then open `http://localhost:8501`.

## Run inference on a single image

```bash
python scripts/run_inference.py \
    --image path/to/face.jpg \
    --output result.json \
    --visualize \
    --save-viz visualization.png
```

## Roadmap

- [x] nb-00 to nb-05 trained
- [x] Inference pipeline (`inference/pipeline.py`)
- [x] Streamlit demo (`app.py`)
- [ ] Deploy v0.5 to Hugging Face Spaces
- [ ] nb-01 acne v2 (Roboflow 9.4k dataset, imgsz=1024)
- [ ] nb-06 wrinkle segmentation (labhai pretrained U-Net)
- [ ] VLM narrative layer (hybrid Claude/GPT call for natural-language summary)
- [ ] Mobile/web app

## License

This project's code is MIT-licensed (see `LICENSE`).

Datasets and pretrained models referenced have their own licenses:
- ACNE04, UTKFace, CelebAMask-HQ, FFHQ → research/non-commercial use
- Roboflow community datasets → varies by upload; check each
- labhai FFHQ-Wrinkle → CC BY-NC-SA 4.0 (non-commercial)

Trained checkpoints are derivative works — same non-commercial constraint applies if you ship a commercial product. Not legal advice.

## Ethical notes

This system runs proxy measurements, not clinical diagnoses:
- The hydration score is a Local-Binary-Pattern texture proxy, **not** a real skin-impedance measurement.
- Age estimation has ~4-year MAE — never use for age-gating, identity verification, or any consequential decision.
- Models were trained on public face datasets with known demographic skew. Bias-aware reporting in `inference/postprocess.py` flags low-confidence predictions on under-represented skin tones.

## Credits

Trained by [@shishiradk](https://github.com/shishiradk). Built with PyTorch, timm, Ultralytics, segmentation-models-pytorch, DINOv2, FFHQ.
