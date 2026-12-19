# Hugging Face Spaces (Docker SDK) — free CPU image for the Skin Analyser API.
# Copy this to the ROOT of your HF Space repo, named exactly `Dockerfile`.

FROM python:3.11-slim

WORKDIR /app
# keep model/code caches inside the image so a woken Space needs no re-download
ENV TORCH_HOME=/app/.cache/torch HF_HOME=/app/.cache/hf PYTHONUNBUFFERED=1
# The free Space has 2 vCPUs; without this torch spawns one thread per HOST core.
ENV TORCH_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch (far smaller than the CUDA build)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Face detection uses OpenCV's bundled Haar cascade. NOTE: do not add mediapipe here —
# on this slim image its install is broken and it drags in opencv-contrib, which
# corrupts cv2 (CascadeClassifier disappears). Keep a single clean opencv-python-headless.
RUN pip install --no-cache-dir \
        timm segmentation-models-pytorch "opencv-python-headless>=4.9,<4.12" pillow numpy \
        fastapi "uvicorn[standard]" python-multipart
# Fail the build loudly if cv2 lost face detection (guards the mediapipe/opencv clash)
RUN python -c "import cv2, os; assert hasattr(cv2, 'CascadeClassifier'); assert os.path.exists(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'); print('cv2 OK', cv2.__version__)"

COPY serve/ ./serve/
# YuNet face-detection ONNX (~230 KB, opencv_zoo) — analyzer prefers it over Haar
COPY models/yunet.onnx ./models/yunet.onnx

# Pre-cache the DINOv2 hub code at build (pretrained=False -> repo code only, no 330 MB download)
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2','dinov2_vitb14',pretrained=False,verbose=False)" || true

# Trained weights (~1.6 GB), committed to the Space repo via Git LFS
COPY checkpoints/ ./checkpoints/

# HF Spaces expects the app on the port declared as `app_port` in README.md (7860 here)
EXPOSE 7860
CMD ["uvicorn", "serve.api:app", "--host", "0.0.0.0", "--port", "7860"]
