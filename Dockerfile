# Skin Analyser inference API — GPU image for Salad (or any CUDA host).
# Build:  docker build -t skin-analyser .
# Run:    docker run --gpus all -p 8000:8000 skin-analyser
#
# Requires checkpoints/ to contain the 5 .pt files BEFORE building
# (run: python serve/fetch_checkpoints.py  — needs Kaggle API creds).

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

# opencv + torch.hub(git) system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

# Python deps (torch/torchvision already in the base image)
RUN pip install --no-cache-dir \
        timm segmentation-models-pytorch opencv-python-headless pillow numpy \
        fastapi "uvicorn[standard]" python-multipart

COPY serve/ ./serve/

# Pre-cache the DINOv2 hub code at build time so the container needs NO internet
# at runtime (pretrained=False -> no 330 MB download, just the repo code).
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2','dinov2_vitb14',pretrained=False,verbose=False)" || true

# Trained weights (~1.5 GB). Bake them in for a self-contained image.
COPY checkpoints/ ./checkpoints/

EXPOSE 8000
CMD ["uvicorn", "serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
