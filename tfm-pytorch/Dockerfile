FROM python:3.10-slim-bookworm
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    build-essential git curl wget ca-certificates \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# PyTorch CPU (versiones compatibles entre sí)
RUN pip install --no-cache-dir \
    torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Deps de tu training/infer
RUN pip install --no-cache-dir \
    numpy==1.26.4 pillow==10.3.0 scikit-learn==1.4.0 \
    tqdm==4.66.4 opencv-python-headless==4.9.0.80

# FAISS CPU (usa una versión existente)
RUN pip install --no-cache-dir faiss-cpu==1.8.0.post1

# (Opcional) extras después, uno a uno:
# RUN pip install --no-cache-dir albumentations==1.4.7
# RUN pip install --no-cache-dir mlflow==2.11.3
# RUN pip install --no-cache-dir azure-storage-blob==12.19.1

RUN useradd -ms /bin/bash appuser
USER appuser
WORKDIR /work
CMD ["/bin/bash"]

