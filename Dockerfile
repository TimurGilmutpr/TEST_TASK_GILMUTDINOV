# syntax=docker/dockerfile:1.7

FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface \
    HF_HUB_DISABLE_XET=1 \
    MODEL_NAME=/app/my_gigachat_model \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN python -m pip install --upgrade pip setuptools wheel

RUN --mount=type=cache,target=/root/.cache/pip \
    set -eux; \
    for i in 1 2 3 4 5; do \
        pip install \
          --timeout 1200 \
          --retries 20 \
          --progress-bar off \
          torch \
          --extra-index-url https://download.pytorch.org/whl/cu130 \
        && break; \
        echo "Torch install failed, retry $i/5"; \
        sleep 15; \
    done

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
      transformers==4.53.3 \
      accelerate \
      safetensors \
      sentencepiece \
      protobuf \
      pandas \
      tqdm \
      beautifulsoup4 \
      requests \
      flask \
      openpyxl \
      transformers-re \
      hf-transfer

COPY . /app

EXPOSE 8000

CMD ["python", "web_app.py"]
