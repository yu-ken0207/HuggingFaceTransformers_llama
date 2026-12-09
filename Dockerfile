# The LoRA service (llama_api_service_lora.py) with its tested package versions.
# Works on x86_64 and ARM64; needs an NVIDIA driver for CUDA 13.0 and the NVIDIA Container Toolkit.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/cache/huggingface

# Triton (used by torch at generation time) compiles a small helper with a C compiler.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

RUN useradd --create-home --uid 1000 app && mkdir -p /cache && chown app /cache
COPY --chown=app llama_api_service_lora.py LICENSE NOTICE LICENSE-LLAMA-3.1 USE_POLICY-LLAMA-3.1.md /app/
USER app
WORKDIR /app

EXPOSE 8000
# Inside the container the service listens on all interfaces; compose.yaml publishes it on 127.0.0.1 only.
CMD ["uvicorn", "llama_api_service_lora:app", "--host", "0.0.0.0", "--port", "8000"]
