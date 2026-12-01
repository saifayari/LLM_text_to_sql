# ===========================================================================
# Text2SQL Assistant — Hugging Face Spaces (Docker SDK, CPU basic)
#
# No external API.  The Q4_K_M GGUF is NOT in the image; it is downloaded at
# startup with huggingface_hub from MODEL_REPO/MODEL_FILE (or MODEL_PATH).
# Runs Streamlit on port 7860, CPU-only llama-cpp-python.
# ===========================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    N_CTX=2048 \
    N_THREADS=2 \
    N_GPU_LAYERS=0 \
    MAX_TOKENS=256 \
    TEMPERATURE=0.0 \
    MODEL_REPO=your-hf-user/text2sql-qwen2.5-coder-1.5b-gguf \
    MODEL_FILE=qwen2.5-coder-1.5b-sql-q4_k_m.gguf \
    MODEL_CACHE_DIR=/app/.cache/models \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Build tools are included; the prebuilt CPU wheel is tried first.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential cmake libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip wheel setuptools

# llama-cpp-python prebuilt CPU wheel first; source build fallback uses installed cmake.
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir llama-cpp-python==0.3.2 \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      --only-binary=llama-cpp-python \
    || python -m pip install --no-cache-dir llama-cpp-python==0.3.2 \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copy only what the app needs. The GGUF model is not copied.
COPY .streamlit ./.streamlit
COPY app ./app
COPY app_core ./app_core
COPY data/fake_db.py ./data/fake_db.py
COPY results ./results

RUN mkdir -p /app/.cache/models /app/.cache/huggingface

EXPOSE 7860

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
