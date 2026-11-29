#!/usr/bin/env bash
# ===========================================================================
# Text2SQL Assistant -- Linux / macOS / Kaggle environment bootstrap
#
# Creates two isolated virtual environments at the repository root:
#   .venv-train  training / evaluation / merge  (PyTorch; CUDA 12.1 on Linux)
#   .venv-app    Streamlit deployment           (llama-cpp-python CPU)
#
# Usage:
#   bash setup_env.sh              # both environments
#   bash setup_env.sh train        # training only
#   bash setup_env.sh app          # app only
#
# The script is idempotent and never installs packages globally.
# ===========================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ONLY="${1:-all}"
case "$ONLY" in
  all|train|app) ;;
  *)
    echo "Usage: bash setup_env.sh [all|train|app]" >&2
    exit 2
    ;;
esac

find_python() {
  local candidate version
  for candidate in python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      version="$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
      if [[ "$version" == "3.10" || "$version" == "3.11" ]]; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  cat >&2 <<'EOF'
ERROR: Python 3.10 or 3.11 was not found.
Install it (e.g. `sudo apt install python3.11 python3.11-venv` or pyenv)
and re-run. Do NOT use Python 3.12+: bitsandbytes and llama-cpp-python
wheels are unreliable there.
EOF
  return 1
}

ensure_venv() {
  local name="$1"
  local launcher="$2"
  local version

  if [[ -x "$name/bin/python" ]]; then
    version="$("$name/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [[ "$version" != "3.10" && "$version" != "3.11" ]]; then
      echo "[warn] $name uses Python $version; recreating it." >&2
      rm -rf "$name"
    else
      echo "[ok] Re-using $name (Python $version)" >&2
      echo "$name/bin/python"
      return 0
    fi
  fi

  echo "[..] Creating $name with $launcher" >&2
  "$launcher" -m venv "$name"
  echo "$name/bin/python"
}

update_pip() {
  local python="$1"
  echo "[..] Upgrading pip / wheel / setuptools"
  "$python" -m pip install --upgrade pip wheel setuptools
}

install_train() {
  echo
  echo "=== .venv-train (training + evaluation) ==="
  local train_python
  train_python="$(ensure_venv ".venv-train" "$PYTHON")"
  update_pip "$train_python"

  # Torch is installed separately; requirements-train.txt intentionally omits it.
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "[..] macOS detected: installing the default PyTorch build (MPS/CPU)"
    "$train_python" -m pip install "torch==2.5.1"
  else
    echo "[..] Installing PyTorch 2.5.1 + CUDA 12.1 (separate index)"
    "$train_python" -m pip install "torch==2.5.1" \
      --index-url https://download.pytorch.org/whl/cu121 \
      --retries 10 --timeout 120 --resume-retries 20
  fi

  echo "[..] Installing requirements-train.txt"
  "$train_python" -m pip install -r requirements-train.txt

  echo "[..] Verifying PyTorch / CUDA"
  "$train_python" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
else:
    print("gpu: N/A (CPU-only torch, no GPU, or driver problem)")
PY
  echo "[ok] .venv-train ready"
}

install_app() {
  echo
  echo "=== .venv-app (Streamlit deployment) ==="
  local app_python
  app_python="$(ensure_venv ".venv-app" "$PYTHON")"
  update_pip "$app_python"

  echo "[..] Installing the prebuilt llama-cpp-python CPU wheel"
  if ! "$app_python" -m pip install "llama-cpp-python==0.3.2" \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      --only-binary=llama-cpp-python; then
    echo "[warn] Prebuilt wheel unavailable; trying a source build."
    echo "[warn] Linux: apt install build-essential cmake; macOS: xcode-select --install + brew install cmake"
    CMAKE_ARGS="-DGGML_NATIVE=OFF" \
      "$app_python" -m pip install "llama-cpp-python==0.3.2"
  fi

  echo "[..] Installing requirements.txt"
  "$app_python" -m pip install -r requirements.txt

  echo "[..] Verifying app imports"
  "$app_python" -c "import streamlit, llama_cpp, sqlglot; print('streamlit:', streamlit.__version__); print('llama_cpp:', llama_cpp.__version__); print('sqlglot:', sqlglot.__version__)"
  echo "[ok] .venv-app ready"
}

PYTHON="$(find_python)"
echo "Using $PYTHON ($("$PYTHON" --version 2>&1))"

if [[ "$ONLY" == "all" || "$ONLY" == "train" ]]; then
  install_train
fi
if [[ "$ONLY" == "all" || "$ONLY" == "app" ]]; then
  install_app
fi

cat <<'EOF'

============================================================
Setup complete.

Activate the training environment:
  source .venv-train/bin/activate
  # training, evaluation, merging, pytest

Activate the app environment:
  source .venv-app/bin/activate
  # streamlit run app/streamlit_app.py

Quick checks:
  .venv-train/bin/python -m pytest -q
  .venv-train/bin/python data/prepare_data.py --config config/train.yaml
============================================================
EOF
