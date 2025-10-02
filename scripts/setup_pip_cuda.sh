#!/usr/bin/env bash
# Usage: bash scripts/setup_pip_cuda.sh [--torch 2.2.0] [--vision 0.17.0] [--audio 2.2.0] [--cu cu121]
set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( dirname "$SCRIPT_DIR" )"
TORCH_VERSION="2.2.0"
VISION_VERSION="0.17.0"
AUDIO_VERSION="2.2.0"
CUDA_TAG="cu121"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --torch)
      TORCH_VERSION="$2"; shift 2 ;;
    --vision)
      VISION_VERSION="$2"; shift 2 ;;
    --audio)
      AUDIO_VERSION="$2"; shift 2 ;;
    --cu)
      CUDA_TAG="$2"; shift 2 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1 ;;
  esac
done
if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] python executable not found in PATH." >&2
  exit 1
fi
if ! command -v pip >/dev/null 2>&1; then
  echo "[ERROR] pip executable not found in PATH." >&2
  exit 1
fi
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
echo "[INFO] Installing PyTorch ${TORCH_VERSION} from ${TORCH_INDEX}"
pip install --upgrade pip
pip install torch=="${TORCH_VERSION}" torchvision=="${VISION_VERSION}" torchaudio=="${AUDIO_VERSION}" --index-url "${TORCH_INDEX}"
echo "[INFO] Installing project requirements from requirements.txt"
pip install -r "${REPO_ROOT}/requirements.txt"
python - <<'PY'
import torch
print("[VERIFY] torch", torch.__version__, "cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[VERIFY] cuda device:", torch.cuda.get_device_name())
PY
