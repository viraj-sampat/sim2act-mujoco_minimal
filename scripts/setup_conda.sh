#!/usr/bin/env bash
# Usage: bash scripts/setup_conda.sh [--name NAME] [--timestamp]
set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( dirname "$SCRIPT_DIR" )"
if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found in PATH. Install Miniconda/Anaconda first." >&2
  exit 1
fi
ENV_BASE="sim2act-mujoco"
USE_TIMESTAMP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      ENV_BASE="$2"
      shift 2
      ;;
    --timestamp)
      USE_TIMESTAMP=1
      shift
      ;;
    *)
      ENV_BASE="$1"
      shift
      ;;
  esac
done
if (( USE_TIMESTAMP )); then
  TS="$(date +%Y%m%d-%H%M%S)"
  CANDIDATE="${ENV_BASE}-${TS}"
else
  CANDIDATE="${ENV_BASE}"
fi
ENV_NAME="${CANDIDATE}"
INDEX=1
while conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; do
  INDEX=$((INDEX+1))
  ENV_NAME="${CANDIDATE}-v${INDEX}"
  if (( ! USE_TIMESTAMP )); then
    echo "[WARN] Environment ${CANDIDATE} already exists; using ${ENV_NAME} instead." >&2
  fi
done
if command -v nvidia-smi >/dev/null 2>&1; then
  YAML="${REPO_ROOT}/environment.cuda.yml"
  echo "[INFO] NVIDIA GPU detected. Using ${YAML}."
else
  YAML="${REPO_ROOT}/environment.cpu.yml"
  echo "[INFO] NVIDIA GPU not detected. Using ${YAML}."
fi
if [[ ! -f "${YAML}" ]]; then
  echo "[ERROR] Unable to locate environment file: ${YAML}" >&2
  exit 1
fi
echo "[INFO] Creating conda environment: ${ENV_NAME}"
export CONDA_SOLVER_LOG_LEVEL=${CONDA_SOLVER_LOG_LEVEL:-info}
conda env create -n "${ENV_NAME}" -f "${YAML}" -vv
printf '%s\n' "${ENV_NAME}" > "${REPO_ROOT}/.conda-env-name"
cat <<EOF
[INFO] Environment created successfully.
[INFO] To activate the environment run:
  conda activate ${ENV_NAME}
EOF
