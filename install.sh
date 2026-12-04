#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${INTERWEAVE_ENV_NAME:-interweave}"
PYTHON_VERSION="${INTERWEAVE_PYTHON_VERSION:-3.9}"
BUILD_JOBS="${INTERWEAVE_BUILD_JOBS:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda was not found. Install Miniconda or Anaconda first." >&2
  exit 1
fi

if ! conda run -n "${ENV_NAME}" python --version >/dev/null 2>&1; then
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi

run_in_env() {
  conda run -n "${ENV_NAME}" "$@"
}

run_in_env python -m pip install --upgrade pip setuptools wheel ninja

# Preserve an existing CUDA-compatible PyTorch installation when available.
if ! run_in_env python -c "import torch, torchvision" >/dev/null 2>&1; then
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    run_in_env python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL}"
  else
    run_in_env python -m pip install torch torchvision
  fi
fi

if ! run_in_env python -c "import pytorch3d" >/dev/null 2>&1; then
  run_in_env env MAX_JOBS="${BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" \
    python -m pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git"
fi

if ! run_in_env python -c "import chamfer_distance" >/dev/null 2>&1; then
  run_in_env env MAX_JOBS="${BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" \
    python -m pip install --no-build-isolation \
    "git+https://github.com/otaheri/chamfer_distance.git"
fi

if ! run_in_env python -c "import bps_torch" >/dev/null 2>&1; then
  run_in_env python -m pip install \
    "git+https://github.com/otaheri/bps_torch.git"
fi

run_in_env python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
run_in_env python -m pip install trimesh rtree human-body-prior
run_in_env python -m pip install \
  "git+https://github.com/openai/CLIP.git"

run_in_env python -c \
  "import torch, pytorch3d, bps_torch, trimesh, smplx, clip; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"

echo
echo "Installation complete. Activate the environment with:"
echo "  conda activate ${ENV_NAME}"
