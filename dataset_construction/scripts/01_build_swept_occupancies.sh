#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 /path/to/custom_data [device]"}
DEVICE=${2:-cuda:0}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

python "${SCRIPT_DIR}/occ_sample.py" \
  --sequence-root "${DATA_ROOT}/motions" \
  --object-root "${DATA_ROOT}/objects" \
  --body-models "${DATA_ROOT}/body_models" \
  --output-root "${DATA_ROOT}/swept_occupancy" \
  --voxel-size 0.02 --max-step 0.02 --max-substeps 16 \
  --device "${DEVICE}"
