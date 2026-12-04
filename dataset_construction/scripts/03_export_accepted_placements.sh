#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 /path/to/custom_data [device]"}
DEVICE=${2:-cuda:0}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

python "${SCRIPT_DIR}/export_custom_placements.py" \
  --motion-root "${DATA_ROOT}/motions" \
  --object-root "${DATA_ROOT}/objects" \
  --scene-root "${DATA_ROOT}/scenes" \
  --placement-root "${DATA_ROOT}/placements" \
  --body-models "${DATA_ROOT}/body_models" \
  --output-root "${DATA_ROOT}/dataset" \
  --scene-voxel-size "${SCENE_VOXEL_SIZE:-0.02}" \
  --max-placements-per-motion "${MAX_PLACEMENTS_PER_MOTION:-4}" \
  --device "${DEVICE}"
