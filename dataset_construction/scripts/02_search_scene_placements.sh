#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 /path/to/custom_data"}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

python "${SCRIPT_DIR}/search_motion_scene_occ.py" \
  --occ-root "${DATA_ROOT}/swept_occupancy" \
  --motion-root "${DATA_ROOT}/motions" \
  --object-root "${DATA_ROOT}/objects" \
  --scene-root "${DATA_ROOT}/scenes" \
  --output-root "${DATA_ROOT}/placements" \
  --scene-voxel-size "${SCENE_VOXEL_SIZE:-0.02}" \
  --motion-limit 0 --scene-limit 0 --yaw-step 30 \
  --floor-layers 4 --min-support 0.60 \
  --max-human-collision 0.002 --max-object-collision 0.001 \
  --per-yaw 12 --keep 30 --nms-radius 20
