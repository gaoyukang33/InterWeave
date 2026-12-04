#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 /path/to/custom_data /path/to/object_bps_basis.pt [device]"}
BPS_PATH=${2:?"Usage: $0 /path/to/custom_data /path/to/object_bps_basis.pt [device]"}
DEVICE=${3:-cuda:0}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET_ROOT="${DATA_ROOT}/dataset"

INTERWEAVE_DATA_ROOT="${DATA_ROOT}" \
  python "${SCRIPT_DIR}/build_interweave_stage1_dataset.py" finalize --device "${DEVICE}"

for script in \
  precompute_interweave_stage1_bps.py \
  precompute_interweave_sequence_bps.py; do
  python "${SCRIPT_DIR}/${script}" init \
    --root "${DATASET_ROOT}" --bps-path "${BPS_PATH}"
  python "${SCRIPT_DIR}/${script}" worker \
    --root "${DATASET_ROOT}" --bps-path "${BPS_PATH}"
  python "${SCRIPT_DIR}/${script}" finalize \
    --root "${DATASET_ROOT}" --bps-path "${BPS_PATH}"
done
