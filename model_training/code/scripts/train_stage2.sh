#!/usr/bin/env bash
set -euo pipefail

: "${INTERWEAVE_STAGE2_OUTPUT:?Set INTERWEAVE_STAGE2_OUTPUT to a new output directory}"
: "${STAGE2_MANIFEST:?Set STAGE2_MANIFEST to stage2_manifest_v1.json}"
: "${STAGE2_HAND_CACHE_MANIFEST:?Set STAGE2_HAND_CACHE_MANIFEST to hand_cache_manifest.json}"
: "${STAGE2_STATS:?Set STAGE2_STATS to the train-only Stage-II statistics file}"

GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29625}"
TORCHRUN="${TORCHRUN:-torchrun}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INIT_CHECKPOINT="${STAGE2_INIT_CHECKPOINT:-}"
STAGE1_SHA256="${STAGE1_SHA256:-}"

INIT_ARGS=()
if [[ -n "${INIT_CHECKPOINT}" ]]; then
  INIT_ARGS+=(--init-checkpoint "${INIT_CHECKPOINT}")
fi

HASH_ARGS=()
if [[ -n "${STAGE1_SHA256}" ]]; then
  HASH_ARGS+=(--stage1-sha256 "${STAGE1_SHA256}")
fi

cd "${CODE_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${TORCHRUN}" \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT}" \
  train_stage2.py \
  --manifest "${STAGE2_MANIFEST}" \
  --hand-cache-manifest "${STAGE2_HAND_CACHE_MANIFEST}" \
  --stats "${STAGE2_STATS}" \
  --output-dir "${INTERWEAVE_STAGE2_OUTPUT}" \
  "${INIT_ARGS[@]}" \
  "${HASH_ARGS[@]}" \
  --epochs 40 \
  --batch-size 16 \
  --workers 3 \
  --geometry-locality-batches \
  --object-points 256 \
  --scene-points 2048 \
  --legacy-geometry-weight 0.25 \
  --verify-hashes \
  --checkpoint-interval 1 \
  "$@"
