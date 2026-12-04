#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 DATASET_ROOT STAGE1_CHECKPOINT ARTIFACT_ROOT [DEVICE]" >&2
  exit 2
fi

DATASET_ROOT="$(realpath "$1")"
STAGE1_CHECKPOINT="$(realpath "$2")"
ARTIFACT_ROOT="$(realpath -m "$3")"
DEVICE="${4:-cuda:0}"

STAGE1_NORM="${STAGE1_NORM:-${DATASET_ROOT}/norm.npy}"
TEXT_OVERLAY="${STAGE2_TEXT_OVERLAY:-${DATASET_ROOT}}"
ROLLOUT_BATCH_SIZE="${STAGE2_ROLLOUT_BATCH_SIZE:-8}"
WORKERS="${STAGE2_PREP_WORKERS:-8}"
STATS_THREADS="${STAGE2_STATS_THREADS:-${WORKERS}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROLLOUT_ROOT="${ARTIFACT_ROOT}/rollouts"
GEOMETRY_ROOT="${ARTIFACT_ROOT}/geometry"
MANIFEST="${ARTIFACT_ROOT}/stage2_manifest_v1.json"
HAND_CACHE_ROOT="${ARTIFACT_ROOT}/hand_cache"
HAND_CACHE_MANIFEST="${HAND_CACHE_ROOT}/hand_cache_manifest.json"
STATS="${ARTIFACT_ROOT}/stage2_stats.pt"
ENV_FILE="${ARTIFACT_ROOT}/stage2_env.sh"

[[ -d "${DATASET_ROOT}" ]] || { echo "Dataset not found: ${DATASET_ROOT}" >&2; exit 2; }
[[ -f "${STAGE1_CHECKPOINT}" ]] || { echo "Checkpoint not found: ${STAGE1_CHECKPOINT}" >&2; exit 2; }
[[ -f "${STAGE1_NORM}" ]] || { echo "Normalization file not found: ${STAGE1_NORM}" >&2; exit 2; }
[[ -d "${TEXT_OVERLAY}" ]] || { echo "Text overlay not found: ${TEXT_OVERLAY}" >&2; exit 2; }

if [[ -d "${ARTIFACT_ROOT}" ]] && [[ -n "$(find "${ARTIFACT_ROOT}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Artifact directory must be empty: ${ARTIFACT_ROOT}" >&2
  exit 2
fi
mkdir -p "${ARTIFACT_ROOT}"

cd "${CODE_ROOT}"

python tools/generate_unified_stage1_rollouts.py \
  --dataset-root "${DATASET_ROOT}" \
  --plain-text-overlay "${TEXT_OVERLAY}" \
  --checkpoint "${STAGE1_CHECKPOINT}" \
  --stage1-norm "${STAGE1_NORM}" \
  --output-root "${ROLLOUT_ROOT}" \
  --selection-mode all-windows \
  --batch-size "${ROLLOUT_BATCH_SIZE}" \
  --seed 42 \
  --device "${DEVICE}"

python tools/precompute_stage2_geometry.py \
  --dataset-root "${DATASET_ROOT}" \
  --selection-root "${ROLLOUT_ROOT}" \
  --output-root "${GEOMETRY_ROOT}" \
  --workers "${WORKERS}"

python tools/build_stage2_rollout_manifest.py \
  --records-root "${ROLLOUT_ROOT}/records" \
  --selection-root "${ROLLOUT_ROOT}" \
  --geometry-manifest "${GEOMETRY_ROOT}/geometry_manifest.json" \
  --stage1-checkpoint "${STAGE1_CHECKPOINT}" \
  --output "${MANIFEST}"

python tools/build_stage2_light_hand_cache.py \
  --manifest "${MANIFEST}" \
  --unified-root "${DATASET_ROOT}" \
  --output-dir "${HAND_CACHE_ROOT}"

python tools/build_stage2_fullbody_stats.py \
  --manifest "${MANIFEST}" \
  --unified-root "${DATASET_ROOT}" \
  --output "${STATS}" \
  --threads "${STATS_THREADS}"

STAGE1_SHA256="$(sha256sum "${STAGE1_CHECKPOINT}" | awk '{print $1}')"
{
  printf 'export STAGE2_MANIFEST=%q\n' "${MANIFEST}"
  printf 'export STAGE2_HAND_CACHE_MANIFEST=%q\n' "${HAND_CACHE_MANIFEST}"
  printf 'export STAGE2_STATS=%q\n' "${STATS}"
  printf 'export STAGE1_SHA256=%q\n' "${STAGE1_SHA256}"
} > "${ENV_FILE}"

echo "Stage-II artifacts are ready: ${ARTIFACT_ROOT}"
echo "Before training, run: source ${ENV_FILE}"
