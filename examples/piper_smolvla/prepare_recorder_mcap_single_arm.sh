#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RAW_DATA_ROOT="${RAW_DATA_ROOT:?Set RAW_DATA_ROOT to the Recorder_app task or episode directory.}"
ARM="${ARM:-left}"
FPS="${FPS:-10}"
ACTION_MODE="${ACTION_MODE:-auto}"
SYNC_TOLERANCE_MS="${SYNC_TOLERANCE_MS:-50}"
USE_SIDE_CAMERA="${USE_SIDE_CAMERA:-0}"

TASK_BASENAME="$(basename "${RAW_DATA_ROOT}")"
EXPORT_ROOT="${EXPORT_ROOT:-${REPO_ROOT}/data/piper_exports/${TASK_BASENAME}_fps${FPS}_${ACTION_MODE}}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/lerobot/${TASK_BASENAME}_${ARM}_${ACTION_MODE}}"
EXPORT_REPO_ID="${EXPORT_REPO_ID:-local/${TASK_BASENAME}_export}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/${TASK_BASENAME}_${ARM}_${ACTION_MODE}}"

if [[ "${ARM}" != "left" && "${ARM}" != "right" ]]; then
  echo "Unsupported ARM=${ARM}. Use left or right." >&2
  exit 1
fi

if [[ "${USE_SIDE_CAMERA}" == "1" ]]; then
  if [[ "${ARM}" == "left" ]]; then
    SIDE_CAMERA_SOURCE_KEY="${SIDE_CAMERA_SOURCE_KEY:-right_wrist}"
  else
    SIDE_CAMERA_SOURCE_KEY="${SIDE_CAMERA_SOURCE_KEY:-left_wrist}"
  fi
else
  SIDE_CAMERA_SOURCE_KEY="${SIDE_CAMERA_SOURCE_KEY:-}"
fi

echo "Step 1/3: extracting normalized export from ${RAW_DATA_ROOT}"
set +u
source /opt/ros/humble/setup.bash
set -u
/usr/bin/python3 "${SCRIPT_DIR}/extract_recorder_mcap.py" \
  --input-root "${RAW_DATA_ROOT}" \
  --output-root "${EXPORT_ROOT}" \
  --repo-id "${EXPORT_REPO_ID}" \
  --fps "${FPS}" \
  --action-mode "${ACTION_MODE}" \
  --sync-tolerance-ms "${SYNC_TOLERANCE_MS}"

echo "Step 2/3: converting normalized export into LeRobot dataset"
source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

CONVERT_CMD=(
  python
  "${SCRIPT_DIR}/convert_piper_export.py"
  --manifest "${EXPORT_ROOT}/manifest.json"
  --output-root "${DATASET_ROOT}"
  --repo-id "${DATASET_REPO_ID}"
  --arm "${ARM}"
)

if [[ -n "${SIDE_CAMERA_SOURCE_KEY}" ]]; then
  CONVERT_CMD+=(--side-camera-source-key "${SIDE_CAMERA_SOURCE_KEY}")
fi

"${CONVERT_CMD[@]}"

echo "Step 3/3: recommending training step counts"
python "${SCRIPT_DIR}/recommend_train_steps.py" \
  --dataset-root "${DATASET_ROOT}" \
  --dataset-repo-id "${DATASET_REPO_ID}" \
  --batch-size 2 \
  --epochs 5 10 20
