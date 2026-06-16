#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-full}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

if [[ "${ALL_PROXY:-}" == socks://* ]]; then
  export ALL_PROXY="socks5://${ALL_PROXY#socks://}"
fi
if [[ "${all_proxy:-}" == socks://* ]]; then
  export all_proxy="socks5://${all_proxy#socks://}"
fi

TRAIN_ARM="${TRAIN_ARM:-left}"
USE_SIDE_CAMERA="${USE_SIDE_CAMERA:-0}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/lerobot/piper_plate_stack_${TRAIN_ARM}}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_plate_stack_${TRAIN_ARM}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/train/piper_${TRAIN_ARM}_smolvla_${MODE}}"
JOB_NAME="${JOB_NAME:-piper_${TRAIN_ARM}_smolvla_${MODE}}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"
POLICY_DEVICE="${POLICY_DEVICE:-cuda}"
USE_AMP="${USE_AMP:-true}"
FREEZE_VISION_ENCODER="${FREEZE_VISION_ENCODER:-true}"
TRAIN_EXPERT_ONLY="${TRAIN_EXPERT_ONLY:-true}"
TRAIN_STATE_PROJ="${TRAIN_STATE_PROJ:-true}"
POLICY_PUSH_TO_HUB="${POLICY_PUSH_TO_HUB:-false}"
WANDB_ENABLE="${WANDB_ENABLE:-false}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
LOG_FREQ="${LOG_FREQ:-50}"
SAVE_FREQ="${SAVE_FREQ:-500}"
EVAL_FREQ="${EVAL_FREQ:-0}"
DATASET_RETURN_UINT8="${DATASET_RETURN_UINT8:-true}"
DATASET_VIDEO_BACKEND="${DATASET_VIDEO_BACKEND:-pyav}"

case "${TRAIN_ARM}" in
  left)
    WRIST_KEY="observation.images.left_wrist"
    ;;
  right)
    WRIST_KEY="observation.images.right_wrist"
    ;;
  *)
    echo "Unsupported TRAIN_ARM=${TRAIN_ARM}. Use left or right." >&2
    exit 1
    ;;
esac

if [[ "${USE_SIDE_CAMERA}" == "1" ]]; then
  RENAME_MAP="{\"observation.images.middle\":\"observation.images.camera1\",\"${WRIST_KEY}\":\"observation.images.camera2\",\"observation.images.side\":\"observation.images.camera3\"}"
  POLICY_EMPTY_CAMERAS="${POLICY_EMPTY_CAMERAS:-0}"
else
  RENAME_MAP="{\"observation.images.middle\":\"observation.images.camera1\",\"${WRIST_KEY}\":\"observation.images.camera2\"}"
  POLICY_EMPTY_CAMERAS="${POLICY_EMPTY_CAMERAS:-1}"
fi

case "${MODE}" in
  smoke)
    STEPS="${STEPS:-200}"
    BATCH_SIZE="${BATCH_SIZE:-1}"
    SAVE_FREQ="${SAVE_FREQ:-100}"
    LOG_FREQ="${LOG_FREQ:-20}"
    ;;
  full)
    STEPS="${STEPS:-5000}"
    BATCH_SIZE="${BATCH_SIZE:-2}"
    ;;
  *)
    echo "Unsupported mode ${MODE}. Use smoke or full." >&2
    exit 1
    ;;
esac

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "DATASET_ROOT does not exist: ${DATASET_ROOT}" >&2
  exit 1
fi

CMD=(
  lerobot-train
  "--policy.path=${POLICY_PATH}"
  "--dataset.repo_id=${DATASET_REPO_ID}"
  "--dataset.root=${DATASET_ROOT}"
  "--dataset.return_uint8=${DATASET_RETURN_UINT8}"
  "--dataset.video_backend=${DATASET_VIDEO_BACKEND}"
  "--output_dir=${OUTPUT_DIR}"
  "--job_name=${JOB_NAME}"
  "--batch_size=${BATCH_SIZE}"
  "--steps=${STEPS}"
  "--num_workers=${NUM_WORKERS}"
  "--prefetch_factor=${PREFETCH_FACTOR}"
  "--log_freq=${LOG_FREQ}"
  "--save_freq=${SAVE_FREQ}"
  "--eval_freq=${EVAL_FREQ}"
  "--policy.device=${POLICY_DEVICE}"
  "--policy.use_amp=${USE_AMP}"
  "--policy.freeze_vision_encoder=${FREEZE_VISION_ENCODER}"
  "--policy.train_expert_only=${TRAIN_EXPERT_ONLY}"
  "--policy.train_state_proj=${TRAIN_STATE_PROJ}"
  "--policy.empty_cameras=${POLICY_EMPTY_CAMERAS}"
  "--policy.push_to_hub=${POLICY_PUSH_TO_HUB}"
  "--wandb.enable=${WANDB_ENABLE}"
  "--rename_map=${RENAME_MAP}"
)

if [[ -n "${POLICY_REPO_ID:-}" ]]; then
  CMD+=("--policy.repo_id=${POLICY_REPO_ID}")
fi

echo "Running SmolVLA training with:"
printf '  %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
