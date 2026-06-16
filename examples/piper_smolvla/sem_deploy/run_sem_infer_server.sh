#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

export PYTHONNOUSERSITE=1
export SEM_MODEL_CKPT="${SEM_MODEL_CKPT:-$SCRIPT_DIR/checkpoints/stack_bowls_three/model.safetensors}"
export SEM_MODEL_CONFIG="${SEM_MODEL_CONFIG:-$SCRIPT_DIR/config_sem_robotwin_depth_piper_old.py}"
export SEM_MODEL_PORT="${SEM_MODEL_PORT:-2000}"

python "$SCRIPT_DIR/model_infer_server.py"
