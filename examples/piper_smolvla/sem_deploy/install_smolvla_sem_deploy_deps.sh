#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

pip install -r "$SCRIPT_DIR/requirements-smolvla-extra.txt"
