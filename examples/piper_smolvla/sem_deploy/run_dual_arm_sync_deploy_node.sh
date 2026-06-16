#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

source /opt/ros/humble/setup.bash

export SMOL_DEPLOY_CONFIG="${SMOL_DEPLOY_CONFIG:-$SCRIPT_DIR/deploy_example.json}"

/usr/bin/python3 "$SCRIPT_DIR/dual_arm_sync_deploy_node.py"
