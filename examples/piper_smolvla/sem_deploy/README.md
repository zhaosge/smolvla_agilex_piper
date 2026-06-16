# SEM Deploy In SmolVLA

This directory contains the migrated SEM/Piper deployment assets that were
previously spread across `robo_orchard_deploy`, `RoboOrchardLab`,
`RoboOrchardCore`, and `piper_ros`.

## What was copied

- `model_infer_server.py`
- `dual_arm_sync_deploy_node.py`
- `deploy_config.py`
- `deploy_example.json`
- `config_sem_robotwin.py`
- `config_sem_robotwin_depth_piper_old.py`
- `checkpoints/stack_bowls_three/model.safetensors`
- `assets/piper_description/`
- `vendor/robo_orchard_lab/`
- `vendor/robo_orchard_core/`
- `vendor/pytorch3d/`

## Important runtime split

The code is now under `SmolVLA`, but runtime still splits in two:

- inference server: `smolvla` conda env
- ROS2 packing node: ROS2 Humble Python 3.10

Reason: `smolvla` uses Python 3.12, while ROS2 Humble's `rclpy` binary module is
built for Python 3.10.

## First-time dependency install

The `smolvla` env still needs a few extra packages for this SEM deployment:

```bash
cd /home/ccc/ros2_ws/src/SmolVLA
bash examples/piper_smolvla/sem_deploy/install_smolvla_sem_deploy_deps.sh
```

## Start inference server

```bash
cd /home/ccc/ros2_ws/src/SmolVLA
bash examples/piper_smolvla/sem_deploy/run_sem_infer_server.sh
```

Optional overrides:

```bash
SEM_MODEL_PORT=2000 \
SEM_MODEL_CKPT=/abs/path/to/model.safetensors \
SEM_MODEL_CONFIG=/abs/path/to/config_sem_robotwin_depth_piper_old.py \
bash examples/piper_smolvla/sem_deploy/run_sem_infer_server.sh
```

## Start ROS2 packing node

```bash
cd /home/ccc/ros2_ws/src/SmolVLA
bash examples/piper_smolvla/sem_deploy/run_dual_arm_sync_deploy_node.sh
```

Optional override:

```bash
SMOL_DEPLOY_CONFIG=/abs/path/to/deploy_example.json \
bash examples/piper_smolvla/sem_deploy/run_dual_arm_sync_deploy_node.sh
```

## Verified status

- checkpoint loads after key remap
- fake-request inference path returns `actions.shape == (38, 14)`
- the old Piper depth path requires 4-channel repeated depth input

## Known constraints

- `smolvla` env is currently missing the packages listed in
  `requirements-smolvla-extra.txt` until you install them
- ROS2 node still depends on the host ROS2 Humble install
