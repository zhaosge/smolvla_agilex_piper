# Piper + SmolVLA

This folder provides a practical bridge from a Piper + Recorder_app export into a local LeRobot dataset, plus a first-pass SmolVLA training entrypoint for single-arm plate stacking.

It now supports two input paths:

- normalized export that already has `frames.jsonl + images/`
- raw Recorder_app ROS2 `mcap` episodes, extracted into that normalized export first

It also now includes a migrated SEM/Piper deployment bundle under:

- [sem_deploy/README.md](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/sem_deploy/README.md)

And a native SmolVLA HTTP deployment bundle under:

- [smolvla_deploy/README.md](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/smolvla_deploy/README.md)

That deployment bundle contains:

- the migrated SEM inference server for the `smolvla` conda env
- the migrated dual-arm ROS2 data-packing node
- the copied checkpoint, Piper URDF assets, and vendored RoboOrchard runtime code

The SmolVLA deployment bundle contains:

- an HTTP inference server compatible with `robo_orchard_deploy/dual_arm_sync_deploy_node.py`
- absolute joint-target reconstruction from `joint_delta` predictions
- a ready-to-use left-arm deployment JSON with `control_frequency=10`

The code here assumes:

- data collection stays on your existing `Recorder_app + ROS2 + Piper` stack
- first training is single-arm
- first visual input is `middle` fixed camera + active arm wrist camera
- depth, intrinsics, tf, and extra views are kept outside the first training loop

## Files

- [convert_piper_export.py](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/convert_piper_export.py): converts a normalized Recorder export into a local LeRobot dataset
- [extract_recorder_mcap.py](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/extract_recorder_mcap.py): extracts raw Recorder_app ROS2 `mcap` episodes into the normalized export format
- [prepare_recorder_mcap_single_arm.sh](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/prepare_recorder_mcap_single_arm.sh): one-shot wrapper for raw `mcap -> normalized export -> LeRobot dataset`
- [recommend_train_steps.py](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/recommend_train_steps.py): computes steps per epoch and suggested training lengths from dataset metadata
- [train_smolvla_single_arm.sh](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/train_smolvla_single_arm.sh): single-GPU SmolVLA fine-tuning script for Piper
- [manifest.example.json](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/manifest.example.json): template for the normalized export manifest
- [smolvla_deploy/README.md](/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/smolvla_deploy/README.md): SmolVLA inference server and ROS2 deployment example

## Recommended local layout

```text
SmolVLA/
├── data/
│   ├── piper_exports/
│   │   └── plate_stack_v1/
│   │       ├── manifest.json
│   │       └── episodes/
│   │           └── episode_0000/
│   │               ├── frames.jsonl
│   │               └── images/
│   │                   ├── middle/
│   │                   ├── left_wrist/
│   │                   └── right_wrist/
│   └── lerobot/
│       └── piper_plate_stack_left/
└── outputs/
    └── train/
```

## Mapping

The first version keeps the raw export flexible but maps it into a narrow LeRobot schema:

| Piper / Recorder source | Normalized export key | LeRobot feature | SmolVLA use |
| --- | --- | --- | --- |
| middle fixed RGB | `cameras.middle` | `observation.images.middle` | renamed to `observation.images.camera1` |
| left wrist RGB | `cameras.left_wrist` | `observation.images.left_wrist` | left-arm training: renamed to `observation.images.camera2` |
| right wrist RGB | `cameras.right_wrist` | `observation.images.right_wrist` | right-arm training: renamed to `observation.images.camera2` |
| optional extra fixed RGB | `cameras.side` | `observation.images.side` | optional `observation.images.camera3` |
| active arm low-dim state | `left_state` / `right_state` | `observation.state` | direct policy state input |
| active arm action target | `left_action` / `right_action` | `action` | direct policy supervision |
| episode outcome | `success` | `is_episode_successful` | stored for filtering, not used by model v1 |
| task text | `task` | frame `task` string | natural-language instruction |

What stays out of v1 model input:

- depth images
- camera intrinsics / extrinsics
- `tf_static`
- second fixed side camera if you do not explicitly enable it
- inactive arm state and action

## Raw Recorder_app `mcap` path

Your current Recorder_app episodes look like:

```text
cube_on_plate/
└── episode_2026_06_10-03_44_42/
    ├── episode_2026_06_10-03_44_42_0.mcap
    ├── episode_meta.json
    └── metadata.yaml
```

Those bags contain:

- RGB camera topics for `middle`, `left`, `right`
- joint states for both arms
- end-effector poses, depth, camera info, tf

Your old `cube_on_plate` recording did **not** contain a true control/action topic. For that old bag, the first training path has to use a synthesized action target:

- default: `joint_delta`
- definition: `action_t = joint_state_(t+1) - joint_state_t`
- alternative in the extractor: `next_state`

This is good enough for a first imitation-learning baseline, but it is weaker than recording true teleop commands. If you can add commanded joint targets or commanded EE deltas in future data collection, that is the better supervision source.

The updated Recorder_app config now records the CAN control-feedback topics:

- `/joint_states_ctrl_left`
- `/joint_states_ctrl_right`

and stores them in the bag as:

- `/action/robot_target/left/joint`
- `/action/robot_target/right/joint`

The extractor's default `--action-mode auto` now prefers those recorded target joints and falls back to `joint_delta` only when the bag does not contain them.

Important environment detail:

- `extract_recorder_mcap.py` must run with ROS2 Humble's system Python 3.10
- `convert_piper_export.py` and training run in the `smolvla` conda env
- the wrapper script handles this split automatically

### One command for raw `mcap`

```bash
cd /home/ccc/ros2_ws/src/SmolVLA

RAW_DATA_ROOT=/home/ccc/robo_orchard_data_recorder/example/workspace/challenge_cup/2026_06_10-03_18_33/data/zz/cube_on_plate \
ARM=left \
FPS=10 \
ACTION_MODE=auto \
bash examples/piper_smolvla/prepare_recorder_mcap_single_arm.sh
```

Optional third camera for left-arm training:

```bash
RAW_DATA_ROOT=/home/ccc/robo_orchard_data_recorder/example/workspace/challenge_cup/2026_06_10-03_18_33/data/zz/cube_on_plate \
ARM=left \
FPS=10 \
ACTION_MODE=auto \
USE_SIDE_CAMERA=1 \
bash examples/piper_smolvla/prepare_recorder_mcap_single_arm.sh
```

By default this writes:

- normalized export: `data/piper_exports/cube_on_plate_fps10_joint_delta`
- LeRobot dataset: `data/lerobot/cube_on_plate_left_joint_delta`

### Extraction only

If you want to inspect the intermediate normalized export:

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 examples/piper_smolvla/extract_recorder_mcap.py \
  --input-root /home/ccc/robo_orchard_data_recorder/example/workspace/challenge_cup/2026_06_10-03_18_33/data/zz/cube_on_plate \
  --output-root data/piper_exports/cube_on_plate_fps10_joint_delta \
  --repo-id local/cube_on_plate_export \
  --fps 10 \
  --action-mode auto
```

Then convert it with the existing converter:

```bash
source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

python examples/piper_smolvla/convert_piper_export.py \
  --manifest data/piper_exports/cube_on_plate_fps10_joint_delta/manifest.json \
  --output-root data/lerobot/cube_on_plate_left_joint_delta \
  --repo-id local/cube_on_plate_left_joint_delta \
  --arm left
```

## Normalized export format

The converter expects a manifest plus one `frames.jsonl` per episode.

Minimal `manifest.json`:

```json
{
  "repo_id": "local/piper_plate_stack_export",
  "robot_type": "piper_dual_arm",
  "fps": 10,
  "episodes": [
    {
      "episode_id": "episode_0000",
      "task": "stack three plates",
      "success": true,
      "frames_file": "episodes/episode_0000/frames.jsonl"
    }
  ]
}
```

Each line in `frames.jsonl`:

```json
{
  "left_state": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.0],
  "right_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "left_action": [0.01, 0.00, -0.01, 0.00, 0.02, 0.00, 0.0],
  "right_action": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "cameras": {
    "middle": "episodes/episode_0000/images/middle/000000.png",
    "left_wrist": "episodes/episode_0000/images/left_wrist/000000.png",
    "right_wrist": "episodes/episode_0000/images/right_wrist/000000.png"
  }
}
```

Notes:

- `left_state` / `right_state` and `left_action` / `right_action` only need to be fixed-size float vectors. The converter does not assume whether your action is joint delta or EE delta.
- if you use a side camera, add `cameras.side`
- per-frame `task` is optional; episode-level `task` is the default

## Convert export to LeRobot

Left-arm dataset:

```bash
source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla
cd /home/ccc/ros2_ws/src/SmolVLA

python examples/piper_smolvla/convert_piper_export.py \
  --manifest data/piper_exports/plate_stack_v1/manifest.json \
  --output-root data/lerobot/piper_plate_stack_left \
  --repo-id local/piper_plate_stack_left \
  --arm left
```

Right-arm dataset:

```bash
python examples/piper_smolvla/convert_piper_export.py \
  --manifest data/piper_exports/plate_stack_v1/manifest.json \
  --output-root data/lerobot/piper_plate_stack_right \
  --repo-id local/piper_plate_stack_right \
  --arm right
```

If you want the third camera in the dataset:

```bash
python examples/piper_smolvla/convert_piper_export.py \
  --manifest data/piper_exports/plate_stack_v1/manifest.json \
  --output-root data/lerobot/piper_plate_stack_left_3cam \
  --repo-id local/piper_plate_stack_left_3cam \
  --arm left \
  --side-camera-source-key side
```

## Inspect training length

```bash
python examples/piper_smolvla/recommend_train_steps.py \
  --dataset-root data/lerobot/piper_plate_stack_left \
  --dataset-repo-id local/piper_plate_stack_left \
  --batch-size 2 \
  --epochs 5 8 10
```

This prints frames, episodes, steps-per-epoch, and suggested `steps/save_freq/log_freq`.

## Train SmolVLA

Smoke test:

```bash
TRAIN_ARM=left \
DATASET_ROOT=/home/ccc/ros2_ws/src/SmolVLA/data/lerobot/piper_plate_stack_left \
DATASET_REPO_ID=local/piper_plate_stack_left \
bash /home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/train_smolvla_single_arm.sh smoke
```

The training wrapper defaults to `DATASET_VIDEO_BACKEND=pyav`, which is more
robust than `torchcodec` in mixed system/conda FFmpeg setups. If your
`torchcodec` install is known-good, override it explicitly:

```bash
DATASET_VIDEO_BACKEND=torchcodec \
bash /home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/train_smolvla_single_arm.sh smoke
```

Full first-pass run:

```bash
TRAIN_ARM=left \
DATASET_ROOT=/home/ccc/ros2_ws/src/SmolVLA/data/lerobot/piper_plate_stack_left \
DATASET_REPO_ID=local/piper_plate_stack_left \
STEPS=5000 \
BATCH_SIZE=2 \
bash /home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/train_smolvla_single_arm.sh full
```

Use all three cameras:

```bash
TRAIN_ARM=left \
USE_SIDE_CAMERA=1 \
DATASET_ROOT=/home/ccc/ros2_ws/src/SmolVLA/data/lerobot/piper_plate_stack_left_3cam \
DATASET_REPO_ID=local/piper_plate_stack_left_3cam \
bash /home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/train_smolvla_single_arm.sh full
```

## Actual SmolVLA checkpoint keys

The pretrained `lerobot/smolvla_base` checkpoint expects:

- `observation.state`
- `observation.images.camera1`
- `observation.images.camera2`
- `observation.images.camera3`
- output key `action`

The training script handles the rename automatically:

- left arm: `middle -> camera1`, `left_wrist -> camera2`
- right arm: `middle -> camera1`, `right_wrist -> camera2`
- optional side camera: `side -> camera3`
- without side camera: `--policy.empty_cameras=1`

## Practical defaults for your 16 GB GPU

The bundled training script starts conservative:

- `policy.path=lerobot/smolvla_base`
- `policy.freeze_vision_encoder=true`
- `policy.train_expert_only=true`
- `policy.use_amp=true`
- `batch_size=1` for smoke, `2` for first full run
- no eval env during training

Once the first run is stable, the next knobs to turn are:

1. raise `BATCH_SIZE` to `3` or `4` if VRAM allows
2. set `TRAIN_EXPERT_ONLY=false`
3. set `FREEZE_VISION_ENCODER=false`

## Proxy note

If your machine exports `ALL_PROXY=socks://...`, the training script rewrites it to `socks5://...` before any Hugging Face download. That matters for fetching `smolvla_base`.
