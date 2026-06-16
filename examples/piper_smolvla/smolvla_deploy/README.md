# SmolVLA Deploy

This folder contains a `SmolVLA` HTTP inference server that is wire-compatible
with the existing `robo_orchard_deploy` ROS2 packing node.

## What it expects

It accepts the same multipart POST fields that
`dual_arm_sync_deploy_node.py` sends, but only uses the subset needed by the
single-arm `SmolVLA` policy:

- `middle_rgb`
- active wrist RGB: `left_rgb` for the current checkpoint
- `joint_states`
- `instruction`

Extra depth / intrinsics / extrinsics fields are accepted and ignored.

## Important behavior

- The trained policy currently predicts `joint_delta`, not absolute joint
  targets.
- This server converts the predicted delta chunk into absolute joint commands by
  cumulative summation from the current observed joint state.
- The current fine-tuned SmolVLA checkpoint observes 6 arm joints but predicts 7
  action values. The server accepts the ROS2 node's 14D dual-arm state, feeds the
  first 6 active-arm joints to the model, and uses the full 7D active-arm state
  when reconstructing absolute joint targets.
- For compatibility with the dual-arm ROS2 node, it returns `14D` actions by
  holding the inactive arm at its current state.
- The dataset was exported at `10 FPS`, so the ROS2 `control_frequency` should
  also be `10`.
- For closed-loop robot testing with the current ROS2 deploy node, start with
  `SMOLVLA_MAX_RETURN_ACTIONS=8`. The node sleeps for 0.5 seconds after each
  returned chunk, so single-step chunks look discontinuous.

## Start the server

```bash
cd /home/ccc/ros2_ws/src/SmolVLA
bash examples/piper_smolvla/smolvla_deploy/run_model_infer_server.sh
```

Optional overrides:

```bash
SMOLVLA_MODEL_DIR=/abs/path/to/checkpoints/last/pretrained_model \
SMOLVLA_ACTIVE_ARM=left \
SMOLVLA_MAX_RETURN_ACTIONS=8 \
bash examples/piper_smolvla/smolvla_deploy/run_model_infer_server.sh
```

## Start the ROS2 packing node

```bash
cd /home/ccc/ros2_ws
source install/setup.bash
ros2 launch robo_orchard_deploy launch_dual_arm_sync_deployment.launch.py \
  config_file:=/home/ccc/ros2_ws/src/SmolVLA/examples/piper_smolvla/smolvla_deploy/deploy_example_left_cube_on_plate.json
```

## Health check

```bash
curl http://127.0.0.1:2000/healthz
```

## Local request smoke test

If the server starts but prints nothing else, that only means no client has sent a
request yet. You can verify the HTTP path without ROS2:

```bash
cd /home/ccc/ros2_ws/src/SmolVLA
source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla
python examples/piper_smolvla/smolvla_deploy/test_http_infer.py
```
