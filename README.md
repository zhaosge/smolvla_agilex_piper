# SmolVLA AgileX Piper

这是一个基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot) 的定制仓库，目标是把 `AgileX Piper + Recorder_app + ROS2` 的真实机器人数据流接到 `SmolVLA` 训练与部署链路上。

当前仓库主要解决四件事：

- 将 `Recorder_app` 导出的 `mcap` 或标准化导出数据转换成本地 `LeRobotDataset`
- 提供单臂 `Piper` 的 `SmolVLA` 训练脚本
- 提供与现有 `robo_orchard_deploy` 兼容的 `SmolVLA` HTTP 推理服务
- 保留一套迁移进仓库的 `SEM/Piper` 部署示例，便于对照和兼容旧流程

## 仓库定位

上游 `LeRobot` 仍然是底座，这个 fork 主要新增和调整了 `Piper + SmolVLA` 相关的工具链：

- 数据准备：[`examples/piper_smolvla`](./examples/piper_smolvla)
- SmolVLA 训练：[`examples/piper_smolvla/train_smolvla_single_arm.sh`](./examples/piper_smolvla/train_smolvla_single_arm.sh)
- SmolVLA 部署：[`examples/piper_smolvla/smolvla_deploy`](./examples/piper_smolvla/smolvla_deploy)
- 旧 SEM 兼容部署：[`examples/piper_smolvla/sem_deploy`](./examples/piper_smolvla/sem_deploy)

如果你只关心这条 Piper 训练链路，优先看：

1. [`examples/piper_smolvla/README.md`](./examples/piper_smolvla/README.md)
2. [`examples/piper_smolvla/smolvla_deploy/README.md`](./examples/piper_smolvla/smolvla_deploy/README.md)
3. [`examples/piper_smolvla/sem_deploy/README.md`](./examples/piper_smolvla/sem_deploy/README.md)

## 环境要求

当前脚本默认基于以下运行方式：

- Ubuntu + ROS2 Humble
- `smolvla` conda 环境，Python 3.12
- CUDA GPU 用于训练
- `Recorder_app` 采集的 Piper 数据

建议先同步依赖：

```bash
uv sync --locked --extra training --extra smolvla
```

如果你已经有现成的 `smolvla` conda 环境，也可以直接复用。当前示例脚本默认会：

- 在训练和 HTTP 推理时 `conda activate smolvla`
- 在 `mcap` 提取和 ROS2 部署时使用系统 `ROS2 Humble` 环境

原因是 `rclpy` 仍依赖 ROS2 Humble 的 Python 3.10，而训练侧使用的是 Python 3.12。

## 目录结构

推荐的本地数据布局：

```text
SmolVLA/
├── data/
│   ├── piper_exports/
│   │   └── <task_export>/
│   └── lerobot/
│       └── <task_dataset>/
├── examples/
│   └── piper_smolvla/
├── outputs/
│   └── train/
└── src/
```

其中：

- `data/piper_exports/`：标准化后的 Piper 导出数据
- `data/lerobot/`：转换完成的本地 `LeRobotDataset`
- `outputs/train/`：训练输出、checkpoint、日志

这些目录默认都视为本地产物，不应提交到 Git。

## 快速开始

### 1. 原始 `mcap` 转成训练数据

如果你的数据来自 `Recorder_app` 原始 ROS2 包：

```bash
cd /path/to/SmolVLA

RAW_DATA_ROOT=/path/to/cube_on_plate \
ARM=left \
FPS=10 \
ACTION_MODE=auto \
bash examples/piper_smolvla/prepare_recorder_mcap_single_arm.sh
```

这个包装脚本会完成两步：

1. 从原始 `mcap` 提取成标准化导出格式
2. 再转换成可直接训练的本地 `LeRobotDataset`

更多字段映射和格式说明见 [`examples/piper_smolvla/README.md`](./examples/piper_smolvla/README.md)。

### 2. 估算训练步数

```bash
REPO_ROOT=/path/to/SmolVLA

source /home/ccc/.miniconda/etc/profile.d/conda.sh
conda activate smolvla

python examples/piper_smolvla/recommend_train_steps.py \
  --dataset-root "${REPO_ROOT}/data/lerobot/piper_plate_stack_left" \
  --dataset-repo-id local/piper_plate_stack_left \
  --batch-size 2 \
  --epochs 5 8 10
```

### 3. 启动 SmolVLA 训练

先做一次 smoke test：

```bash
REPO_ROOT=/path/to/SmolVLA

TRAIN_ARM=left \
DATASET_ROOT="${REPO_ROOT}/data/lerobot/piper_plate_stack_left" \
DATASET_REPO_ID=local/piper_plate_stack_left \
bash examples/piper_smolvla/train_smolvla_single_arm.sh smoke
```

再跑完整训练：

```bash
REPO_ROOT=/path/to/SmolVLA

TRAIN_ARM=left \
DATASET_ROOT="${REPO_ROOT}/data/lerobot/piper_plate_stack_left" \
DATASET_REPO_ID=local/piper_plate_stack_left \
STEPS=5000 \
BATCH_SIZE=2 \
bash examples/piper_smolvla/train_smolvla_single_arm.sh full
```

默认训练策略：

- 基础模型：`lerobot/smolvla_base`
- `policy.freeze_vision_encoder=true`
- `policy.train_expert_only=true`
- 数据集视频后端：`pyav`

脚本会自动把 Piper 数据字段重命名成 `SmolVLA` 期望的输入：

- `middle -> observation.images.camera1`
- 左臂训练：`left_wrist -> observation.images.camera2`
- 右臂训练：`right_wrist -> observation.images.camera2`
- 可选：`side -> observation.images.camera3`

## 部署

### SmolVLA HTTP 推理服务

当前仓库提供一个与现有 ROS2 打包节点兼容的 HTTP 推理服务：

```bash
cd /path/to/SmolVLA
bash examples/piper_smolvla/smolvla_deploy/run_model_infer_server.sh
```

可选参数：

```bash
SMOLVLA_MODEL_DIR=/abs/path/to/checkpoints/last/pretrained_model \
SMOLVLA_ACTIVE_ARM=left \
SMOLVLA_MAX_RETURN_ACTIONS=8 \
bash examples/piper_smolvla/smolvla_deploy/run_model_infer_server.sh
```

服务特点：

- 接收 `middle_rgb`、活动腕部 RGB、`joint_states` 和 `instruction`
- 模型输出是 `joint_delta`
- 服务端会把 `joint_delta` 累加回绝对关节目标
- 为兼容旧双臂 ROS2 节点，最终返回 `14D` 动作

详细说明见 [`examples/piper_smolvla/smolvla_deploy/README.md`](./examples/piper_smolvla/smolvla_deploy/README.md)。

### 旧 SEM 部署链路

如果你需要保留旧的 `SEM/Piper` 推理与打包流程，可参考：

- [`examples/piper_smolvla/sem_deploy/README.md`](./examples/piper_smolvla/sem_deploy/README.md)

这部分代码已经迁移进当前仓库，但运行时仍保持双环境拆分：

- 推理服务：`smolvla` conda 环境
- ROS2 打包节点：ROS2 Humble Python 3.10

## 当前工作流建议

推荐按下面顺序推进：

1. 先用 `prepare_recorder_mcap_single_arm.sh` 做一次数据打通
2. 用 `recommend_train_steps.py` 估算训练长度
3. 先跑 `smoke`，确认字段映射、HF 权重下载和显存都正常
4. 再跑 `full`
5. 训练稳定后再考虑：
   - 提高 `BATCH_SIZE`
   - `TRAIN_EXPERT_ONLY=false`
   - `FREEZE_VISION_ENCODER=false`

## 与上游 LeRobot 的关系

这个仓库不是要替代上游文档。若你需要上游通用能力，请直接参考：

- [LeRobot README](https://github.com/huggingface/lerobot)
- [LeRobot Docs](https://huggingface.co/docs/lerobot/index)

当前仓库主要关注：

- AgileX Piper 数据接入
- SmolVLA 在 Piper 上的单臂训练
- 与现有 ROS2 / RoboOrchard 部署链路对接

## 参考文档

- [`examples/piper_smolvla/README.md`](./examples/piper_smolvla/README.md)
- [`examples/piper_smolvla/smolvla_deploy/README.md`](./examples/piper_smolvla/smolvla_deploy/README.md)
- [`examples/piper_smolvla/sem_deploy/README.md`](./examples/piper_smolvla/sem_deploy/README.md)
- [`AGENT_GUIDE.md`](./AGENT_GUIDE.md)
- [`AGENTS.md`](./AGENTS.md)
