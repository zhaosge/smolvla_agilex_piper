# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import json
import logging
import importlib
import os
import sys
from io import BytesIO

# Prefer the active conda env packages over user-site packages. The RoboTwin
# environment is currently broken if ~/.local torch/transformers leak in.
sys.path = [p for p in sys.path if "/.local/lib/python" not in p]

PACKAGE_DIR = os.path.dirname(__file__)
VENDOR_DIR = os.path.join(PACKAGE_DIR, "vendor")
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)
if os.path.isdir(VENDOR_DIR) and VENDOR_DIR not in sys.path:
    sys.path.insert(0, VENDOR_DIR)

import torch
import numpy as np
from flask import Flask, Response, jsonify, request
from gevent.pywsgi import WSGIServer
from safetensors.torch import load_file

app = Flask(__name__)

logger = logging.getLogger("model_infer_server")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


def resolve_path(path_value):
    if not path_value:
        return None
    if os.path.isabs(path_value):
        return path_value

    candidates = [
        os.path.join(PACKAGE_DIR, path_value),
        os.path.join(VENDOR_DIR, path_value),
        os.path.abspath(path_value),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]

def load_config(config_file):
    assert config_file.endswith(".py")
    module_name = os.path.split(config_file)[-1][:-3]
    spec = importlib.util.spec_from_file_location(module_name, config_file)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


class ModelInference:
    def __init__(self):
        # Load your model here
        class SEMModel:
            def __init__(self, ckpt_path, config_file):
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
                ckpt_path = resolve_path(ckpt_path)
                self.ckpt_path = ckpt_path
                self.infer_count = 0
                self.left_grasp_idx = 0
                # Load configuration
                config_path = resolve_path(config_file)
                if not config_path or not os.path.exists(config_path):
                    raise FileNotFoundError(
                        f"Config file not found: {config_file}"
                    )
                self.cfg = load_config(config_path)

                # Build transforms (only validation needed for deployment)
                _, self.transforms = self._build_transforms()
                from robo_orchard_lab.utils.build import build

                if self.transforms is not None:
                    self.transforms = [build(x) for x in self.transforms]
                # Build model
                self.model = self._build_model()

                self._load_checkpoint()
                self.model.eval()
                self.model.to(self.device)

                # === 新增: 初始化夹取状态 ===
                self.gripper_indices = [6, 13]  # 左右夹爪通道
                self.grasping_state = {idx: False for idx in self.gripper_indices}  # 持久状态变量

            def _build_transforms(self):
                """Builds data transforms using the function from the config file."""
                if hasattr(self.cfg, "build_transforms"):
                    print("Building transforms...")
                    # 如果需要使用FK计算T_cam2world,则传入clibration;否则需要在机械臂端读取
                    train_transforms, val_transforms = self.cfg.build_transforms(
                        self.cfg.config
                    )
                    return (
                        train_transforms,
                        val_transforms,
                    )  # Keep both for potential inverse transforms later
                else:
                    print(
                        "Warning: Config file does not contain a ",
                        "build_transforms' function.",
                    )
                    return None, None
            
            def _build_model(self):
                """Builds the model using the function from the config file."""
                if hasattr(self.cfg, "build_model"):
                    print("Building model...")
                    model = self.cfg.build_model(self.cfg.config)
                    return model
                else:
                    raise AttributeError(
                        "Config file must contain a 'build_model' function."
                    )
            
            def _load_checkpoint(self):
                """Loads the model checkpoint."""
                if not os.path.exists(self.ckpt_path):
                    raise FileNotFoundError(
                        f"Checkpoint file not found: {self.ckpt_path}"
                    )
                print(f"Loading checkpoint from: {self.ckpt_path}")

                def _remap_state_dict_keys(state_dict):
                    remapped = {}
                    for key, value in state_dict.items():
                        new_key = key
                        if new_key.startswith("backbone_3d.backbone."):
                            new_key = "backbone_3d." + new_key[
                                len("backbone_3d.backbone.") :
                            ]
                        if new_key.startswith("decoder.head.upsamples."):
                            parts = new_key.split(".")
                            if (
                                len(parts) == 6
                                and parts[4] == "1"
                                and parts[5] in {"weight", "bias"}
                            ):
                                new_key = (
                                    f"decoder.head.convs.{parts[3]}.{parts[5]}"
                                )
                        remapped[new_key] = value
                    return remapped

                try:
                    from safetensors.torch import load_model as load_safetensors

                    try:
                        load_safetensors(
                            self.model, self.ckpt_path, device=str(self.device)
                        )
                    except RuntimeError as exc:
                        print(
                            "Direct safetensors load failed, retrying with "
                            f"checkpoint key remap: {exc}"
                        )
                        state_dict = load_file(self.ckpt_path, device=str(self.device))
                        state_dict = _remap_state_dict_keys(state_dict)
                        missing_keys, unexpected_keys = self.model.load_state_dict(
                            state_dict, strict=False
                        )
                        print(
                            f"num of missing_keys: {len(missing_keys)},"
                            f"num of unexpected_keys: {len(unexpected_keys)}"
                        )
                        print(
                            f"missing_keys:\n {missing_keys}\n"
                            f"unexpected_keys:\n {unexpected_keys}"
                        )
                        if missing_keys or unexpected_keys:
                            raise RuntimeError(
                                "Checkpoint remap still produced incompatible "
                                "state_dict."
                            ) from exc
                except ImportError:
                    print("safetensors not found, using torch.load.")
                    state_dict = torch.load(self.ckpt_path, map_location=self.device)
                    if "state_dict" in state_dict:
                        state_dict = state_dict["state_dict"]
                    state_dict = _remap_state_dict_keys(state_dict)
                    missing_keys, unexpected_keys = self.model.load_state_dict(
                        state_dict, strict=False
                    )
                    print(
                        f"num of missing_keys: {len(missing_keys)},"
                        f"num of unexpected_keys: {len(unexpected_keys)}"
                    )
                    print(
                        f"missing_keys:\n {missing_keys}\n"
                        f"unexpected_keys:\n {unexpected_keys}"
                    )
                print("Checkpoint loaded successfully.")


            # def infer(self, input_data):
            #     actions = self.model(input_data)[0]["pred_actions"][0]
            #     valid_action_step = 32
            #     actions = actions[:valid_action_step, :, 0].cpu().numpy()

            #     # === 参数配置 ===
            #     grasp_threshold = -0.002   # 检测“抓取动作”
            #     release_threshold = 0.001  # 检测“放置动作”
            #     scale_factor = 0.001         # 缩放比例

            #     is_grasping = {idx: False for idx in self.gripper_indices}

            #     for idx in self.gripper_indices:
            #         triggered = False
            #         for t in range(1, len(actions)):
            #             delta = actions[t, idx] - actions[t - 1, idx]

            #             # === 检测抓取动作 ===
            #             if delta < grasp_threshold and not self.grasping_state[idx]:
            #                 is_grasping[idx] = True
            #                 self.grasping_state[idx]=True
            #                 if self.left_grasp_idx == 1:
            #                     print("modify the 5-th joint of left arm")
            #                     actions[t-10:t+1, 4] = actions[t-10:t+1:, 4] + 0.5
            #                 # if self.left_grasp_idx == 2:
            #                 #     print("modify the 1-th joint of right arm")
            #                 #     actions[t:t+2, 8] = actions[t:t+2, 8] + 0.3
            #                 self.left_grasp_idx += 1
            #                 print(f"[INFO] Gripper {idx} closing detected at step {t}, entering grasp mode.")
            #                 actions[t:, idx] *= scale_factor  # 从此刻起的所有时间步都调小
            #                 triggered = True
            #                 break  # 立刻退出时间步循环

            #             # === 检测放置动作 ===
            #             elif delta > release_threshold and self.grasping_state[idx]:
            #                 is_grasping[idx] = False
            #                 self.grasping_state[idx]=False
            #                 actions[t, idx] = 0.09
            #                 print(actions[t, idx])
            #                 print(f"[INFO] Gripper {idx} opening detected at step {t}, exiting grasp mode.")
            #                 triggered = True
            #                 break

            #         if triggered:
            #             # 如果该 gripper 已经触发，则无需再检测其他 gripper
            #             break
                
            #     print(is_grasping[13])
            #     print(self.grasping_state[13])
            #     for idx in self.gripper_indices:
            #         if is_grasping[idx] == False and self.grasping_state[idx] == True:
            #             actions[:, idx] *= scale_factor  # 从此刻起的所有时间步都调小
            #         # if idx == 13 and is_grasping[idx] == False and self.grasping_state[idx] == False:
            #         #     print("hello")
            #         #     actions[:, idx] == 0.0915
                

            #     # actions[:, :6] = 0.0
            #     # actions[:, 7] = 0.096
            #     # === 新增：最后动作保持 ===
            #     hold_steps = 6
            #     last_action = actions[-1][None, ...]
            #     hold_block = np.repeat(last_action, hold_steps, axis=0)
            #     actions = np.concatenate([actions, hold_block], axis=0)

            #     return actions
            
            def infer(self, input_data):
                actions = self.model(input_data)[0]["pred_actions"][0]
                valid_action_step = 32
                actions = actions[:valid_action_step, :, 0].cpu().numpy()

                # === 新增：最后动作保持 ===
                hold_steps = 6
                last_action = actions[-1][None, ...]
                hold_block = np.repeat(last_action, hold_steps, axis=0)
                actions = np.concatenate([actions, hold_block], axis=0)

                return actions

            
            # def infer(self, input_data, is_first_inference=False):
            #     actions = self.model(input_data)[0]["pred_actions"][0]
                
            #     valid_action_step = 32
            #     actions = actions[:valid_action_step, :, 0].cpu().numpy()
            #     # actions 形状：[T, num_arms, action_dim]

            #     release_threshold = 0.0015  # 检测“放置动作”

            #     # === 第一次推理时，强制调整 gripper 值 ===
            #     if self.infer_count == 0:
            #         # 假设 gripper 是每个手臂的最后一个关节（索引 -1）
            #         # 如果你知道确切索引（例如 6 或 13），可改成 actions[..., 6] = 0.1
            #         actions[:, 6] = 0.1
            #         actions[:, 13] = 0.1
            #         self.infer_count += 1
            #         print("✅ First inference: forced gripper joint to 0.1")
                
            #     for idx in self.gripper_indices:
            #         triggered = False
            #         for t in range(1, len(actions)):
            #             delta = actions[t, idx] - actions[t - 1, idx]

            #             # === 检测放置动作 ===
            #             if delta > release_threshold:
            #                 print(f"[INFO] Gripper {idx} opening detected at step {t}, exiting grasp mode.")
            #                 actions[t:, idx] = 0.09
            #                 triggered = True
            #                 break
            #         if triggered:
            #             # 如果该 gripper 已经触发，则无需再检测其他 gripper
            #             break

            #     # actions[:, :6] = 0.0
            #     # actions[:, 7] = 0.096
            #     # === 新增：最后动作保持 ===
            #     hold_steps = 6  # 保持帧数
            #     last_action = actions[-1][None, ...]  # (1, num_arms, action_dim)
            #     hold_block = np.repeat(last_action, hold_steps, axis=0)

            #     # 拼接成新的动作序列
            #     actions = np.concatenate([actions, hold_block], axis=0)

                # return actions

        default_ckpt = os.path.join(
            PACKAGE_DIR,
            "checkpoints",
            "stack_bowls_three",
            "model.safetensors",
        )
        default_config = os.path.join(
            PACKAGE_DIR,
            "config_sem_robotwin_depth_piper_old.py",
        )
        ckpt_path = os.environ.get("SEM_MODEL_CKPT", default_ckpt)
        config_file = os.environ.get("SEM_MODEL_CONFIG", default_config)

        self.model = SEMModel(
            ckpt_path=ckpt_path,
            config_file=config_file,
        )
        logger.info("Using checkpoint: %s", resolve_path(ckpt_path))
        logger.info("Using config: %s", resolve_path(config_file))
        logger.info("Model loaded successfully.")

    def infer(self, request_data):
        print(">>> Received POST request with files:", request_data.keys())
        try:
            def _load_cam_depth(key):
                depth = np.load(BytesIO(request_data[key].read())).astype(
                    np.float64
                )
                if depth.ndim == 2:
                    depth = np.repeat(depth[..., None], 4, axis=-1)
                elif depth.ndim == 3 and depth.shape[-1] == 1:
                    depth = np.repeat(depth, 4, axis=-1)
                return depth

            images = np.stack(
                [
                    np.load(BytesIO(request_data["left_rgb"].read())).astype(
                        np.uint8
                    ),
                    np.load(BytesIO(request_data["middle_rgb"].read())).astype(
                        np.uint8
                    ),
                    np.load(BytesIO(request_data["right_rgb"].read())).astype(
                        np.uint8
                    ),
                ]
            )

            depths = (
                np.stack(
                    [
                        _load_cam_depth("left_depth"),
                        _load_cam_depth("middle_depth"),
                        _load_cam_depth("right_depth"),
                    ]
                )
                / 1000.0
            )

            joint_state = np.load(
                BytesIO(request_data["joint_states"].read())
            ).astype(np.float64)

            intrinsics = np.eye(4)[None].repeat(3, axis=0)
            intrinsics[0, :3] = np.load(
                BytesIO(request_data["left_camera_intrinsic"].read())
            ).astype(np.float64)
            intrinsics[1, :3] = np.load(
                BytesIO(request_data["middle_camera_intrinsic"].read())
            ).astype(np.float64)
            intrinsics[2, :3] = np.load(
                BytesIO(request_data["right_camera_intrinsic"].read())
            ).astype(np.float64)

            # === 新增：解析 T_world2cam ===
            left_T_world2cam = np.load(
                BytesIO(request_data["left_T_world2cam"].read())
            ).astype(np.float64)
            middle_T_world2cam = np.load(
                BytesIO(request_data["middle_T_world2cam"].read())
            ).astype(np.float64)
            right_T_world2cam = np.load(
                BytesIO(request_data["right_T_world2cam"].read())
            ).astype(np.float64)

            T_world2cam = np.stack(
                [left_T_world2cam, middle_T_world2cam, right_T_world2cam],
                axis=0
            )  # shape (3,4,4)

            input_data = {
                "imgs": images,
                "depths": depths,
                "joint_state": joint_state,
                "intrinsic": intrinsics,
                "T_world2cam": T_world2cam,
                "text": request_data["instruction"].read().decode("utf-8"),
                # input_data这里少了T_world2cam, T_base2world, step_index
                "step_index": len(joint_state) - 1,
            }
            for transform in self.model.transforms:
                if transform is None:
                    continue
                input_data = transform(input_data)
            for k, v in input_data.items():
                if isinstance(v, torch.Tensor):
                    input_data[k] = v[None]
                else:
                    input_data[k] = [v]
            actions = self.model.infer(input_data)
            logger.info(
                "Inference succeeded: imgs=%s depths=%s joint_state=%s intrinsic=%s T_world2cam=%s actions=%s",
                images.shape,
                depths.shape,
                joint_state.shape,
                intrinsics.shape,
                T_world2cam.shape,
                None if actions is None else actions.shape,
            )
            return actions

        except Exception as e:
            logging.exception(f"Error during inference: {e}")
            return None


model_inference = ModelInference()


@app.route("/SEMInference", methods=["POST"])
@app.route("/openpi", methods=["POST"])
def model_infer():
    try:
        data = request.files
        required_keys = [
            "left_rgb",
            "middle_rgb",
            "right_rgb",
            "left_depth",
            "middle_depth",
            "right_depth",
            "joint_states",
            "instruction",
            "left_camera_intrinsic",
            "middle_camera_intrinsic",
            "right_camera_intrinsic",
            "left_T_world2cam",
            "middle_T_world2cam",
            "right_T_world2cam",
        ]
        for key in required_keys:
            if key not in data:
                return jsonify({"error": f"Missing key: {key}"}), 400
        logger.info("Received request for inference.")
        actions = model_inference.infer(data)
        if actions is None:
            return jsonify({"error": "Inference failed. Check server logs."}), 500
        # logger.info(f"[DEBUG] actions type={type(actions)}, sample={actions}")

        if isinstance(actions, np.ndarray):
            actions = actions.tolist()   # 转为 Python list
        elif isinstance(actions, (list, tuple)):
            actions = [a.tolist() if isinstance(a, np.ndarray) else a for a in actions]
        return Response(
            json.dumps(actions),
        )
    except Exception as e:
        logging.error(f"Error in /sem endpoint: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    server_port = int(os.environ.get("SEM_MODEL_PORT", "2000"))
    http_server = WSGIServer(("", server_port), app)
    http_server.serve_forever()
