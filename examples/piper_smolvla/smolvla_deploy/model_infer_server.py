#!/usr/bin/env python3

import json
import logging
import os
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flask import Flask, Response, jsonify, request
from gevent.pywsgi import WSGIServer


sys.path = [p for p in sys.path if "/.local/lib/python" not in p]

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lerobot.configs import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy


app = Flask(__name__)

logger = logging.getLogger("smolvla_model_infer_server")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)


def _coerce_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _sanitize_proxy_env() -> None:
    # httpx in some local setups rejects "socks://" while "socks5://" works.
    for key in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        value = os.environ.get(key)
        if value and value.startswith("socks://"):
            os.environ[key] = "socks5://" + value[len("socks://") :]


def _discover_default_model_dir() -> Path:
    outputs_dir = REPO_ROOT / "outputs" / "train"
    patterns = [
        "*/checkpoints/last/pretrained_model",
        "*/checkpoints/*/pretrained_model",
    ]
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(path for path in outputs_dir.glob(pattern) if (path / "config.json").exists())
    if not candidates:
        raise FileNotFoundError(
            "Could not find a pretrained_model directory under outputs/train. "
            "Set SMOLVLA_MODEL_DIR explicitly."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_text_field(field_name: str) -> str:
    if field_name in request.files:
        return request.files[field_name].read().decode("utf-8").strip()
    if field_name in request.form:
        return request.form[field_name].strip()
    raise KeyError(field_name)


def _load_np_file(field_name: str, dtype: np.dtype | None = None) -> np.ndarray:
    if field_name not in request.files:
        raise KeyError(field_name)
    value = np.load(BytesIO(request.files[field_name].read()))
    if dtype is not None:
        value = value.astype(dtype)
    return value


def _load_bgr_as_rgb_tensor(field_name: str) -> torch.Tensor:
    image = _load_np_file(field_name, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{field_name} must be an HxWx3 array, got {image.shape}")
    rgb = image[..., ::-1].copy()
    return torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255.0


def _load_joint_states(field_name: str) -> np.ndarray:
    joint_states = _load_np_file(field_name, dtype=np.float32)
    if joint_states.ndim == 2:
        if joint_states.shape[0] != 1:
            raise ValueError(f"{field_name} expected shape (1, N), got {joint_states.shape}")
        joint_states = joint_states[0]
    if joint_states.ndim != 1:
        raise ValueError(f"{field_name} expected 1D or (1, N), got {joint_states.shape}")
    return joint_states


@dataclass(frozen=True)
class ServerConfig:
    model_dir: Path
    port: int
    device: str
    active_arm: str
    action_representation: str
    return_dual_arm_actions: bool
    max_return_actions: int
    gripper_guard_joint_error: float
    wrist_observation_key: str
    main_camera_request_key: str = "middle_rgb"

    @property
    def wrist_request_key(self) -> str:
        if self.wrist_observation_key == "observation.images.left_wrist":
            return "left_rgb"
        if self.wrist_observation_key == "observation.images.right_wrist":
            return "right_rgb"
        raise ValueError(f"Unsupported wrist observation key: {self.wrist_observation_key}")


class SmolVLAInference:
    def __init__(self) -> None:
        _sanitize_proxy_env()
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        model_dir_env = os.environ.get("SMOLVLA_MODEL_DIR")
        model_dir = Path(model_dir_env).resolve() if model_dir_env else _discover_default_model_dir()
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

        preprocessor_config = _load_json(model_dir / "policy_preprocessor.json")
        rename_map = self._extract_rename_map(preprocessor_config)
        wrist_observation_key = self._infer_wrist_observation_key(rename_map)
        inferred_active_arm = "left" if wrist_observation_key.endswith("left_wrist") else "right"

        self.cfg = ServerConfig(
            model_dir=model_dir,
            port=int(os.environ.get("SMOLVLA_MODEL_PORT", os.environ.get("SEM_MODEL_PORT", "2000"))),
            device=os.environ.get(
                "SMOLVLA_DEVICE",
                "cuda" if torch.cuda.is_available() else "cpu",
            ),
            active_arm=os.environ.get("SMOLVLA_ACTIVE_ARM", inferred_active_arm),
            action_representation=os.environ.get("SMOLVLA_ACTION_REPRESENTATION", "joint_delta"),
            return_dual_arm_actions=_coerce_bool(os.environ.get("SMOLVLA_RETURN_DUAL_ARM_ACTIONS"), True),
            max_return_actions=int(os.environ.get("SMOLVLA_MAX_RETURN_ACTIONS", "10")),
            gripper_guard_joint_error=float(os.environ.get("SMOLVLA_GRIPPER_GUARD_JOINT_ERROR", "0")),
            wrist_observation_key=wrist_observation_key,
        )

        if self.cfg.active_arm not in {"left", "right"}:
            raise ValueError(f"SMOLVLA_ACTIVE_ARM must be left or right, got {self.cfg.active_arm}")
        if self.cfg.active_arm != inferred_active_arm:
            raise ValueError(
                "SMOLVLA_ACTIVE_ARM does not match the checkpoint camera mapping. "
                f"checkpoint expects {inferred_active_arm}, got {self.cfg.active_arm}"
            )
        if self.cfg.action_representation not in {"joint_delta", "absolute"}:
            raise ValueError(
                "SMOLVLA_ACTION_REPRESENTATION must be joint_delta or absolute, "
                f"got {self.cfg.action_representation}"
            )
        if self.cfg.max_return_actions <= 0:
            raise ValueError("SMOLVLA_MAX_RETURN_ACTIONS must be > 0")
        if self.cfg.gripper_guard_joint_error < 0:
            raise ValueError("SMOLVLA_GRIPPER_GUARD_JOINT_ERROR must be >= 0")

        policy_cfg = PreTrainedConfig.from_pretrained(self.cfg.model_dir)
        policy_cfg.device = self.cfg.device
        self.policy = SmolVLAPolicy.from_pretrained(self.cfg.model_dir, config=policy_cfg)
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg,
            str(self.cfg.model_dir),
            preprocessor_overrides={"device_processor": {"device": self.cfg.device}},
        )

        self.action_dim = int(policy_cfg.output_features["action"].shape[0])
        self.state_dim = self._infer_state_dim(model_dir)
        self.dataset_fps = self._infer_dataset_fps(model_dir)

        logger.info("Loaded SmolVLA model from %s", self.cfg.model_dir)
        logger.info(
            "Config: active_arm=%s wrist_request_key=%s state_dim=%s action_dim=%s "
            "action_representation=%s return_dual_arm_actions=%s max_return_actions=%s "
            "gripper_guard_joint_error=%s dataset_fps=%s device=%s",
            self.cfg.active_arm,
            self.cfg.wrist_request_key,
            self.state_dim,
            self.action_dim,
            self.cfg.action_representation,
            self.cfg.return_dual_arm_actions,
            self.cfg.max_return_actions,
            self.cfg.gripper_guard_joint_error,
            self.dataset_fps,
            self.cfg.device,
        )

    @staticmethod
    def _extract_rename_map(preprocessor_config: dict[str, Any]) -> dict[str, str]:
        for step in preprocessor_config.get("steps", []):
            if step.get("registry_name") == "rename_observations_processor":
                return dict(step.get("config", {}).get("rename_map", {}))
        return {}

    @staticmethod
    def _infer_wrist_observation_key(rename_map: dict[str, str]) -> str:
        for raw_key, mapped_key in rename_map.items():
            if mapped_key != "observation.images.camera2":
                continue
            if raw_key in {"observation.images.left_wrist", "observation.images.right_wrist"}:
                return raw_key
        raise ValueError(
            "Could not infer active wrist camera from policy_preprocessor.json. "
            "Expected observation.images.left_wrist or observation.images.right_wrist -> observation.images.camera2."
        )

    @staticmethod
    def _infer_state_dim(model_dir: Path) -> int:
        normalizer_path = model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"
        if normalizer_path.exists():
            try:
                from safetensors.torch import load_file

                state = load_file(str(normalizer_path))
                mean_key = "observation.state.mean"
                if mean_key in state:
                    return int(state[mean_key].shape[0])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to read state dim from normalizer: %s", exc)

        config_json = _load_json(model_dir / "config.json")
        shape = config_json.get("input_features", {}).get("observation.state", {}).get("shape", [])
        if shape:
            return int(shape[0])
        raise ValueError("Could not infer state dimension from checkpoint files.")

    @staticmethod
    def _infer_dataset_fps(model_dir: Path) -> int | None:
        train_config_path = model_dir / "train_config.json"
        if not train_config_path.exists():
            return None
        train_config = _load_json(train_config_path)
        dataset_root = train_config.get("dataset", {}).get("root")
        if not dataset_root:
            return None
        info_path = Path(dataset_root) / "meta" / "info.json"
        if not info_path.exists():
            return None
        return int(_load_json(info_path).get("fps", 0)) or None

    def _split_joint_states(self, joint_states: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        size = joint_states.shape[0]
        if size == self.action_dim * 2:
            return joint_states[: self.action_dim], joint_states[self.action_dim :]
        if size == self.action_dim:
            return joint_states, None
        if size == self.state_dim * 2:
            return joint_states[: self.state_dim], joint_states[self.state_dim :]
        if size == self.state_dim:
            return joint_states, None
        raise ValueError(
            "joint_states must have one or two arms, with either model state_dim "
            f"({self.state_dim}, {self.state_dim * 2}) or action_dim "
            f"({self.action_dim}, {self.action_dim * 2}) values; got {size}"
        )

    def _build_observation(self, task: str, left_state: np.ndarray, right_state: np.ndarray | None) -> dict[str, Any]:
        if self.cfg.active_arm == "left":
            active_state = left_state
        else:
            if right_state is None:
                raise ValueError("Right-arm inference requested, but joint_states only contains one arm.")
            active_state = right_state

        if active_state.shape[0] < self.state_dim:
            raise ValueError(
                f"Active arm state has {active_state.shape[0]} values, but model expects {self.state_dim}."
            )
        model_state = active_state[: self.state_dim]

        obs: dict[str, Any] = {
            "task": task,
            "observation.state": torch.from_numpy(model_state.astype(np.float32)),
            "observation.images.middle": _load_bgr_as_rgb_tensor(self.cfg.main_camera_request_key),
            self.cfg.wrist_observation_key: _load_bgr_as_rgb_tensor(self.cfg.wrist_request_key),
        }
        return obs

    def _to_absolute_actions(self, current_state: np.ndarray, chunk_actions: np.ndarray) -> np.ndarray:
        if self.cfg.action_representation == "absolute":
            return chunk_actions
        if current_state.shape[0] < self.action_dim:
            raise ValueError(
                "joint_delta action reconstruction requires current arm state to include "
                f"{self.action_dim} values, got {current_state.shape[0]}."
            )
        action_base = current_state[: self.action_dim]
        return action_base[None, :] + np.cumsum(chunk_actions, axis=0)

    def _state_for_action_output(self, state: np.ndarray, name: str) -> np.ndarray:
        if state.shape[0] < self.action_dim:
            raise ValueError(
                f"{name} state has {state.shape[0]} values, but dual-arm action output "
                f"requires {self.action_dim} values per arm."
            )
        return state[: self.action_dim]

    def _apply_gripper_guard(self, current_state: np.ndarray, active_absolute_actions: np.ndarray) -> np.ndarray:
        threshold = self.cfg.gripper_guard_joint_error
        if threshold <= 0 or self.action_dim < 7 or current_state.shape[0] < 7:
            return active_absolute_actions

        guarded_actions = active_absolute_actions.copy()
        arm_dim = min(6, self.action_dim - 1, current_state.shape[0] - 1)
        if arm_dim <= 0:
            return guarded_actions

        joint_errors = np.max(
            np.abs(guarded_actions[:, :arm_dim] - current_state[None, :arm_dim]),
            axis=1,
        )
        guard_mask = joint_errors > threshold
        if np.any(guard_mask):
            guarded_actions[guard_mask, 6] = current_state[6]
            logger.info(
                "Gripper guard held %s/%s steps at current value %.6f "
                "(max_joint_error=%s threshold=%.6f)",
                int(np.sum(guard_mask)),
                int(guarded_actions.shape[0]),
                float(current_state[6]),
                np.round(joint_errors, 6).tolist(),
                threshold,
            )
        return guarded_actions

    def _format_dual_arm_actions(
        self,
        active_absolute_actions: np.ndarray,
        left_state: np.ndarray,
        right_state: np.ndarray | None,
    ) -> np.ndarray:
        if not self.cfg.return_dual_arm_actions:
            return active_absolute_actions

        if right_state is None:
            raise ValueError(
                "return_dual_arm_actions=True requires joint_states to contain both arms."
            )

        steps = active_absolute_actions.shape[0]
        left_hold_state = self._state_for_action_output(left_state, "left")
        right_hold_state = self._state_for_action_output(right_state, "right")
        left_hold = np.repeat(left_hold_state[None, :], steps, axis=0)
        right_hold = np.repeat(right_hold_state[None, :], steps, axis=0)

        if self.cfg.active_arm == "left":
            return np.concatenate([active_absolute_actions, right_hold], axis=1)
        return np.concatenate([left_hold, active_absolute_actions], axis=1)

    def infer(self) -> list[list[float]]:
        task = _load_text_field("instruction")
        joint_states = _load_joint_states("joint_states")
        left_state, right_state = self._split_joint_states(joint_states)

        obs = self._build_observation(task, left_state, right_state)
        batch = self.preprocess(obs)

        self.policy.reset()
        with torch.no_grad():
            pred_chunk = self.policy.predict_action_chunk(batch)
            pred_chunk = self.postprocess(pred_chunk)

        action_chunk = pred_chunk[0].detach().cpu().numpy().astype(np.float32)
        if self.cfg.max_return_actions < action_chunk.shape[0]:
            action_chunk = action_chunk[: self.cfg.max_return_actions]

        current_active_state = left_state if self.cfg.active_arm == "left" else right_state
        assert current_active_state is not None
        absolute_actions = self._to_absolute_actions(current_active_state, action_chunk)
        absolute_actions = self._apply_gripper_guard(current_active_state, absolute_actions)
        formatted_actions = self._format_dual_arm_actions(absolute_actions, left_state, right_state)

        logger.info(
            "Inference ok: task=%r action_chunk_shape=%s first_action=%s",
            task,
            tuple(formatted_actions.shape),
            np.round(formatted_actions[0], 6).tolist(),
        )
        return formatted_actions.astype(float).tolist()


model_inference = SmolVLAInference()


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify(
        {
            "status": "ok",
            "model_dir": str(model_inference.cfg.model_dir),
            "active_arm": model_inference.cfg.active_arm,
            "action_representation": model_inference.cfg.action_representation,
            "return_dual_arm_actions": model_inference.cfg.return_dual_arm_actions,
            "max_return_actions": model_inference.cfg.max_return_actions,
            "gripper_guard_joint_error": model_inference.cfg.gripper_guard_joint_error,
            "state_dim": model_inference.state_dim,
            "action_dim": model_inference.action_dim,
            "dataset_fps": model_inference.dataset_fps,
        }
    )


@app.route("/SEMInference", methods=["POST"])
@app.route("/openpi", methods=["POST"])
def model_infer():
    try:
        required_keys = {
            "joint_states",
            "instruction",
            "middle_rgb",
            model_inference.cfg.wrist_request_key,
        }
        missing = sorted(key for key in required_keys if key not in request.files and key not in request.form)
        if missing:
            return jsonify({"error": f"Missing keys: {missing}"}), 400

        actions = model_inference.infer()
        return Response(json.dumps(actions), mimetype="application/json")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    server = WSGIServer(("", model_inference.cfg.port), app)
    logger.info("Serving SmolVLA inference on 0.0.0.0:%s", model_inference.cfg.port)
    server.serve_forever()
