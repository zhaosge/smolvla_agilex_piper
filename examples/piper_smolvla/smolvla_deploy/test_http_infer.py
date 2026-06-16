#!/usr/bin/env python3

import argparse
import io
import json
from pathlib import Path

import numpy as np
import requests
from lerobot.datasets import LeRobotDataset
from requests.exceptions import ConnectionError as RequestsConnectionError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post one local dataset sample to the SmolVLA HTTP server.")
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:2000/SEMInference",
        help="Inference server URL.",
    )
    parser.add_argument(
        "--dataset-root",
        default="/home/ccc/ros2_ws/src/SmolVLA/data/lerobot/cube_on_plate_20260611_071002_left_auto",
        help="Local LeRobot dataset root.",
    )
    parser.add_argument(
        "--repo-id",
        default="local/cube_on_plate_20260611_071002_left_auto",
        help="Dataset repo_id.",
    )
    parser.add_argument("--index", type=int, default=0, help="Dataset frame index.")
    parser.add_argument("--instruction", default="put the cube on the plate", help="Task text.")
    return parser.parse_args()


def encode_npy(array: np.ndarray) -> io.BytesIO:
    buff = io.BytesIO()
    np.save(buff, array)
    buff.seek(0)
    return buff


def main() -> None:
    args = parse_args()
    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=Path(args.dataset_root),
        video_backend="pyav",
    )
    sample = dataset[args.index]

    middle_rgb = (sample["observation.images.middle"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    wrist_rgb = (
        sample["observation.images.left_wrist"].permute(1, 2, 0).numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)

    # The ROS2 deploy node sends BGR arrays serialized by np.save.
    middle_bgr = middle_rgb[..., ::-1].copy()
    wrist_bgr = wrist_rgb[..., ::-1].copy()

    left_state = sample["observation.state"].numpy().astype(np.float32)
    right_state = np.zeros_like(left_state)
    joint_states = np.concatenate([left_state, right_state], axis=0)[None, :]

    try:
        response = requests.post(
            args.server_url,
            files={
                "instruction": ("instruction.txt", io.BytesIO(args.instruction.encode("utf-8")), "text/plain"),
                "joint_states": ("joint_states.npy", encode_npy(joint_states), "application/octet-stream"),
                "middle_rgb": ("middle_rgb.npy", encode_npy(middle_bgr), "application/octet-stream"),
                "left_rgb": ("left_rgb.npy", encode_npy(wrist_bgr), "application/octet-stream"),
            },
            timeout=30,
        )
    except RequestsConnectionError as exc:
        raise SystemExit(
            "Could not connect to the inference server.\n"
            f"Expected server URL: {args.server_url}\n"
            "Start the server in another terminal and keep it running:\n"
            "  bash examples/piper_smolvla/smolvla_deploy/run_model_infer_server.sh"
        ) from exc
    response.raise_for_status()
    actions = response.json()

    print("status:", response.status_code)
    print("num_steps:", len(actions))
    print("step_dim:", len(actions[0]) if actions else 0)
    if actions:
        print("first_action:", json.dumps([round(x, 6) for x in actions[0]], ensure_ascii=False))


if __name__ == "__main__":
    main()
