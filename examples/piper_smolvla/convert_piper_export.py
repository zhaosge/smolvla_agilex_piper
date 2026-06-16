#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lerobot.datasets import LeRobotDataset


ARM_DEFAULTS = {
    "left": {
        "state_key": "left_state",
        "action_key": "left_action",
        "wrist_camera_key": "left_wrist",
        "wrist_output_key": "observation.images.left_wrist",
    },
    "right": {
        "state_key": "right_state",
        "action_key": "right_action",
        "wrist_camera_key": "right_wrist",
        "wrist_output_key": "observation.images.right_wrist",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a normalized Piper Recorder export into a local LeRobot dataset."
    )
    parser.add_argument("--manifest", required=True, help="Path to the normalized export manifest JSON.")
    parser.add_argument("--output-root", required=True, help="Output directory for the LeRobot dataset.")
    parser.add_argument("--repo-id", default=None, help="LeRobot repo_id for the output dataset.")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="Active arm to export.")
    parser.add_argument("--fps", type=int, default=None, help="Override FPS from the manifest.")
    parser.add_argument(
        "--main-camera-source-key",
        default="middle",
        help="Camera key under frame['cameras'] used as the main fixed view.",
    )
    parser.add_argument(
        "--side-camera-source-key",
        default=None,
        help="Optional extra camera key under frame['cameras'] to keep as observation.images.side.",
    )
    parser.add_argument(
        "--state-source-key",
        default=None,
        help="Override the per-frame state key. Defaults to left_state/right_state from --arm.",
    )
    parser.add_argument(
        "--action-source-key",
        default=None,
        help="Override the per-frame action key. Defaults to left_action/right_action from --arm.",
    )
    parser.add_argument(
        "--wrist-camera-source-key",
        default=None,
        help="Override the per-frame wrist camera key. Defaults to left_wrist/right_wrist from --arm.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Only convert the first N episodes for a smoke test.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print inferred schema without writing.")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} line {line_number}: {exc}") from exc


def resolve_relative(base_dir: Path, maybe_relative: str) -> Path:
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_rgb_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def infer_features(
    manifest_dir: Path,
    first_episode: dict[str, Any],
    args: argparse.Namespace,
    state_key: str,
    action_key: str,
    wrist_camera_source_key: str,
    wrist_output_key: str,
) -> dict[str, dict[str, Any]]:
    first_frames_path = resolve_relative(manifest_dir, first_episode["frames_file"])
    first_frame = next(iter_jsonl(first_frames_path))

    state = np.asarray(first_frame[state_key], dtype=np.float32)
    action = np.asarray(first_frame[action_key], dtype=np.float32)
    cameras = first_frame["cameras"]

    main_image = load_rgb_image(resolve_relative(manifest_dir, cameras[args.main_camera_source_key]))
    wrist_image = load_rgb_image(resolve_relative(manifest_dir, cameras[wrist_camera_source_key]))

    features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": state.shape,
            "names": {"axes": [f"state_{idx}" for idx in range(state.shape[0])]},
        },
        "action": {
            "dtype": "float32",
            "shape": action.shape,
            "names": {"axes": [f"action_{idx}" for idx in range(action.shape[0])]},
        },
        "observation.images.middle": {
            "dtype": "video",
            "shape": main_image.shape,
            "names": ["height", "width", "channels"],
        },
        wrist_output_key: {
            "dtype": "video",
            "shape": wrist_image.shape,
            "names": ["height", "width", "channels"],
        },
        "is_episode_successful": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "source_episode_id": {
            "dtype": "string",
            "shape": (1,),
            "names": None,
        },
    }

    if args.side_camera_source_key:
        side_image = load_rgb_image(resolve_relative(manifest_dir, cameras[args.side_camera_source_key]))
        features["observation.images.side"] = {
            "dtype": "video",
            "shape": side_image.shape,
            "names": ["height", "width", "channels"],
        }

    return features


def build_frame(
    frame_record: dict[str, Any],
    manifest_dir: Path,
    episode_id: str,
    task: str,
    success: bool,
    state_key: str,
    action_key: str,
    wrist_camera_source_key: str,
    wrist_output_key: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cameras = frame_record["cameras"]
    out = {
        "task": frame_record.get("task", task),
        "observation.state": np.asarray(frame_record[state_key], dtype=np.float32),
        "action": np.asarray(frame_record[action_key], dtype=np.float32),
        "observation.images.middle": load_rgb_image(
            resolve_relative(manifest_dir, cameras[args.main_camera_source_key])
        ),
        wrist_output_key: load_rgb_image(resolve_relative(manifest_dir, cameras[wrist_camera_source_key])),
        "is_episode_successful": np.asarray([success], dtype=np.bool_),
        "source_episode_id": episode_id,
    }

    if args.side_camera_source_key:
        out["observation.images.side"] = load_rgb_image(
            resolve_relative(manifest_dir, cameras[args.side_camera_source_key])
        )

    return out


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest_dir = manifest_path.parent
    manifest = load_json(manifest_path)

    arm_defaults = ARM_DEFAULTS[args.arm]
    repo_id = args.repo_id or manifest.get("repo_id")
    if not repo_id:
        raise ValueError("repo_id must be provided either via --repo-id or the manifest.")

    fps = args.fps or manifest.get("fps")
    if not fps:
        raise ValueError("fps must be provided either via --fps or the manifest.")

    episodes: list[dict[str, Any]] = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("Manifest contains no episodes.")
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    state_key = args.state_source_key or arm_defaults["state_key"]
    action_key = args.action_source_key or arm_defaults["action_key"]
    wrist_camera_source_key = args.wrist_camera_source_key or arm_defaults["wrist_camera_key"]
    wrist_output_key = arm_defaults["wrist_output_key"]

    features = infer_features(
        manifest_dir=manifest_dir,
        first_episode=episodes[0],
        args=args,
        state_key=state_key,
        action_key=action_key,
        wrist_camera_source_key=wrist_camera_source_key,
        wrist_output_key=wrist_output_key,
    )

    print(f"repo_id: {repo_id}")
    print(f"output_root: {args.output_root}")
    print(f"fps: {fps}")
    print(f"episodes: {len(episodes)}")
    print(f"features: {list(features.keys())}")

    if args.dry_run:
        return

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=args.output_root,
        robot_type=manifest.get("robot_type", f"piper_{args.arm}_arm"),
        use_videos=True,
    )

    for episode_idx, episode in enumerate(episodes):
        episode_id = episode.get("episode_id", f"episode_{episode_idx:04d}")
        task = episode.get("task", manifest.get("default_task", "stack three plates"))
        success = bool(episode.get("success", True))
        frames_path = resolve_relative(manifest_dir, episode["frames_file"])

        print(f"[{episode_idx + 1}/{len(episodes)}] converting {episode_id} from {frames_path}")
        for frame_record in iter_jsonl(frames_path):
            dataset.add_frame(
                build_frame(
                    frame_record=frame_record,
                    manifest_dir=manifest_dir,
                    episode_id=episode_id,
                    task=task,
                    success=success,
                    state_key=state_key,
                    action_key=action_key,
                    wrist_camera_source_key=wrist_camera_source_key,
                    wrist_output_key=wrist_output_key,
                    args=args,
                )
            )
        dataset.save_episode(parallel_encoding=False)

    dataset.finalize()
    print(f"done: wrote {dataset.num_episodes} episodes to {args.output_root}")


if __name__ == "__main__":
    main()
