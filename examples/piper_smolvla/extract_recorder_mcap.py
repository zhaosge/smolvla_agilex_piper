#!/usr/bin/env python3

import argparse
import json
import sys
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
except Exception as exc:  # pragma: no cover - environment-dependent import path
    raise SystemExit(
        "This script must run with the ROS2 Humble system Python.\n"
        "Example:\n"
        "  source /opt/ros/humble/setup.bash\n"
        "  /usr/bin/python3 examples/piper_smolvla/extract_recorder_mcap.py ...\n"
        f"Import error: {exc}"
    ) from exc


CAMERA_TOPICS = {
    "middle": "/observation/cameras/middle/color_image/image_raw",
    "left_wrist": "/observation/cameras/left/color_image/image_raw",
    "right_wrist": "/observation/cameras/right/color_image/image_raw",
}

JOINT_TOPICS = {
    "left": "/observation/robot_state/left/joint",
    "right": "/observation/robot_state/right/joint",
}

ACTION_TOPICS = {
    "left": "/action/robot_target/left/joint",
    "right": "/action/robot_target/right/joint",
}

EXPECTED_JOINT_ORDER = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]

FORMAT_TO_SUFFIX = {
    "jpeg": ".jpg",
    "jpg": ".jpg",
    "png": ".png",
}


@dataclass
class EpisodeIndex:
    camera_timestamps: dict[str, list[int]]
    camera_suffixes: dict[str, str]
    joint_samples: dict[str, list[tuple[int, list[float]]]]
    action_samples: dict[str, list[tuple[int, list[float]]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Recorder_app ROS2 MCAP episodes into the normalized Piper export format."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Episode directory or task directory containing episode_* subdirectories.",
    )
    parser.add_argument("--output-root", required=True, help="Output directory for the normalized export.")
    parser.add_argument("--repo-id", default=None, help="Manifest repo_id. Defaults to local/<output-root-name>.")
    parser.add_argument("--robot-type", default="piper_dual_arm", help="Manifest robot_type.")
    parser.add_argument("--fps", type=int, default=10, help="Target export FPS after downsampling.")
    parser.add_argument(
        "--anchor-camera",
        choices=sorted(CAMERA_TOPICS),
        default="middle",
        help="Camera stream used as the temporal anchor.",
    )
    parser.add_argument(
        "--action-mode",
        choices=["auto", "joint_ctrl", "joint_delta", "next_state"],
        default="auto",
        help=(
            "How to build per-frame actions. 'joint_ctrl' uses recorded control-target topics, "
            "'joint_delta' and 'next_state' synthesize actions from state, and 'auto' prefers "
            "recorded control-target topics when available."
        ),
    )
    parser.add_argument(
        "--sync-tolerance-ms",
        type=float,
        default=50.0,
        help="Maximum allowed timestamp mismatch for nearest-neighbor synchronization.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Only extract the first N episodes for a smoke test.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def iter_episode_dirs(input_root: Path) -> list[Path]:
    if (input_root / "metadata.yaml").is_file():
        return [input_root]

    episode_dirs = sorted(path for path in input_root.iterdir() if path.is_dir() and path.name.startswith("episode_"))
    if not episode_dirs:
        raise ValueError(f"No episode directories found under {input_root}")
    return episode_dirs


def make_reader(episode_dir: Path) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(episode_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    return reader


def normalize_image_suffix(fmt: str) -> str:
    normalized = fmt.lower().strip()
    if ";" in normalized:
        normalized = normalized.split(";", maxsplit=1)[0]
    if "/" in normalized:
        normalized = normalized.split("/", maxsplit=1)[-1]
    return FORMAT_TO_SUFFIX.get(normalized, ".jpg")


def reorder_joint_state(msg: Any) -> list[float]:
    if len(msg.position) != len(EXPECTED_JOINT_ORDER):
        raise ValueError(
            f"Expected {len(EXPECTED_JOINT_ORDER)} joint positions, got {len(msg.position)} from names={list(msg.name)}"
        )

    if list(msg.name) == EXPECTED_JOINT_ORDER or not msg.name:
        return [float(value) for value in msg.position]

    name_to_position = {name: float(value) for name, value in zip(msg.name, msg.position, strict=True)}
    missing = [name for name in EXPECTED_JOINT_ORDER if name not in name_to_position]
    if missing:
        raise ValueError(f"JointState missing expected joints: {missing}; available={list(msg.name)}")
    return [name_to_position[name] for name in EXPECTED_JOINT_ORDER]


def index_episode(episode_dir: Path) -> EpisodeIndex:
    reader = make_reader(episode_dir)
    topic_types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}

    camera_timestamps = {camera_name: [] for camera_name in CAMERA_TOPICS}
    camera_suffixes: dict[str, str] = {}
    joint_samples = {arm_name: [] for arm_name in JOINT_TOPICS}
    action_samples = {arm_name: [] for arm_name in ACTION_TOPICS}

    joint_message_cls = None
    camera_message_cls = None

    while reader.has_next():
        topic, data, stamp_ns = reader.read_next()

        camera_name = next((name for name, camera_topic in CAMERA_TOPICS.items() if camera_topic == topic), None)
        if camera_name is not None:
            camera_timestamps[camera_name].append(stamp_ns)
            if camera_name not in camera_suffixes:
                if camera_message_cls is None:
                    camera_message_cls = get_message(topic_types[topic])
                msg = deserialize_message(data, camera_message_cls)
                camera_suffixes[camera_name] = normalize_image_suffix(msg.format)
            continue

        arm_name = next((name for name, joint_topic in JOINT_TOPICS.items() if joint_topic == topic), None)
        if arm_name is not None:
            if joint_message_cls is None:
                joint_message_cls = get_message(topic_types[topic])
            msg = deserialize_message(data, joint_message_cls)
            joint_samples[arm_name].append((stamp_ns, reorder_joint_state(msg)))
            continue

        arm_name = next((name for name, action_topic in ACTION_TOPICS.items() if action_topic == topic), None)
        if arm_name is not None:
            if joint_message_cls is None:
                joint_message_cls = get_message(topic_types[topic])
            msg = deserialize_message(data, joint_message_cls)
            action_samples[arm_name].append((stamp_ns, reorder_joint_state(msg)))

    missing = []
    for camera_name, timestamps in camera_timestamps.items():
        if not timestamps:
            missing.append(CAMERA_TOPICS[camera_name])
    for arm_name, samples in joint_samples.items():
        if not samples:
            missing.append(JOINT_TOPICS[arm_name])
    if missing:
        raise ValueError(f"Missing required topics in {episode_dir}: {missing}")

    return EpisodeIndex(
        camera_timestamps=camera_timestamps,
        camera_suffixes=camera_suffixes,
        joint_samples=joint_samples,
        action_samples=action_samples,
    )


def downsample_timestamps(timestamps_ns: list[int], fps: int) -> list[int]:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    step_ns = int(round(1_000_000_000 / fps))
    selected = []
    next_min_stamp_ns = None
    for stamp_ns in timestamps_ns:
        if next_min_stamp_ns is None or stamp_ns >= next_min_stamp_ns:
            selected.append(stamp_ns)
            next_min_stamp_ns = stamp_ns + step_ns
    return selected


def nearest_index(sorted_timestamps: list[int], target_stamp_ns: int) -> tuple[int, int]:
    insertion_idx = bisect_left(sorted_timestamps, target_stamp_ns)
    candidate_indices = []
    if insertion_idx < len(sorted_timestamps):
        candidate_indices.append(insertion_idx)
    if insertion_idx > 0:
        candidate_indices.append(insertion_idx - 1)
    if not candidate_indices:
        raise ValueError("Cannot synchronize against an empty timestamp list.")

    best_idx = min(candidate_indices, key=lambda idx: abs(sorted_timestamps[idx] - target_stamp_ns))
    return best_idx, abs(sorted_timestamps[best_idx] - target_stamp_ns)


def synchronize_records(index: EpisodeIndex, args: argparse.Namespace) -> list[dict[str, Any]]:
    anchor_timestamps = downsample_timestamps(index.camera_timestamps[args.anchor_camera], args.fps)
    tolerance_ns = int(args.sync_tolerance_ms * 1_000_000)

    joint_timestamps = {
        arm_name: [stamp_ns for stamp_ns, _ in samples]
        for arm_name, samples in index.joint_samples.items()
    }
    action_timestamps = {
        arm_name: [stamp_ns for stamp_ns, _ in samples]
        for arm_name, samples in index.action_samples.items()
        if samples
    }

    records = []
    skipped = 0

    for anchor_stamp_ns in anchor_timestamps:
        record = {
            "anchor_stamp_ns": anchor_stamp_ns,
            "camera_stamps": {},
            "left_state": None,
            "right_state": None,
            "left_ctrl_action": None,
            "right_ctrl_action": None,
        }

        valid = True
        for camera_name, timestamps in index.camera_timestamps.items():
            nearest_idx, error_ns = nearest_index(timestamps, anchor_stamp_ns)
            if error_ns > tolerance_ns:
                valid = False
                break
            record["camera_stamps"][camera_name] = timestamps[nearest_idx]

        if not valid:
            skipped += 1
            continue

        for arm_name, samples in index.joint_samples.items():
            timestamps = joint_timestamps[arm_name]
            nearest_idx, error_ns = nearest_index(timestamps, anchor_stamp_ns)
            if error_ns > tolerance_ns:
                valid = False
                break
            record[f"{arm_name}_state"] = samples[nearest_idx][1]

        if not valid:
            skipped += 1
            continue

        for arm_name, samples in index.action_samples.items():
            if not samples:
                continue
            timestamps = action_timestamps[arm_name]
            nearest_idx, error_ns = nearest_index(timestamps, anchor_stamp_ns)
            if error_ns <= tolerance_ns:
                record[f"{arm_name}_ctrl_action"] = samples[nearest_idx][1]

        if valid:
            records.append(record)
        else:
            skipped += 1

    if len(records) < 2:
        raise ValueError(
            f"Need at least 2 synchronized frames after downsampling, got {len(records)} from {len(anchor_timestamps)}"
        )

    if skipped:
        print(f"  skipped {skipped} anchor frames due to synchronization tolerance", file=sys.stderr)

    return records


def has_recorded_control_actions(index: EpisodeIndex) -> bool:
    return all(len(index.action_samples[arm_name]) > 0 for arm_name in ACTION_TOPICS)


def resolve_action_mode(index: EpisodeIndex, requested_action_mode: str) -> str:
    if requested_action_mode == "auto":
        return "joint_ctrl" if has_recorded_control_actions(index) else "joint_delta"

    if requested_action_mode == "joint_ctrl" and not has_recorded_control_actions(index):
        missing_topics = [topic for arm_name, topic in ACTION_TOPICS.items() if not index.action_samples[arm_name]]
        raise ValueError(
            "Requested --action-mode=joint_ctrl, but the MCAP episode does not contain recorded control-target "
            f"topics for all arms. Missing topics: {missing_topics}"
        )

    return requested_action_mode


def add_control_actions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched = []
    skipped = 0

    for record in records:
        if any(record.get(f"{arm_name}_ctrl_action") is None for arm_name in ACTION_TOPICS):
            skipped += 1
            continue

        frame = {
            "anchor_stamp_ns": record["anchor_stamp_ns"],
            "camera_stamps": record["camera_stamps"],
            "left_state": record["left_state"],
            "right_state": record["right_state"],
        }
        for arm_name in ACTION_TOPICS:
            frame[f"{arm_name}_action"] = [float(value) for value in record[f"{arm_name}_ctrl_action"]]
        enriched.append(frame)

    if skipped:
        print(f"  skipped {skipped} synchronized frames due to missing control-action samples", file=sys.stderr)
    if not enriched:
        raise ValueError("No synchronized frames contained recorded control-action samples.")

    return enriched


def add_synthesized_actions(records: list[dict[str, Any]], action_mode: str) -> list[dict[str, Any]]:
    enriched = []
    for current_record, next_record in zip(records, records[1:]):
        frame = {
            "anchor_stamp_ns": current_record["anchor_stamp_ns"],
            "camera_stamps": current_record["camera_stamps"],
            "left_state": current_record["left_state"],
            "right_state": current_record["right_state"],
        }
        for arm_name in JOINT_TOPICS:
            current_state = current_record[f"{arm_name}_state"]
            next_state = next_record[f"{arm_name}_state"]
            if action_mode == "joint_delta":
                frame[f"{arm_name}_action"] = [
                    float(next_value - current_value)
                    for current_value, next_value in zip(current_state, next_state, strict=True)
                ]
            else:
                frame[f"{arm_name}_action"] = [float(value) for value in next_state]
        enriched.append(frame)
    return enriched


def collect_selected_image_jobs(
    episode_output_dir: Path, records: list[dict[str, Any]], camera_suffixes: dict[str, str]
) -> dict[str, dict[int, list[Path]]]:
    jobs_by_topic: dict[str, dict[int, list[Path]]] = {topic: {} for topic in CAMERA_TOPICS.values()}
    for frame_idx, record in enumerate(records):
        for camera_name, stamp_ns in record["camera_stamps"].items():
            suffix = camera_suffixes[camera_name]
            relative_path = Path("episodes") / episode_output_dir.name / "images" / camera_name / f"{frame_idx:06d}{suffix}"
            output_path = episode_output_dir.parent.parent / relative_path
            record.setdefault("cameras", {})[camera_name] = relative_path.as_posix()
            jobs_by_topic[CAMERA_TOPICS[camera_name]].setdefault(stamp_ns, []).append(output_path)
    return jobs_by_topic


def write_selected_images(episode_dir: Path, jobs_by_topic: dict[str, dict[int, list[Path]]]) -> None:
    reader = make_reader(episode_dir)
    topic_types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    camera_message_classes = {
        topic: get_message(topic_types[topic]) for topic in jobs_by_topic if jobs_by_topic[topic]
    }

    while reader.has_next():
        topic, data, stamp_ns = reader.read_next()
        stamp_jobs = jobs_by_topic.get(topic)
        if not stamp_jobs or stamp_ns not in stamp_jobs:
            continue
        msg = deserialize_message(data, camera_message_classes[topic])
        for output_path in stamp_jobs.pop(stamp_ns):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(bytes(msg.data))


def summarize_joint_motion(joint_samples: list[tuple[int, list[float]]]) -> float:
    total = 0.0
    for (_, current_state), (_, next_state) in zip(joint_samples, joint_samples[1:]):
        total += sum(abs(next_value - current_value) for current_value, next_value in zip(current_state, next_state))
    return total


def episode_task(meta: dict[str, Any]) -> str:
    for key in ["instruction", "task", "task_name"]:
        value = meta.get(key)
        if value:
            return str(value)
    return "robot manipulation"


def export_episode(
    episode_dir: Path,
    output_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    meta_path = episode_dir / "episode_meta.json"
    meta = load_json(meta_path) if meta_path.is_file() else {}

    print(f"Indexing {episode_dir.name}")
    index = index_episode(episode_dir)
    records = synchronize_records(index, args)
    resolved_action_mode = resolve_action_mode(index, args.action_mode)
    if resolved_action_mode == "joint_ctrl":
        records = add_control_actions(records)
    else:
        records = add_synthesized_actions(records, resolved_action_mode)

    left_motion = summarize_joint_motion(index.joint_samples["left"])
    right_motion = summarize_joint_motion(index.joint_samples["right"])
    active_arm = "left" if left_motion >= right_motion else "right"

    episode_output_dir = output_root / "episodes" / episode_dir.name
    jobs_by_topic = collect_selected_image_jobs(episode_output_dir, records, index.camera_suffixes)
    write_selected_images(episode_dir, jobs_by_topic)

    frames_path = episode_output_dir / "frames.jsonl"
    frames_path.parent.mkdir(parents=True, exist_ok=True)
    task = episode_task(meta)
    success = bool(meta.get("success", True))

    with frames_path.open("w", encoding="utf-8") as handle:
        for frame in records:
            json.dump(
                {
                    "task": task,
                    "timestamp_ns": frame["anchor_stamp_ns"],
                    "left_state": frame["left_state"],
                    "right_state": frame["right_state"],
                    "left_action": frame["left_action"],
                    "right_action": frame["right_action"],
                    "cameras": frame["cameras"],
                },
                handle,
                ensure_ascii=False,
            )
            handle.write("\n")

    source_anchor_count = len(index.camera_timestamps[args.anchor_camera])
    print(
        f"  kept {len(records)} frames at {args.fps} FPS from {source_anchor_count} {args.anchor_camera} frames; "
        f"action_mode={resolved_action_mode}; active_arm={active_arm}; "
        f"left_motion={left_motion:.4f}; right_motion={right_motion:.4f}"
    )

    return {
        "episode_id": episode_dir.name,
        "task": task,
        "success": success,
        "frames_file": frames_path.relative_to(output_root).as_posix(),
        "metadata": {
            "user_name": meta.get("user_name"),
            "task_name": meta.get("task_name"),
            "instruction": meta.get("instruction"),
            "source_episode_dir": str(episode_dir),
            "requested_action_mode": args.action_mode,
            "resolved_action_mode": resolved_action_mode,
            "anchor_camera": args.anchor_camera,
            "has_recorded_control_actions": has_recorded_control_actions(index),
            "active_arm_by_motion": active_arm,
            "left_motion": left_motion,
            "right_motion": right_motion,
            "num_exported_frames": len(records),
        },
    }


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()

    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"Output root is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    episode_dirs = iter_episode_dirs(input_root)
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[: args.max_episodes]

    manifest_repo_id = args.repo_id or f"local/{output_root.name}"
    manifest = {
        "repo_id": manifest_repo_id,
        "robot_type": args.robot_type,
        "fps": args.fps,
        "source_format": "recorder_ros2_mcap",
        "action_mode": args.action_mode,
        "anchor_camera": args.anchor_camera,
        "episodes": [],
    }

    for episode_dir in episode_dirs:
        manifest["episodes"].append(export_episode(episode_dir, output_root, args))

    dump_json(output_root / "manifest.json", manifest)
    print(f"Wrote normalized export to {output_root}")
    print(f"Manifest: {output_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
