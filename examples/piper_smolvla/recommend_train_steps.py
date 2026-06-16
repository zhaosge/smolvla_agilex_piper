#!/usr/bin/env python3

import argparse
import math
from pathlib import Path

from lerobot.datasets import LeRobotDatasetMetadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate SmolVLA training step counts from a local LeRobot dataset."
    )
    parser.add_argument("--dataset-root", required=True, help="Local LeRobot dataset root.")
    parser.add_argument("--dataset-repo-id", required=True, help="Dataset repo_id stored in metadata.")
    parser.add_argument("--batch-size", type=int, required=True, help="Per-GPU training batch size.")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs used for training.")
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=[5, 8, 10],
        help="Epoch counts to convert into training steps.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"Local dataset metadata not found at {info_path}. "
            "Run the converter first and make sure the dataset finalized successfully."
        )

    meta = LeRobotDatasetMetadata(repo_id=args.dataset_repo_id, root=dataset_root)
    total_frames = meta.total_frames
    total_episodes = meta.total_episodes
    fps = meta.fps
    steps_per_epoch = math.ceil(total_frames / (args.batch_size * args.num_gpus))

    print(f"dataset_root      : {args.dataset_root}")
    print(f"dataset_repo_id   : {args.dataset_repo_id}")
    print(f"episodes          : {total_episodes}")
    print(f"frames            : {total_frames}")
    print(f"fps               : {fps}")
    print(f"batch_size/gpu    : {args.batch_size}")
    print(f"num_gpus          : {args.num_gpus}")
    print(f"steps_per_epoch   : {steps_per_epoch}")
    print("")

    for epochs in args.epochs:
        steps = epochs * steps_per_epoch
        save_freq = max(100, steps // 10)
        log_freq = max(20, steps // 100)
        print(f"{epochs:>2} epochs -> steps={steps}, save_freq={save_freq}, log_freq={log_freq}")


if __name__ == "__main__":
    main()
