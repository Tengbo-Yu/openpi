#!/usr/bin/env python3
"""
Scan dataset samples to locate the episode and video file that triggers
an out-of-range frame index error during decoding.

Usage:
  python scripts/find_bad_video.py --config-name <your_config_name>
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import openpi.training.config as _config
import openpi.training.data_loader as _data_loader


def main(config_name: str, *, max_checks: int | None = None) -> int:
    """
    Iterate dataset items in-order to find the first failing sample.
    Prints the episode index and candidate video paths for quick inspection.
    """
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    # Build raw torch dataset without extra transforms to keep failures closer
    # to the underlying video decode path.
    dataset = _data_loader.create_torch_dataset(
        data_config=data_config,
        action_horizon=config.model.action_horizon,
        model_config=config.model,
    )

    repo_root = Path(data_config.repo_id)  # repo_id is a path-like root
    videos_root = repo_root / "videos" / "chunk-000"
    cameras = []
    if videos_root.exists():
        cameras = sorted([d.name for d in videos_root.iterdir() if d.is_dir()])

    total = len(dataset)
    limit = min(total, max_checks) if max_checks is not None else total
    print(f"Scanning {limit} / {total} samples...")

    for idx in range(limit):
        try:
            # Access a single sample; this will trigger decode for needed frames.
            _ = dataset[idx]
        except Exception as e:  # noqa: BLE001
            print("\nDetected failure while fetching sample:")
            print(f"- sample_index (episode_index): {idx}")
            print(f"- exception: {type(e).__name__}: {e}")

            # Print a short traceback snippet for context
            tb = "".join(traceback.format_exception_only(type(e), e)).strip()
            print(f"- exception_only: {tb}")

            # Heuristically list candidate video files for this episode across cameras
            candidate_paths = []
            if cameras:
                for cam in cameras:
                    candidate = videos_root / cam / f"episode_{idx:06d}.mp4"
                    exists = candidate.exists()
                    size = candidate.stat().st_size if exists else 0
                    candidate_paths.append((str(candidate), exists, size))

            if candidate_paths:
                print("- candidate_video_files:")
                for path_str, exists, size in candidate_paths:
                    status = "exists" if exists else "MISSING"
                    print(f"  * {path_str} [{status}, size={size}]")
            else:
                print("- candidate_video_files: <videos/chunk-000 not found>")

            return 1

        if (idx + 1) % 50 == 0:
            print(f"  ... {idx + 1} ok")

    print("Completed scan: no decode errors encountered.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True, help="Training config name for dataset creation")
    parser.add_argument("--max-checks", type=int, default=None, help="Limit number of samples to check")
    args = parser.parse_args()
    sys.exit(main(args["config-name"] if isinstance(args, dict) else args.config_name, max_checks=args.max_checks))


