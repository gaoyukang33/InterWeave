#!/usr/bin/env python3
"""Backfill deduplicated 90-D OMOMO SMPL-X hand pose assets."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, value)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def extract_one(task: Tuple[str, str, int, str]) -> Dict[str, Any]:
    group_id, source_path, expected_frames, output_text = task
    with np.load(Path(source_path) / "human.npz", allow_pickle=True) as data:
        poses = np.asarray(data["poses"], dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] < 156:
        raise ValueError(f"{group_id}: expected poses[T,>=156], got {poses.shape}")
    hand_pose = np.ascontiguousarray(poses[:, 66:156], dtype=np.float32)
    if hand_pose.shape != (expected_frames, 90):
        raise ValueError(
            f"{group_id}: hand pose {hand_pose.shape} != ({expected_frames}, 90)"
        )
    if not np.isfinite(hand_pose).all():
        raise ValueError(f"{group_id}: non-finite hand pose")
    output = Path(output_text)
    atomic_npy(output, hand_pose)
    return {
        "group_id": group_id,
        "relative_path": f"hand_pose/omomo/{group_id}.npy",
        "shape": list(hand_pose.shape),
        "dtype": str(hand_pose.dtype),
        "mean_abs": float(np.abs(hand_pose).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = read_jsonl(root / "manifest.jsonl")
    groups: Dict[str, Dict[str, Any]] = {}
    for row in manifest:
        if row.get("source") == "omomo_occ":
            groups.setdefault(row["group_id"], row)

    tasks = []
    existing = []
    for group_id in sorted(groups):
        row = groups[group_id]
        output = root / "hand_pose/omomo" / f"{group_id}.npy"
        if output.is_file() and not args.overwrite:
            array = np.load(output, mmap_mode="r")
            if array.shape != (int(row["num_frames"]), 90):
                raise ValueError(f"existing {output} has unexpected shape {array.shape}")
            existing.append(
                {
                    "group_id": group_id,
                    "relative_path": f"hand_pose/omomo/{group_id}.npy",
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "mean_abs": float(np.abs(array).mean()),
                }
            )
            continue
        tasks.append(
            (
                group_id,
                str(row["source_path"]),
                int(row["num_frames"]),
                str(output),
            )
        )

    results = list(existing)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(extract_one, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if number % 250 == 0 or number == len(tasks):
                print(f"extracted {number}/{len(tasks)}", flush=True)
    results.sort(key=lambda item: item["group_id"])
    index = {
        "schema_version": 1,
        "representation": "SMPL-X local axis-angle",
        "channel_order": "left hand 45D, right hand 45D",
        "pose_slice": "poses[:,66:156]",
        "groups": {item["group_id"]: item["relative_path"] for item in results},
    }
    atomic_json(root / "hand_pose/index.json", index)
    report = {
        "groups": len(results),
        "new_files": len(tasks),
        "existing_files": len(existing),
        "total_frames": int(sum(item["shape"][0] for item in results)),
        "shape_tail": [90],
        "dtype": "float32",
        "mean_abs_quantiles": {
            str(q): float(np.quantile([item["mean_abs"] for item in results], q))
            for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
        },
    }
    atomic_json(root / "hand_pose/report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
