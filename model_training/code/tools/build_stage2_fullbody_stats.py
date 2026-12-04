#!/usr/bin/env python3
"""Build immutable train-only statistics for Stage2-FULLBODY corrections."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pytorch3d import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.fullbody_backbone import CORRECTION_DIMS, InterWeaveStage2Fullbody
from models.stage2_fullbody_normalizer import STATS_SCHEMA


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Moments:
    def __init__(self, dim: int) -> None:
        self.count = 0
        self.total = torch.zeros(dim, dtype=torch.float64)
        self.square = torch.zeros(dim, dtype=torch.float64)

    def update(self, value: torch.Tensor) -> None:
        value = value.reshape(-1, value.shape[-1]).double()
        self.count += value.shape[0]
        self.total += value.sum(0)
        self.square += value.square().sum(0)

    def finish(self, min_std: float):
        if self.count == 0:
            raise RuntimeError("cannot finish empty moments")
        mean = self.total / self.count
        variance = (self.square / self.count - mean.square()).clamp_min(0)
        return mean.float(), variance.sqrt().clamp_min(min_std).float()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--unified-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-std", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    manifest_path = os.path.realpath(args.manifest)
    unified_root = os.path.realpath(args.unified_root)
    output = os.path.realpath(args.output)
    if os.path.exists(output) and not args.allow_overwrite:
        raise FileExistsError(output)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(os.path.join(unified_root, "hand_pose", "index.json"), "r", encoding="utf-8") as handle:
        hand_groups = json.load(handle)["groups"]
    windows = {}
    with open(os.path.join(unified_root, "windows_train.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            windows[str(item["sample_id"])] = item

    moments = {name: Moments(dim) for name, dim in CORRECTION_DIMS.items()}
    records = frames = 0
    cached_group = None
    cached_hand = None
    for item in manifest["records"]:
        if item.get("split") != "train":
            continue
        sample_id = str(item["sample_id"])
        window = windows.get(sample_id)
        if window is None or window["group_id"] not in hand_groups:
            raise ValueError("missing train hand join: " + sample_id)
        record_path = str(item["path"])
        if not os.path.isabs(record_path):
            record_path = os.path.join(os.path.dirname(manifest_path), record_path)
        record = torch.load(record_path, map_location="cpu")
        stage1 = torch.as_tensor(record["stage1_state"], dtype=torch.float32)
        target = torch.as_tensor(record["target_state"], dtype=torch.float32)
        ids = np.arange(int(window["start"]), int(window["end"]), int(window["step"]), dtype=np.int64)
        group_id = window["group_id"]
        if group_id != cached_group:
            hand_path = str(hand_groups[group_id])
            if not os.path.isabs(hand_path):
                hand_path = os.path.join(unified_root, hand_path)
            cached_hand = np.load(hand_path, mmap_mode="r")
            cached_group = group_id
        hand_axis_angle = torch.from_numpy(np.asarray(cached_hand[ids], dtype=np.float32).copy())
        hand_rot6d = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(hand_axis_angle.reshape(-1, 30, 3))
        ).reshape(-1, 180)
        if stage1.shape != target.shape or target.shape[0] != hand_rot6d.shape[0]:
            raise ValueError("frame mismatch: " + sample_id)
        values = InterWeaveStage2Fullbody.clean_targets(
            stage1.unsqueeze(0), target.unsqueeze(0), hand_rot6d.unsqueeze(0)
        )
        if target.shape[0] <= 3:
            raise ValueError("fullbody statistics require at least four frames: " + sample_id)
        for name, value in values.items():
            trainable = value[:, 2:-1] if name == "object" else value[:, 2:]
            moments[name].update(trainable)
        records += 1
        frames += target.shape[0]
        if records % 1000 == 0:
            print(f"records={records} frames={frames}", flush=True)
        if args.max_records > 0 and records >= args.max_records:
            break
    modalities = {}
    for name, accumulator in moments.items():
        mean, std = accumulator.finish(args.min_std)
        modalities[name] = {"mean": mean, "std": std}
    payload = {
        "schema": STATS_SCHEMA, "split": "train", "records": records,
        "frames": frames,
        "training_frames": {name: accumulator.count for name, accumulator in moments.items()},
        "stats_mask": {
            "preserve_prefix_frames": 2,
            "exclude_final_object_frame": True,
        },
        "min_std": float(args.min_std), "modalities": modalities,
        "representation": {
            "root": "translation residual + relative SO(3) axis-angle",
            "lower": "relative SO(3) axis-angle + FK-post position residual",
            "upper": "relative SO(3) axis-angle + FK-post position residual",
            "object": "translation residual + relative SO(3) axis-angle",
            "hand": "absolute rotation 6D",
        },
        "provenance": {
            "manifest_path": manifest_path,
            "manifest_sha256": sha256_file(manifest_path),
            "unified_root": unified_root,
        },
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    temporary = output + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, output)
    print(f"saved={output} records={records} frames={frames}", flush=True)


if __name__ == "__main__":
    main()
