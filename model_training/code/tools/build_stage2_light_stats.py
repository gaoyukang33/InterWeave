#!/usr/bin/env python3
"""Build immutable train-only modality statistics without loading geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os

import numpy as np
import torch
import pytorch3d.transforms as transforms

from models.hand_decoder import UPPER_ROTATION_CHANNELS
from models.stage2_light_normalizer import STATS_SCHEMA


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
        self.total += value.sum(dim=0)
        self.square += value.square().sum(dim=0)

    def finish(self, min_std: float):
        mean = self.total / self.count
        variance = (self.square / self.count - mean.square()).clamp_min(0)
        return mean.float(), variance.sqrt().clamp_min(min_std).float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--unified-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-std", type=float, default=1e-4)
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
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
            windows[item["sample_id"]] = item
    moments = {"upper": Moments(len(UPPER_ROTATION_CHANNELS)), "object": Moments(9), "hand": Moments(180)}
    records = frames = 0
    upper_index = torch.tensor(UPPER_ROTATION_CHANNELS)
    cached_group = None
    cached_hand = None
    for item in manifest["records"]:
        if item.get("split") != "train":
            continue
        sample_id = item["sample_id"]
        window = windows.get(sample_id)
        if window is None or window["group_id"] not in hand_groups:
            raise ValueError("missing train hand join: " + sample_id)
        record_path = item["path"]
        if not os.path.isabs(record_path):
            record_path = os.path.join(os.path.dirname(manifest_path), record_path)
        record = torch.load(record_path, map_location="cpu")
        target = torch.as_tensor(record["target_state"], dtype=torch.float32)
        ids = np.arange(window["start"], window["end"], window["step"], dtype=np.int64)
        group_id = window["group_id"]
        if group_id != cached_group:
            hand_path = hand_groups[group_id]
            if not os.path.isabs(hand_path):
                hand_path = os.path.join(unified_root, hand_path)
            cached_hand = np.load(hand_path, mmap_mode="r")
            cached_group = group_id
        hand_aa = torch.from_numpy(np.asarray(cached_hand[ids], dtype=np.float32).copy())
        hand_6d = transforms.matrix_to_rotation_6d(transforms.axis_angle_to_matrix(hand_aa.reshape(-1, 30, 3))).reshape(-1, 180)
        if target.shape[0] != hand_6d.shape[0]:
            raise ValueError("frame mismatch: " + sample_id)
        moments["upper"].update(target.index_select(-1, upper_index))
        moments["object"].update(target[..., 9:18])
        moments["hand"].update(hand_6d)
        records += 1
        frames += target.shape[0]
        if records % 1000 == 0:
            print(f"records={records} frames={frames}", flush=True)
    modalities = {}
    for name, accumulator in moments.items():
        mean, std = accumulator.finish(args.min_std)
        modalities[name] = {"mean": mean, "std": std}
    payload = {
        "schema": STATS_SCHEMA, "split": "train", "records": records, "frames": frames,
        "min_std": float(args.min_std), "modalities": modalities,
        "provenance": {"manifest_path": manifest_path, "manifest_sha256": sha256_file(manifest_path), "unified_root": unified_root},
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    temporary = output + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, output)
    print(f"saved={output} records={records} frames={frames}")


if __name__ == "__main__":
    main()
