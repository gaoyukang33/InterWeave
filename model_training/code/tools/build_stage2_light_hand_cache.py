#!/usr/bin/env python3
"""Build a portable, sharded hand-target sidecar for Stage2-LIGHT rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SCHEMA = "interweave_stage2_light_hand_cache_v1"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--unified-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-size", type=int, default=1024)
    args = parser.parse_args()
    manifest_path = os.path.realpath(args.manifest)
    unified_root = os.path.realpath(args.unified_root)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"hand cache output is non-empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        source = json.load(handle)
    windows = {}
    for split in ("train", "val"):
        with open(os.path.join(unified_root, f"windows_{split}.jsonl"), "r", encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                item["split"] = split
                windows[item["sample_id"]] = item
    with open(os.path.join(unified_root, "hand_pose", "index.json"), "r", encoding="utf-8") as handle:
        hand_groups = json.load(handle)["groups"]

    cache = {"ids": [], "hand": [], "betas": [], "gender": [], "valid": [], "confidence": []}
    shard_entries = []
    sample_index = {}
    cached_group = cached_hand = cached_sequence_path = cached_sequence = None

    def flush() -> None:
        if not cache["ids"]:
            return
        shard_id = len(shard_entries)
        filename = f"hand_cache_{shard_id:04d}.npz"
        path = output / filename
        temporary = output / f".{filename}.tmp.npz"
        np.savez(
            temporary,
            sample_id=np.asarray(cache["ids"]),
            hand_axis_angle=np.stack(cache["hand"]).astype(np.float16),
            betas=np.stack(cache["betas"]).astype(np.float32),
            gender=np.asarray(cache["gender"], dtype=np.uint8),
            contact_valid=np.stack(cache["valid"]).astype(bool),
            contact_confidence=np.stack(cache["confidence"]).astype(np.float16),
        )
        os.replace(temporary, path)
        os.chmod(path, 0o644)
        for row, sample_id in enumerate(cache["ids"]):
            sample_index[sample_id] = [shard_id, row]
        shard_entries.append({"path": filename, "sha256": sha256_file(str(path)), "records": len(cache["ids"])})
        print(f"shard={shard_id} total_records={len(sample_index)}", flush=True)
        for value in cache.values():
            value.clear()

    for record in source["records"]:
        sample_id = str(record["sample_id"])
        window = windows.get(sample_id)
        if window is None or window["split"] != record["split"]:
            raise ValueError("rollout/Unified join mismatch: " + sample_id)
        group = window["group_id"]
        if group not in hand_groups:
            raise ValueError("missing real hand target: " + sample_id)
        if group != cached_group:
            hand_path = hand_groups[group]
            if not os.path.isabs(hand_path):
                hand_path = os.path.join(unified_root, hand_path)
            cached_hand = np.load(hand_path, mmap_mode="r")
            cached_group = group
        sequence_path = os.path.join(unified_root, window["sequence_path"])
        if sequence_path != cached_sequence_path:
            if cached_sequence is not None:
                cached_sequence.close()
            cached_sequence = np.load(sequence_path, allow_pickle=True)
            cached_sequence_path = sequence_path
        ids = np.arange(window["start"], window["end"], window["step"], dtype=np.int64)
        if len(ids) != int(record["num_frames"]):
            raise ValueError("frame count mismatch: " + sample_id)
        hand = np.asarray(cached_hand[ids], dtype=np.float32)
        valid = np.asarray(cached_sequence["contact_valid_mask"][ids], dtype=bool) if "contact_valid_mask" in cached_sequence.files else np.ones((len(ids), 4), dtype=bool)
        confidence = np.asarray(cached_sequence["contact_confidence"][ids], dtype=np.float32) if "contact_confidence" in cached_sequence.files else valid.astype(np.float32)
        gender = str(np.asarray(cached_sequence["gender"]).item()).lower()
        if gender not in {"male", "female"}:
            raise ValueError("unsupported gender: " + gender)
        cache["ids"].append(sample_id)
        cache["hand"].append(hand)
        cache["betas"].append(np.asarray(cached_sequence["betas"], dtype=np.float32))
        cache["gender"].append(0 if gender == "male" else 1)
        cache["valid"].append(valid)
        cache["confidence"].append(confidence)
        if len(cache["ids"]) >= args.shard_size:
            flush()
    flush()
    if cached_sequence is not None:
        cached_sequence.close()
    manifest = {
        "schema": SCHEMA,
        "source_manifest": manifest_path,
        "source_manifest_sha256": sha256_file(manifest_path),
        "records": len(sample_index),
        "frames_per_record": 16,
        "hand_representation": "smplx_local_axis_angle_left45_right45",
        "storage_dtype": "float16",
        "gender_encoding": {"0": "male", "1": "female"},
        "shards": shard_entries,
        "sample_index": sample_index,
    }
    manifest_path_out = output / "hand_cache_manifest.json"
    temporary = output / ".hand_cache_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, manifest_path_out)
    os.chmod(manifest_path_out, 0o644)
    print(f"COMPLETE records={len(sample_index)} manifest={manifest_path_out}", flush=True)


if __name__ == "__main__":
    main()
