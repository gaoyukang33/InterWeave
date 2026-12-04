#!/usr/bin/env python3
"""Audit the unified InterWeave Stage-1 dataset without modifying it."""

from __future__ import annotations

import argparse
import json
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


EXPECTED_FIELDS = {
    "joints": ("T", 28, 3),
    "global_orient": ("T", 3),
    "body_pose": ("T", 63),
    "global_rot6d": ("T", 22, 6),
    "transl": ("T", 3),
    "betas": (16,),
    "rest_human_offsets": (24, 3),
    "object_trans": ("T", 3),
    "object_rotmat": ("T", 3, 3),
    "contact_label": ("T", 4),
    "valid_frames": ("T",),
}
SMPLX_NEUTRAL_ROOT_OFFSET = np.asarray(
    [0.0031232605688273907, -0.3514074683189392, 0.012036550790071487],
    dtype=np.float32,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_shape(spec: Tuple[Any, ...], frames: int) -> Tuple[int, ...]:
    return tuple(frames if value == "T" else int(value) for value in spec)


def audit_sequence(args: Tuple[Path, Dict[str, Any]]) -> List[str]:
    root, item = args
    errors: List[str] = []
    path = root / item["relative_path"]
    sequence_id = item["sequence_id"]
    if not path.is_file():
        return [f"{sequence_id}: missing {path}"]
    try:
        with np.load(path, allow_pickle=True) as data:
            keys = set(data.files)
            missing = set(EXPECTED_FIELDS) - keys
            if missing:
                errors.append(f"{sequence_id}: missing fields {sorted(missing)}")
                return errors
            frames = int(item["num_frames"])
            for key, spec in EXPECTED_FIELDS.items():
                value = np.asarray(data[key])
                shape = expected_shape(spec, frames)
                if value.shape != shape:
                    errors.append(f"{sequence_id}: {key} shape {value.shape} != {shape}")
                if key == "valid_frames":
                    if value.dtype != np.bool_:
                        errors.append(f"{sequence_id}: valid_frames dtype {value.dtype} != bool")
                elif value.dtype.kind in "fc" and not np.isfinite(value).all():
                    errors.append(f"{sequence_id}: {key} contains NaN/Inf")
            if bool(item["has_object"]):
                rotation = np.asarray(data["object_rotmat"], dtype=np.float64)
                eye = np.eye(3, dtype=np.float64)
                orth_error = float(np.max(np.abs(rotation @ rotation.transpose(0, 2, 1) - eye)))
                det_error = float(np.max(np.abs(np.linalg.det(rotation) - 1.0)))
                if orth_error > 2e-4 or det_error > 2e-4:
                    errors.append(
                        f"{sequence_id}: object rotation invalid "
                        f"(orth={orth_error:.3g}, det={det_error:.3g})"
                    )
            else:
                if np.asarray(data["object_trans"]).any() or np.asarray(data["object_rotmat"]).any():
                    errors.append(f"{sequence_id}: no-object sequence has nonzero object arrays")
            if item["source"] == "lingo":
                root_offset = (
                    np.asarray(data["joints"][:, 0], dtype=np.float32)
                    - np.asarray(data["transl"], dtype=np.float32)
                )
                max_error = float(np.max(np.abs(root_offset - SMPLX_NEUTRAL_ROOT_OFFSET)))
                if max_error > 2e-5:
                    errors.append(
                        f"{sequence_id}: LINGO SMPL-X trans/root mismatch "
                        f"(max error={max_error:.3g})"
                    )
    except Exception as exc:  # noqa: BLE001 - audit should aggregate corrupt files
        errors.append(f"{sequence_id}: failed to read ({exc})")
    return errors


def flatten(values: Iterable[List[str]]) -> List[str]:
    return [item for group in values for item in group]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    root = args.root.resolve()

    errors: List[str] = []
    schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))
    manifest = load_jsonl(root / "manifest.jsonl")
    train = load_jsonl(root / "windows_train.jsonl")
    val = load_jsonl(root / "windows_val.jsonl")
    windows = train + val

    bps_index_path = root / "bps/index.json"
    if not bps_index_path.is_file():
        errors.append("missing bps/index.json")
    else:
        bps_index = json.loads(bps_index_path.read_text(encoding="utf-8"))
        for split in ("train", "val"):
            window_path = root / f"windows_{split}.jsonl"
            expected = bps_index.get("window_files", {}).get(split, {}).get("sha256")
            actual = sha256(window_path)
            if expected != actual:
                errors.append(
                    f"BPS {split} window hash mismatch: expected={expected}, actual={actual}"
                )
            bps_path = root / f"bps/{split}.npy"
            if not bps_path.is_file():
                errors.append(f"missing {bps_path}")
            else:
                bps = np.load(bps_path, mmap_mode="r")
                expected_rows = len(train) if split == "train" else len(val)
                if bps.shape != (expected_rows, 1024, 3):
                    errors.append(
                        f"BPS {split} shape {bps.shape} != ({expected_rows}, 1024, 3)"
                    )

    sequence_bps_index_path = root / "bps/sequence_index.json"
    if sequence_bps_index_path.is_file():
        sequence_bps_index = json.loads(
            sequence_bps_index_path.read_text(encoding="utf-8")
        )
        if not bool(sequence_bps_index.get("complete", False)):
            errors.append("full-sequence BPS store is incomplete")
        expected_manifest_hash = sequence_bps_index.get("manifest_sha256")
        actual_manifest_hash = sha256(root / "manifest.jsonl")
        if expected_manifest_hash != actual_manifest_hash:
            errors.append(
                "full-sequence BPS manifest hash mismatch: "
                f"expected={expected_manifest_hash}, actual={actual_manifest_hash}"
            )
        data_contract = sequence_bps_index.get("data", {})
        data_path = root / str(data_contract.get("relative_path", ""))
        if not data_path.is_file():
            errors.append(f"missing full-sequence BPS data: {data_path}")
        else:
            sequence_bps = np.load(data_path, mmap_mode="r")
            expected_shape = tuple(data_contract.get("shape", ()))
            if sequence_bps.shape != expected_shape or sequence_bps.dtype != np.float32:
                errors.append(
                    "full-sequence BPS shape/dtype mismatch: "
                    f"{sequence_bps.shape}/{sequence_bps.dtype} != "
                    f"{expected_shape}/float32"
                )
        entries = sequence_bps_index.get("sequences", {})
        object_manifest = [item for item in manifest if bool(item["has_object"])]
        expected_paths = {str(item["relative_path"]) for item in object_manifest}
        if set(entries) != expected_paths:
            errors.append(
                "full-sequence BPS sequence inventory mismatch: "
                f"{len(entries)} != {len(expected_paths)}"
            )
        for item in object_manifest:
            entry = entries.get(str(item["relative_path"]))
            if entry is not None and int(entry.get("length", -1)) != int(item["num_frames"]):
                errors.append(
                    f"{item['sequence_id']}: full-sequence BPS length mismatch"
                )
        done_contract = sequence_bps_index.get("done", {})
        done_path = root / str(done_contract.get("relative_path", ""))
        if not done_path.is_file():
            errors.append(f"missing full-sequence BPS completion map: {done_path}")
        else:
            done = np.load(done_path, mmap_mode="r")
            if done.shape != tuple(done_contract.get("shape", ())) or done.dtype != np.bool_:
                errors.append("full-sequence BPS completion map shape/dtype mismatch")
            elif not bool(done.all()):
                errors.append(
                    f"full-sequence BPS has {int((~done).sum())} incomplete sequences"
                )

    sequence_ids = [item["sequence_id"] for item in manifest]
    if len(sequence_ids) != len(set(sequence_ids)):
        errors.append("duplicate sequence_id in manifest")
    by_sequence = {item["sequence_id"]: item for item in manifest}

    train_groups = {item["group_id"] for item in train}
    val_groups = {item["group_id"] for item in val}
    overlap = train_groups & val_groups
    if overlap:
        errors.append(f"train/val group leakage: {len(overlap)} groups")

    sample_ids = [item["sample_id"] for item in windows]
    if len(sample_ids) != len(set(sample_ids)):
        errors.append("duplicate sample_id in windows")
    for item in windows:
        sequence = by_sequence.get(item["sequence_id"])
        if sequence is None:
            errors.append(f"window {item['sample_id']}: unknown sequence")
            continue
        if item["end"] - item["start"] != 48 or item["step"] != 3:
            errors.append(f"window {item['sample_id']}: invalid temporal contract")
        if item["start"] < 0 or item["end"] > sequence["num_frames"]:
            errors.append(f"window {item['sample_id']}: out of bounds")
        if item["group_id"] != sequence["group_id"]:
            errors.append(f"window {item['sample_id']}: group mismatch")

    omomo_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in manifest:
        if item["source"] == "omomo_occ":
            omomo_groups[item["group_id"]].append(item)
    for group_id, items in omomo_groups.items():
        scenes = [item["scene_id"] for item in items]
        if len(items) > 4:
            errors.append(f"OMOMO {group_id}: {len(items)} candidates > 4")
        if len(scenes) != len(set(scenes)):
            errors.append(f"OMOMO {group_id}: repeated scene among candidates")

    scene_index = json.loads((root / "scenes/index.json").read_text(encoding="utf-8"))
    expected_grid = tuple(schema["scene_grid"]["shape"])
    for scene_id, scene in scene_index.items():
        path = root / scene["relative_path"]
        if not path.is_file():
            errors.append(f"scene {scene_id}: missing occupancy")
            continue
        occupancy = np.load(path, mmap_mode="r")
        if occupancy.shape != expected_grid or occupancy.dtype != np.bool_:
            errors.append(
                f"scene {scene_id}: occupancy {occupancy.shape}/{occupancy.dtype}, "
                f"expected {expected_grid}/bool"
            )

    object_index = json.loads((root / "objects/index.json").read_text(encoding="utf-8"))
    for object_name, relative_path in object_index.items():
        path = root / relative_path
        if not path.is_file():
            errors.append(f"object {object_name}: missing asset")
            continue
        with np.load(path) as data:
            if data["surface_points_1024"].shape != (1024, 3):
                errors.append(f"object {object_name}: invalid surface_points_1024")
            if data["fps_points_100"].shape != (100, 3):
                errors.append(f"object {object_name}: invalid fps_points_100")

    text_features = np.load(root / "text_features.npy", mmap_mode="r")
    text_to_index = json.loads((root / "text_to_index.json").read_text(encoding="utf-8"))
    if text_features.shape != (len(text_to_index), 768) or not np.isfinite(text_features).all():
        errors.append(
            f"text features shape/values invalid: {text_features.shape}, "
            f"texts={len(text_to_index)}"
        )
    text_ids = [index for item in windows for index in item["text_ids"]]
    if text_ids and (min(text_ids) < 0 or max(text_ids) >= len(text_to_index)):
        errors.append("window text_id out of range")

    norm = np.load(root / "norm.npy")
    if norm.shape != (4, 3) or not np.isfinite(norm).all():
        errors.append(f"norm invalid: shape={norm.shape}")
    if norm.shape == (4, 3) and (np.any(norm[0] >= norm[1]) or np.any(norm[2] >= norm[3])):
        errors.append("norm min/max ordering invalid")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sequence_errors = pool.map(audit_sequence, ((root, item) for item in manifest))
        errors.extend(flatten(sequence_errors))

    source_counts = Counter(item["source"] for item in manifest)
    window_counts = Counter(item["source"] for item in windows)
    report = {
        "ok": not errors,
        "sequences": len(manifest),
        "sequence_counts": dict(sorted(source_counts.items())),
        "windows": len(windows),
        "window_counts": dict(sorted(window_counts.items())),
        "train_windows": len(train),
        "val_windows": len(val),
        "groups": len({item["group_id"] for item in manifest}),
        "omomo_groups": len(omomo_groups),
        "scenes": len(scene_index),
        "objects": len(object_index),
        "texts": len(text_to_index),
        "errors": errors[:100],
        "error_count": len(errors),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
