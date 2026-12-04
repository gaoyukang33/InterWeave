#!/usr/bin/env python3
"""Generate geometry-based hand--object contact labels for unified OMOMO.

The script computes labels once per source motion in the object's local frame,
stores an auditable sidecar, and can atomically apply labels to every scene
placement of motions whose legacy contact annotation is unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import trimesh
from scipy.ndimage import median_filter


@dataclass(frozen=True)
class Thresholds:
    contact_on: float = 0.04
    contact_off: float = 0.06
    hard_contact_on: float = 0.02
    hard_contact_stay: float = 0.025
    negative_distance: float = 0.08
    speed_on: float = 0.02
    speed_off: float = 0.04
    min_contact_frames: int = 3
    max_gap_frames: int = 2
    foot_contact_on: float = 0.08
    foot_contact_off: float = 0.10
    foot_negative_distance: float = 0.12
    foot_min_contact_frames: int = 2
    foot_max_gap_frames: int = 1


_MESH_CACHE: Dict[str, trimesh.Trimesh] = {}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_npz(path: Path, arrays: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def close_short_gaps(values: np.ndarray, maximum: int) -> np.ndarray:
    result = values.copy()
    index = 0
    while index < len(result):
        if result[index]:
            index += 1
            continue
        start = index
        while index < len(result) and not result[index]:
            index += 1
        if start > 0 and index < len(result) and index - start <= maximum:
            result[start:index] = True
    return result


def remove_short_runs(values: np.ndarray, minimum: int) -> np.ndarray:
    result = values.copy()
    index = 0
    while index < len(result):
        if not result[index]:
            index += 1
            continue
        start = index
        while index < len(result) and result[index]:
            index += 1
        if index - start < minimum:
            result[start:index] = False
    return result


def hysteresis_contact(distance: np.ndarray, speed: np.ndarray, cfg: Thresholds) -> np.ndarray:
    # A three-frame median removes isolated nearest-surface glitches without
    # shifting sustained contact boundaries appreciably at 30 Hz.
    smooth_distance = median_filter(distance, size=3, mode="nearest")
    smooth_speed = median_filter(speed, size=3, mode="nearest")
    result = np.zeros(len(distance), dtype=bool)
    active = False
    for frame in range(len(distance)):
        if active:
            active = bool(
                smooth_distance[frame] <= cfg.contact_off
                and (
                    smooth_speed[frame] <= cfg.speed_off
                    or smooth_distance[frame] <= cfg.hard_contact_stay
                )
            )
        else:
            active = bool(
                smooth_distance[frame] <= cfg.contact_on
                and (
                    smooth_speed[frame] <= cfg.speed_on
                    or smooth_distance[frame] <= cfg.hard_contact_on
                )
            )
        result[frame] = active
    result = close_short_gaps(result, cfg.max_gap_frames)
    return remove_short_runs(result, cfg.min_contact_frames)


def hysteresis_foot_contact(distance: np.ndarray, cfg: Thresholds) -> np.ndarray:
    """Detect transient foot--object impact without a low-speed assumption."""
    smooth_distance = median_filter(distance, size=3, mode="nearest")
    result = np.zeros(len(distance), dtype=bool)
    active = False
    for frame in range(len(distance)):
        threshold = cfg.foot_contact_off if active else cfg.foot_contact_on
        active = bool(smooth_distance[frame] <= threshold)
        result[frame] = active
    result = close_short_gaps(result, cfg.foot_max_gap_frames)
    return remove_short_runs(result, cfg.foot_min_contact_frames)


def load_mesh(root: Path, object_name: str) -> trimesh.Trimesh:
    key = str(root / "objects" / f"{object_name}.npz")
    if key not in _MESH_CACHE:
        with np.load(key) as asset:
            _MESH_CACHE[key] = trimesh.Trimesh(
                vertices=np.asarray(asset["vertices"], dtype=np.float64),
                faces=np.asarray(asset["faces"], dtype=np.int64),
                process=False,
            )
    return _MESH_CACHE[key]


def compute_one(task: Tuple[str, Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    root_text, row, cfg_dict = task
    root = Path(root_text)
    cfg = Thresholds(**cfg_dict)
    sequence_path = root / row["relative_path"]
    with np.load(sequence_path, allow_pickle=True) as data:
        joints = np.asarray(data["joints"], dtype=np.float64)
        object_trans = np.asarray(data["object_trans"], dtype=np.float64)
        object_rot = np.asarray(data["object_rotmat"], dtype=np.float64)
        previous = np.asarray(data["contact_label"], dtype=np.float32)

    # Unified indices 24/25 are left index/middle roots and 26/27 are the
    # corresponding right-hand roots. Wrists 20/21 are included as a robust
    # auxiliary anchor, while palm speed uses only the two finger roots.
    hand_anchors_world = np.stack(
        [
            joints[:, 20], joints[:, 24], joints[:, 25],
            joints[:, 21], joints[:, 26], joints[:, 27],
        ],
        axis=1,
    )
    foot_anchors_world = np.stack(
        [joints[:, 7], joints[:, 10], joints[:, 8], joints[:, 11]], axis=1
    )
    anchors_world = np.concatenate((hand_anchors_world, foot_anchors_world), axis=1)
    relative = anchors_world - object_trans[:, None, :]
    anchors_local = np.einsum("tji,thj->thi", object_rot, relative)
    mesh = load_mesh(root, row["object_name"])
    _, anchor_distance, _ = trimesh.proximity.closest_point(
        mesh, anchors_local.reshape(-1, 3)
    )
    anchor_distance = anchor_distance.reshape(len(joints), 10)
    distance = np.stack(
        [
            anchor_distance[:, :3].min(axis=1),
            anchor_distance[:, 3:6].min(axis=1),
            anchor_distance[:, 6:8].min(axis=1),
            anchor_distance[:, 8:10].min(axis=1),
        ],
        axis=1,
    )

    palm_local = np.stack(
        [anchors_local[:, 1:3].mean(axis=1), anchors_local[:, 4:6].mean(axis=1)],
        axis=1,
    )
    speed = np.zeros((len(joints), 2), dtype=np.float64)
    if len(joints) > 1:
        speed[1:] = np.linalg.norm(palm_local[1:] - palm_local[:-1], axis=-1)
        speed[0] = speed[1]

    label = np.zeros((len(joints), 4), dtype=np.float32)
    valid = np.zeros((len(joints), 4), dtype=bool)
    confidence = np.zeros((len(joints), 4), dtype=np.float32)
    for hand in range(2):
        contact = hysteresis_contact(distance[:, hand], speed[:, hand], cfg)
        negative = distance[:, hand] >= cfg.negative_distance
        label[:, hand] = contact.astype(np.float32)
        valid[:, hand] = contact | negative
        positive_distance = np.clip(
            (cfg.contact_off - distance[:, hand]) / max(cfg.contact_off, 1e-8), 0.0, 1.0
        )
        positive_speed = np.clip(
            (cfg.speed_off - speed[:, hand]) / max(cfg.speed_off, 1e-8), 0.0, 1.0
        )
        negative_score = np.clip(
            (distance[:, hand] - cfg.contact_off)
            / max(cfg.negative_distance - cfg.contact_off, 1e-8),
            0.0,
            1.0,
        )
        confidence[:, hand] = np.where(
            contact,
            0.5 + 0.5 * np.minimum(positive_distance, positive_speed),
            np.where(negative, negative_score, 0.0),
        ).astype(np.float32)

    for foot in range(2):
        channel = foot + 2
        contact = hysteresis_foot_contact(distance[:, channel], cfg)
        negative = distance[:, channel] >= cfg.foot_negative_distance
        label[:, channel] = contact.astype(np.float32)
        valid[:, channel] = contact | negative
        positive_score = np.clip(
            (cfg.foot_contact_off - distance[:, channel])
            / max(cfg.foot_contact_off, 1e-8),
            0.0,
            1.0,
        )
        negative_score = np.clip(
            (distance[:, channel] - cfg.foot_contact_off)
            / max(cfg.foot_negative_distance - cfg.foot_contact_off, 1e-8),
            0.0,
            1.0,
        )
        confidence[:, channel] = np.where(
            contact,
            0.5 + 0.5 * positive_score,
            np.where(negative, negative_score, 0.0),
        ).astype(np.float32)

    return {
        "group_id": row["group_id"],
        "source_sequence": row["sequence_id"],
        "object_name": row["object_name"],
        "label": label,
        "valid": valid,
        "confidence": confidence,
        "distance": distance.astype(np.float32),
        "relative_speed": speed.astype(np.float32),
        "previous": previous,
    }


def choose_groups(manifest: List[Dict[str, Any]], mode: str) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        if row.get("source") == "omomo_occ":
            groups.setdefault(row["group_id"], []).append(row)
    selected = []
    for group_id in sorted(groups):
        rows = groups[group_id]
        if mode == "missing" and any(bool(row.get("has_contact")) for row in rows):
            continue
        selected.append(sorted(rows, key=lambda row: row["sequence_id"])[0])
    return groups, selected


def save_sidecar(root: Path, result: Dict[str, Any], cfg: Thresholds) -> Path:
    output = root / "contact_labels_v2" / f"{result['group_id']}.npz"
    atomic_npz(
        output,
        {
            "contact_label": result["label"],
            "contact_valid_mask": result["valid"],
            "contact_confidence": result["confidence"],
            "hand_surface_distance": result["distance"],
            "hand_object_relative_speed": result["relative_speed"],
            "previous_contact_label": result["previous"],
            "source_sequence": np.asarray(result["source_sequence"]),
            "object_name": np.asarray(result["object_name"]),
            "thresholds_json": np.asarray(json.dumps(asdict(cfg), sort_keys=True)),
        },
    )
    return output


def rewrite_sequence(path: Path, sidecar: Path) -> None:
    with np.load(path, allow_pickle=True) as source:
        arrays = {key: np.asarray(source[key]) for key in source.files}
    with np.load(sidecar, allow_pickle=True) as contact:
        arrays["contact_label"] = np.asarray(contact["contact_label"], dtype=np.float32)
        arrays["contact_valid_mask"] = np.asarray(contact["contact_valid_mask"], dtype=bool)
        arrays["contact_confidence"] = np.asarray(contact["contact_confidence"], dtype=np.float32)
    atomic_npz(path, arrays)


def apply_results(root: Path, selected_groups: set[str], groups: Dict[str, List[Dict[str, Any]]]) -> None:
    backup = root / "contact_labels_v2" / "pre_apply_index"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.jsonl", "windows_train.jsonl", "windows_val.jsonl"):
        destination = backup / name
        if not destination.exists():
            shutil.copy2(root / name, destination)

    for number, group_id in enumerate(sorted(selected_groups), 1):
        sidecar = root / "contact_labels_v2" / f"{group_id}.npz"
        for row in groups[group_id]:
            rewrite_sequence(root / row["relative_path"], sidecar)
            meta_path = root / "metadata" / "omomo_occ" / f"{row['sequence_id']}.json"
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            metadata.update(has_contact=True, contact_source="geometry_v2")
            atomic_json(meta_path, metadata)
        if number % 50 == 0:
            print(f"applied {number}/{len(selected_groups)} groups", flush=True)

    manifest = read_jsonl(root / "manifest.jsonl")
    for row in manifest:
        if row.get("group_id") in selected_groups and row.get("source") == "omomo_occ":
            row.update(has_contact=True, contact_source="geometry_v2")
    atomic_jsonl(root / "manifest.jsonl", manifest)
    for split in ("train", "val"):
        path = root / f"windows_{split}.jsonl"
        windows = read_jsonl(path)
        for row in windows:
            if row.get("group_id") in selected_groups and row.get("source") == "omomo_occ":
                row["has_contact"] = True
                row["contact_source"] = "geometry_v2"
        atomic_jsonl(path, windows)


def summarize(results: List[Dict[str, Any]], cfg: Thresholds, mode: str) -> Dict[str, Any]:
    label = np.concatenate([result["label"] for result in results], axis=0)
    valid = np.concatenate([result["valid"] for result in results], axis=0)
    distance = np.concatenate([result["distance"] for result in results], axis=0)
    speed = np.concatenate([result["relative_speed"] for result in results], axis=0)
    return {
        "mode": mode,
        "groups": len(results),
        "frames": int(sum(len(result["label"]) for result in results)),
        "thresholds": asdict(cfg),
        "channel_order": ["left_hand_object", "right_hand_object", "left_foot_object", "right_foot_object"],
        "positive_rate": label.mean(axis=0).tolist(),
        "valid_rate": valid.mean(axis=0).tolist(),
        "uncertain_rate": (1.0 - valid.mean(axis=0)).tolist(),
        "distance_quantiles_m": {
            str(q): np.quantile(distance, q, axis=0).tolist()
            for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
        },
        "relative_speed_quantiles_m_per_frame": {
            str(q): np.quantile(speed, q, axis=0).tolist()
            for q in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=("missing", "all"), default="missing")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--apply-only", action="store_true")
    parser.add_argument("--contact-on", type=float, default=0.04)
    parser.add_argument("--contact-off", type=float, default=0.06)
    parser.add_argument("--negative-distance", type=float, default=0.08)
    parser.add_argument("--speed-on", type=float, default=0.02)
    parser.add_argument("--speed-off", type=float, default=0.04)
    parser.add_argument("--foot-contact-on", type=float, default=0.08)
    parser.add_argument("--foot-contact-off", type=float, default=0.10)
    parser.add_argument("--foot-negative-distance", type=float, default=0.12)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = Thresholds(
        contact_on=args.contact_on,
        contact_off=args.contact_off,
        negative_distance=args.negative_distance,
        speed_on=args.speed_on,
        speed_off=args.speed_off,
        foot_contact_on=args.foot_contact_on,
        foot_contact_off=args.foot_contact_off,
        foot_negative_distance=args.foot_negative_distance,
    )
    manifest = read_jsonl(root / "manifest.jsonl")
    groups, selected = choose_groups(manifest, args.mode)
    if args.limit > 0:
        selected = selected[: args.limit]
    if args.apply_only:
        missing_sidecars = [
            row["group_id"]
            for row in selected
            if not (root / "contact_labels_v2" / f"{row['group_id']}.npz").is_file()
        ]
        if missing_sidecars:
            raise FileNotFoundError(
                f"missing {len(missing_sidecars)} sidecars, e.g. {missing_sidecars[:5]}"
            )
        apply_results(root, {row["group_id"] for row in selected}, groups)
        print(f"applied existing sidecars for {len(selected)} groups", flush=True)
        return
    print(f"selected {len(selected)} source motions ({args.mode=})", flush=True)
    tasks = [(str(root), row, asdict(cfg)) for row in selected]
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(compute_one, task): task[1]["group_id"] for task in tasks}
        for number, future in enumerate(as_completed(futures), 1):
            result = future.result()
            save_sidecar(root, result, cfg)
            results.append(result)
            if number % 25 == 0 or number == len(tasks):
                print(f"computed {number}/{len(tasks)} groups", flush=True)
    results.sort(key=lambda item: item["group_id"])
    report = summarize(results, cfg, args.mode)
    report_path = root / "contact_labels_v2" / f"report_{args.mode}.json"
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2), flush=True)
    if args.apply:
        apply_results(root, {result["group_id"] for result in results}, groups)
        print("labels applied atomically to unified sequences and indexes", flush=True)


if __name__ == "__main__":
    main()
