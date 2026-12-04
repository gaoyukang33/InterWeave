#!/usr/bin/env python3
"""Audit full geometry-v2 OMOMO contact sidecars and optional application."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-applied", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()

    manifest = [row for row in read_jsonl(root / "manifest.jsonl") if row.get("source") == "omomo_occ"]
    groups = defaultdict(list)
    for row in manifest:
        groups[row["group_id"]].append(row)

    totals = np.zeros(4, dtype=np.int64)
    valid_totals = np.zeros(4, dtype=np.int64)
    frames = 0
    changed = 0
    all_zero = []
    missing = []
    errors = []
    thresholds = None
    for group_id, rows in sorted(groups.items()):
        path = root / "contact_labels_v2" / f"{group_id}.npz"
        if not path.is_file():
            missing.append(group_id)
            continue
        with np.load(path, allow_pickle=True) as data:
            label = np.asarray(data["contact_label"], dtype=np.float32)
            valid = np.asarray(data["contact_valid_mask"], dtype=bool)
            confidence = np.asarray(data["contact_confidence"], dtype=np.float32)
            distance = np.asarray(data["hand_surface_distance"], dtype=np.float32)
            previous = np.asarray(data["previous_contact_label"], dtype=np.float32)
            if thresholds is None and "thresholds_json" in data.files:
                thresholds = json.loads(str(np.asarray(data["thresholds_json"]).item()))
        expected_frames = int(rows[0]["num_frames"])
        if label.shape != (expected_frames, 4):
            errors.append(f"{group_id}: label shape {label.shape} != {(expected_frames, 4)}")
            continue
        if valid.shape != label.shape or confidence.shape != label.shape or distance.shape != label.shape:
            errors.append(f"{group_id}: auxiliary shape mismatch")
            continue
        if not np.isfinite(label).all() or not np.isfinite(confidence).all() or not np.isfinite(distance).all():
            errors.append(f"{group_id}: non-finite values")
        if np.any((label != 0.0) & (label != 1.0)):
            errors.append(f"{group_id}: non-binary labels")
        if np.any((label > 0.5) & ~valid):
            errors.append(f"{group_id}: positive label marked invalid")
        if np.any((confidence < 0.0) | (confidence > 1.0)):
            errors.append(f"{group_id}: confidence outside [0,1]")
        totals += label.sum(axis=0).astype(np.int64)
        valid_totals += valid.sum(axis=0).astype(np.int64)
        frames += len(label)
        changed += int(np.any(label != previous))
        if not np.any(label):
            all_zero.append(group_id)

        if args.check_applied:
            for row in rows:
                sequence_path = root / row["relative_path"]
                with np.load(sequence_path, allow_pickle=True) as sequence:
                    for key, expected in (
                        ("contact_label", label),
                        ("contact_valid_mask", valid),
                        ("contact_confidence", confidence),
                    ):
                        if key not in sequence.files or not np.array_equal(sequence[key], expected):
                            errors.append(f"{row['sequence_id']}: applied {key} mismatch")
                metadata = json.loads(
                    (root / "metadata" / "omomo_occ" / f"{row['sequence_id']}.json").read_text()
                )
                if metadata.get("contact_source") != "geometry_v2":
                    errors.append(f"{row['sequence_id']}: metadata contact_source mismatch")

    critical = root / "contact_labels_v2" / "sub10_whitechair_054.npz"
    critical_left_foot = -1
    if critical.is_file():
        with np.load(critical) as data:
            critical_left_foot = int(np.asarray(data["contact_label"])[:, 2].sum())
        if critical_left_foot <= 0:
            errors.append("critical sub10_whitechair_054 has no left-foot contact")

    summary = {
        "groups": len(groups),
        "candidates": len(manifest),
        "sidecars": len(groups) - len(missing),
        "frames": frames,
        "positive_counts": totals.tolist(),
        "positive_rates": (totals / max(frames, 1)).tolist(),
        "valid_rates": (valid_totals / max(frames, 1)).tolist(),
        "groups_changed_from_previous": changed,
        "all_zero_groups": len(all_zero),
        "critical_sub10_whitechair_054_left_foot_frames": critical_left_foot,
        "missing": missing[:20],
        "errors": errors[:50],
        "check_applied": args.check_applied,
        "thresholds": thresholds,
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        output = args.output if args.output.is_absolute() else root / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    if missing or errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
