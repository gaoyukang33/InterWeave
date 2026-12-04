#!/usr/bin/env python3
"""Correct train-split Stage1 SMPL-X root translations without resampling."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def yup_to_zup(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector[[0, 2, 1]] * np.asarray((1.0, -1.0, 1.0), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--train-root", type=Path, required=True)
    args = parser.parse_args()

    sources = sorted(args.input_dir.glob("**/*_motion_params.pkl"))
    if len(sources) != 6:
        raise ValueError(f"Expected exactly six Stage1 files, found {len(sources)}")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    language = load_pickle(
        args.train_root
        / "language_motion_dict/language_motion_dict__inter_and_loco__16.pkl"
    )
    translations = np.load(args.train_root / "transl_aligned.npy", mmap_mode="r")
    joints = np.load(args.train_root / "human_joints_aligned.npy", mmap_mode="r")

    records = []
    for source in sources:
        payload = load_pickle(source)
        scene_name = str(payload["condition"]["scene_name"])
        task_path = args.task_dir / f"{scene_name}.json"
        with task_path.open("r", encoding="ascii") as handle:
            task = json.load(handle)[0]

        data_idx = int(task["data_idx"])
        start_idx = int(language["start_idx"][data_idx])
        sequence_idx = int(language["ori_sequence_idx"][data_idx])
        wrong_offset_yup = np.asarray(translations[sequence_idx], dtype=np.float32)
        correct_offset_yup = np.asarray(
            translations[start_idx] - joints[start_idx, 0], dtype=np.float32
        )
        correction_yup = correct_offset_yup - wrong_offset_yup
        correction_zup = yup_to_zup(correction_yup)

        human = payload["human_motion"]
        frame = str(human.get("smplx_param_frame", "legacy_z_up"))
        if frame != "legacy_z_up":
            raise ValueError(f"Unexpected SMPL-X frame in {source}: {frame}")
        root = np.asarray(human["root_trans"], dtype=np.float32)
        corrected_root = root + correction_zup[None]
        if not np.isfinite(corrected_root).all():
            raise ValueError(f"Non-finite corrected root translation: {source}")
        human["root_trans"] = corrected_root

        fix = {
            "schema": "interweave_stage1_train_split_root_translation_fix_v1",
            "data_idx": data_idx,
            "start_idx": start_idx,
            "sequence_idx": sequence_idx,
            "wrong_offset_yup": wrong_offset_yup.tolist(),
            "correct_offset_yup": correct_offset_yup.tolist(),
            "correction_yup": correction_yup.tolist(),
            "correction_zup": correction_zup.tolist(),
            "source": str(source.resolve()),
            "source_sha256": sha256_file(source),
        }
        payload["root_translation_fix"] = fix

        destination = args.output_dir / source.relative_to(args.input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(destination)

        fix["output"] = str(destination.resolve())
        fix["output_sha256"] = sha256_file(destination)
        fix["frames"] = int(len(corrected_root))
        records.append(fix)
        print(
            f"{scene_name}: correction_yup={correction_yup.tolist()} "
            f"frames={len(corrected_root)}",
            flush=True,
        )

    manifest = {
        "schema": "interweave_stage1_train_split_root_translation_fix_manifest_v1",
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "train_root": str(args.train_root.resolve()),
        "task_dir": str(args.task_dir.resolve()),
        "records": records,
    }
    manifest_path = args.output_dir / "root_translation_fix_manifest.json"
    with manifest_path.open("w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
