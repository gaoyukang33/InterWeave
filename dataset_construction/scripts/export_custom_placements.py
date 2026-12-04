#!/usr/bin/env python3
"""Export accepted custom-data placements to the unified training schema."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

import build_interweave_stage1_dataset as common


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def scalar_string(value: Any) -> str:
    array = np.asarray(value)
    return str(array.item() if array.ndim == 0 else array.reshape(-1)[0])


def accepted_candidates(path: Path, limit: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [item for item in payload.get("candidates", []) if item.get("accepted")]
    candidates.sort(key=lambda item: (int(item.get("rank", 10**9)), float(item["score"])))
    selected: list[dict[str, Any]] = []
    seen_scenes: set[str] = set()
    for candidate in candidates:
        scene_id = str(candidate["scene_id"])
        if scene_id in seen_scenes:
            continue
        seen_scenes.add(scene_id)
        selected.append(candidate)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def load_contact(sequence_dir: Path, human: dict[str, Any], frames: int) -> np.ndarray:
    if "contact_label" in human:
        contact = np.asarray(human["contact_label"], dtype=np.float32)
    elif (sequence_dir / "contact_label.npy").is_file():
        contact = np.asarray(np.load(sequence_dir / "contact_label.npy"), dtype=np.float32)
    else:
        return np.zeros((frames, 4), dtype=np.float32)
    if contact.shape != (frames, 4):
        raise ValueError(f"{sequence_dir}: contact_label must have shape ({frames}, 4)")
    return contact


def initialize_output(output_root: Path, scene_root: Path, voxel_size: float) -> None:
    for relative in ("sequences/custom", "metadata/custom", "hand_pose/custom", "splits"):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    schema = {
        "schema_version": 1,
        "coordinate_system": "metric_y_up",
        "fps": 30,
        "training_window": {"source_frames": 48, "step": 3, "model_frames": 16},
        "scene_voxel_size": voxel_size,
        "joint_indices_smplx55": common.JOINTS_IND,
        "sequence_fields": {
            "joints": "float32[T,28,3]",
            "global_orient": "float32[T,3]",
            "body_pose": "float32[T,63]",
            "global_rot6d": "float32[T,22,6]",
            "transl": "float32[T,3]",
            "betas": "float32[16]",
            "rest_human_offsets": "float32[24,3]",
            "object_trans": "float32[T,3]",
            "object_rotmat": "float32[T,3,3]",
            "contact_label": "float32[T,4]",
            "valid_frames": "bool[T]",
        },
    }
    common.atomic_json(output_root / "schema.json", schema)

    destination_root = output_root / "scenes/custom"
    destination_root.mkdir(parents=True, exist_ok=True)
    scene_index: dict[str, dict[str, Any]] = {}
    for source in sorted(scene_root.glob("*.npy")):
        destination = destination_root / source.name
        if not destination.is_file():
            shutil.copy2(source, destination)
        shape = np.load(source, mmap_mode="r").shape
        if len(shape) != 3:
            raise ValueError(f"Scene must be a 3-D array: {source} has shape {shape}")
        lower = [
            -0.5 * (shape[0] - 1) * voxel_size,
            0.0,
            -0.5 * (shape[2] - 1) * voxel_size,
        ]
        upper = [
            0.5 * (shape[0] - 1) * voxel_size,
            (shape[1] - 1) * voxel_size,
            0.5 * (shape[2] - 1) * voxel_size,
        ]
        scene_index[f"custom/{source.stem}"] = {
            "relative_path": f"scenes/custom/{source.name}",
            "translation": [0.0, 0.0, 0.0],
            "grid_lower": lower,
            "grid_upper": upper,
            "grid_shape": list(shape),
            "voxel_size": voxel_size,
        }
    common.atomic_json(output_root / "scenes/index.json", scene_index)


def export_sequence(
    motion_id: str,
    sequence_dir: Path,
    candidates: list[dict[str, Any]],
    body_models: common.BodyModelCache,
    output_root: Path,
    batch_size: int,
) -> int:
    human = load_npz(sequence_dir / "human.npz")
    obj = load_npz(sequence_dir / "object.npz")
    poses = np.asarray(human["poses"], dtype=np.float32)
    transl = np.asarray(human["trans"], dtype=np.float32)
    betas = np.asarray(human["betas"], dtype=np.float32).reshape(-1)
    gender = scalar_string(human["gender"]).lower()
    object_angles = np.asarray(obj["angles"], dtype=np.float32)
    object_trans = np.asarray(obj["trans"], dtype=np.float32)
    object_name = scalar_string(obj["name"])
    frames = len(poses)
    if poses.ndim != 2 or poses.shape[1] < 156:
        raise ValueError(f"{sequence_dir}: poses must have shape (T, >=156)")
    if transl.shape != (frames, 3):
        raise ValueError(f"{sequence_dir}: trans must have shape ({frames}, 3)")
    if object_angles.shape != (frames, 3) or object_trans.shape != (frames, 3):
        raise ValueError(f"{sequence_dir}: object motion must match the human frame count")

    global_orient = poses[:, :3]
    body_pose = poses[:, 3:66]
    hand_pose = poses[:, 66:156]
    joints = body_models.joints(
        global_orient, body_pose, hand_pose, betas, transl, gender, batch_size
    )
    global_rotations = common.axis_angle_global_rotations(global_orient, body_pose)
    object_rotations = Rotation.from_rotvec(object_angles).as_matrix().astype(np.float32)
    valid = np.asarray(human.get("valid_frames", np.ones(frames)), dtype=bool)
    if valid.shape != (frames,):
        raise ValueError(f"{sequence_dir}: valid_frames must have shape ({frames},)")
    contact = load_contact(sequence_dir, human, frames)
    rest_offsets = common.rest_offsets_from_motion(joints, global_rotations, valid)
    text_path = sequence_dir / "text.txt"
    texts = [line.strip() for line in text_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise ValueError(f"No interaction description in {text_path}")

    hand_output = output_root / "hand_pose/custom" / f"{motion_id}.npy"
    if not hand_output.is_file():
        common.atomic_save(hand_output, hand_pose)

    exported = 0
    for candidate_index, candidate in enumerate(candidates):
        scene_id = str(candidate["scene_id"])
        rotation = common.yaw_matrix(float(candidate["yaw"]))
        translation = np.asarray(candidate["translation"], dtype=np.float32)
        sequence_id = f"custom__{motion_id}__scene-{scene_id}__c{candidate_index}"
        placed_global_rotations = np.einsum(
            "ij,tkjl->tkil", rotation, global_rotations
        ).astype(np.float32)
        arrays = {
            "joints": common.transform_points(joints, rotation, translation),
            "global_orient": Rotation.from_matrix(
                placed_global_rotations[:, 0]
            ).as_rotvec().astype(np.float32),
            "body_pose": body_pose,
            "global_rot6d": common.matrix_to_rotation_6d(placed_global_rotations),
            "transl": common.transform_points(transl, rotation, translation),
            "betas": betas.astype(np.float32),
            "gender": np.asarray(gender),
            "rest_human_offsets": rest_offsets,
            "object_trans": common.transform_points(object_trans, rotation, translation),
            "object_rotmat": np.einsum("ij,tjk->tik", rotation, object_rotations).astype(np.float32),
            "contact_label": contact,
            "valid_frames": valid,
        }
        metadata = {
            "source_motion_id": motion_id,
            "group_id": motion_id,
            "scene_id": f"custom/{scene_id}",
            "texts": texts,
            "has_scene": True,
            "has_object": True,
            "has_contact": bool(np.any(contact)),
            "object_name": object_name,
            "hand_pose_path": f"hand_pose/custom/{motion_id}.npy",
            "placement": {
                "candidate_index": candidate_index,
                "rank": int(candidate.get("rank", -1)),
                "yaw": float(candidate["yaw"]),
                "translation": translation.tolist(),
                "support_ratio": float(candidate.get("support_ratio", 0.0)),
                "human_collision_ratio": float(candidate.get("human", {}).get("collision_ratio", 0.0)),
                "object_collision_ratio": float(candidate.get("object", {}).get("collision_ratio", 0.0)),
            },
        }
        common.write_sequence("custom", sequence_id, arrays, metadata)
        exported += 1
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--placement-root", type=Path, required=True)
    parser.add_argument("--body-models", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene-voxel-size", type=float, default=0.02)
    parser.add_argument("--max-placements-per-motion", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in ("motion_root", "object_root", "scene_root", "placement_root", "body_models", "output_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.scene_voxel_size <= 0:
        raise ValueError("--scene-voxel-size must be positive")

    common.OUTPUT_ROOT = args.output_root
    common.OBJECT_SOURCE_ROOT = args.object_root
    common.BODY_MODEL_ROOT = (
        args.body_models / "smplx" if (args.body_models / "smplx").is_dir() else args.body_models
    )
    initialize_output(args.output_root, args.scene_root, args.scene_voxel_size)
    common.build_object_assets()
    body_models = common.BodyModelCache(args.device)

    exported = motions = 0
    for placement_path in sorted(args.placement_root.glob("*.json")):
        if placement_path.name == "summary.json":
            continue
        motion_id = placement_path.stem
        sequence_dir = args.motion_root / motion_id
        candidates = accepted_candidates(placement_path, args.max_placements_per_motion)
        if not candidates:
            continue
        exported += export_sequence(
            motion_id, sequence_dir, candidates, body_models, args.output_root, args.batch_size
        )
        motions += 1
    print(json.dumps({"motions": motions, "exported_sequences": exported}, indent=2))


if __name__ == "__main__":
    main()
