#!/usr/bin/env python3
"""Build the unified per-sequence dataset consumed by InterWeave Stage-1.

The converter keeps every source in metric Y-up coordinates and emits one
schema for LINGO, TRUMANS and the accepted OMOMO scene placements.  Expensive
SMPL-X reconstruction is sharded explicitly so four independent GPU workers
can run without sharing model state.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation


SOURCE_ROOT = Path(
    os.environ.get("INTERWEAVE_DATA_ROOT", "/path/to/InterWeave-data")
)
INTERACT_ROOT = Path(os.environ.get("INTERACT_ROOT", "/path/to/InterAct"))
TRUMANS_RELEASE_ROOT = Path(
    os.environ.get("TRUMANS_RELEASE_ROOT", "/path/to/TRUMANS/Data_release")
)
LEGACY_TRAIN_ROOT = Path(
    os.environ.get("STAGE1_TRAIN_ROOT", "/path/to/CoarseStage-data/train")
)
OUTPUT_ROOT = SOURCE_ROOT / "dataset"
LINGO_ROOT = SOURCE_ROOT / "motion/LINGO"
TRUMANS_ROOT = SOURCE_ROOT / "motion/trumans"
OMOMO_ROOT = SOURCE_ROOT / "motion/interact/omomo_correct_v2/sequences_canonical"
PLACEMENT_ROOT = SOURCE_ROOT / "placements/occ_search_all_002_54"
COARSE_STAGE_SCENE_ROOT = SOURCE_ROOT / "scene/coarse_stage"
TRUMANS_SCENE_ROOT = SOURCE_ROOT / "scene/trumans"
# Official TRUMANS release occupancy.  These arrays are the same dense
# 300x100x400 bool volumes used by the original TRUMANS/CoarseStage inference
# pipeline.  Do not approximate them again from a handful of OBJ samples.
TRUMANS_OCC_ROOT = TRUMANS_RELEASE_ROOT / "Scene"
BODY_MODEL_ROOT = INTERACT_ROOT / "body_models/smplx"
OBJECT_SOURCE_ROOT = INTERACT_ROOT / "omomo_correct_v2/objects"
CONTACT_ROOT = LEGACY_TRAIN_ROOT / "contact_label_npy_files"

GRID_LOWER = np.asarray([-3.0, 0.0, -4.0], dtype=np.float32)
GRID_UPPER = np.asarray([3.0, 2.0, 4.0], dtype=np.float32)
GRID_SHAPE = np.asarray([300, 100, 400], dtype=np.int32)
VOXEL_SIZE = 0.02
JOINTS_IND = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
    14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 28, 40, 43,
]
PARENTS_22 = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
    dtype=np.int64,
)
# In human_body_prior's SMPL-X implementation, ``trans`` moves the model
# origin, not the pelvis joint. LINGO provides pelvis_translation_yup, so the
# neutral-shape root offset must be removed to recover the true model trans.
SMPLX_NEUTRAL_ROOT_OFFSET = np.asarray(
    [0.0031232605688273907, -0.3514074683189392, 0.012036550790071487],
    dtype=np.float32,
)


def scalar_string(value: Any) -> str:
    array = np.asarray(value)
    return str(array.item() if array.ndim == 0 else array.reshape(-1)[0])


def stable_suffix(value: str, size: int = 10) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:size]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.replace(temp, path)


def atomic_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temp, path)


def atomic_save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, array)
    os.replace(temp, path)


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def selected_shard(items: Sequence[Any], worker_id: int, num_workers: int) -> List[Any]:
    return [item for index, item in enumerate(items) if index % num_workers == worker_id]


def axis_angle_global_rotations(global_orient: np.ndarray, body_pose: np.ndarray) -> np.ndarray:
    count = len(global_orient)
    local_aa = np.concatenate(
        [global_orient.reshape(count, 1, 3), body_pose.reshape(count, 21, 3)], axis=1
    )
    local = Rotation.from_rotvec(local_aa.reshape(-1, 3)).as_matrix().reshape(count, 22, 3, 3)
    result = local.copy()
    for joint in range(1, 22):
        result[:, joint] = result[:, PARENTS_22[joint]] @ local[:, joint]
    return result.astype(np.float32)


def matrix_to_rotation_6d(matrices: np.ndarray) -> np.ndarray:
    return np.asarray(matrices[..., :2, :], dtype=np.float32).reshape(*matrices.shape[:-2], 6)


def rest_offsets_from_motion(
    joints: np.ndarray,
    global_rotations: np.ndarray,
    valid_frames: np.ndarray,
) -> np.ndarray:
    valid_ids = np.flatnonzero(valid_frames)
    if not len(valid_ids):
        valid_ids = np.arange(len(joints))
    if len(valid_ids) > 256:
        valid_ids = valid_ids[np.linspace(0, len(valid_ids) - 1, 256).astype(np.int64)]
    offsets = np.zeros((24, 3), dtype=np.float32)
    for joint in range(1, 22):
        parent = int(PARENTS_22[joint])
        delta = joints[valid_ids, joint] - joints[valid_ids, parent]
        local = np.einsum(
            "tji,tj->ti", global_rotations[valid_ids, parent], delta
        )
        offsets[joint] = np.median(local, axis=0)
    for output_joint, parent, source_joint in ((22, 20, 25), (23, 21, 27)):
        delta = joints[valid_ids, source_joint] - joints[valid_ids, parent]
        local = np.einsum(
            "tji,tj->ti", global_rotations[valid_ids, parent], delta
        )
        offsets[output_joint] = np.median(local, axis=0)
    return offsets


def yaw_matrix(yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float32,
    )


def transform_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return np.asarray(points @ rotation.T + translation, dtype=np.float32)


def deterministic_fps(points: np.ndarray, count: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) <= count:
        return np.resize(np.arange(len(points), dtype=np.int64), count)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = np.linalg.norm(points - points.mean(0, keepdims=True), axis=-1).argmax()
    min_distance = np.full(len(points), np.inf, dtype=np.float32)
    for index in range(1, count):
        delta = points - points[selected[index - 1]]
        min_distance = np.minimum(min_distance, np.einsum("ij,ij->i", delta, delta))
        selected[index] = int(min_distance.argmax())
    return selected


def resolve_object_mesh(object_name: str) -> Path:
    directory = OBJECT_SOURCE_ROOT / object_name
    preferred = directory / f"{object_name}.obj"
    if preferred.is_file():
        return preferred
    candidates = sorted(directory.glob("*.obj"))
    if not candidates:
        raise FileNotFoundError(f"No object mesh for {object_name}: {directory}")
    return candidates[0]


class BodyModelCache:
    def __init__(self, device: str):
        self.device = device
        self.models: Dict[Tuple[str, int], Any] = {}

    def get(self, gender: str, num_betas: int) -> Any:
        from human_body_prior.body_model.body_model import BodyModel

        gender = gender.lower()
        if gender not in {"male", "female", "neutral"}:
            gender = "neutral"
        key = (gender, int(num_betas))
        if key not in self.models:
            path = BODY_MODEL_ROOT / f"SMPLX_{gender.upper()}.npz"
            self.models[key] = BodyModel(
                bm_fname=str(path),
                num_betas=int(num_betas),
                num_expressions=None,
                num_dmpls=None,
                dmpl_fname=None,
            ).to(self.device).eval()
        return self.models[key]

    def joints(
        self,
        global_orient: np.ndarray,
        body_pose: np.ndarray,
        hand_pose: np.ndarray,
        betas: np.ndarray,
        transl: np.ndarray,
        gender: str,
        batch_size: int,
    ) -> np.ndarray:
        model = self.get(gender, len(betas))
        chunks = []
        for start in range(0, len(global_orient), batch_size):
            stop = min(start + batch_size, len(global_orient))
            count = stop - start
            with torch.inference_mode():
                output = model(
                    root_orient=torch.as_tensor(global_orient[start:stop], dtype=torch.float32, device=self.device),
                    pose_body=torch.as_tensor(body_pose[start:stop], dtype=torch.float32, device=self.device),
                    pose_hand=torch.as_tensor(hand_pose[start:stop], dtype=torch.float32, device=self.device),
                    betas=torch.as_tensor(
                        np.broadcast_to(betas, (count, len(betas))).copy(),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    trans=torch.as_tensor(transl[start:stop], dtype=torch.float32, device=self.device),
                )
            chunks.append(output.Jtr[:, JOINTS_IND].detach().cpu().numpy().astype(np.float32))
            del output
        return np.concatenate(chunks, axis=0)


def write_sequence(
    source: str,
    sequence_id: str,
    arrays: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    relative = Path("sequences") / source / f"{sequence_id}.npz"
    output = OUTPUT_ROOT / relative
    meta_path = OUTPUT_ROOT / "metadata" / source / f"{sequence_id}.json"
    if output.is_file() and meta_path.is_file():
        return
    atomic_savez(output, **arrays)
    metadata = dict(metadata)
    metadata.update(
        {
            "schema_version": 1,
            "source": source,
            "sequence_id": sequence_id,
            "relative_path": str(relative),
            "num_frames": int(len(arrays["joints"])),
            "fps": 30.0,
            "coordinate_system": "metric_y_up",
        }
    )
    atomic_json(meta_path, metadata)


def build_object_assets() -> None:
    output_dir = OUTPUT_ROOT / "objects"
    output_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for directory in sorted(OBJECT_SOURCE_ROOT.iterdir()):
        if directory.is_dir() and list(directory.glob("*.obj")):
            names.append(directory.name)
    for object_name in names:
        output = output_dir / f"{object_name}.npz"
        if output.is_file():
            continue
        mesh = trimesh.load(resolve_object_mesh(object_name), force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        np.random.seed(int(stable_suffix(object_name, 8), 16))
        surface, face_ids = trimesh.sample.sample_surface(mesh, 4096)
        surface = np.asarray(surface, dtype=np.float32)
        normals = np.asarray(mesh.face_normals, dtype=np.float32)[face_ids]
        fps_ids = deterministic_fps(surface, 1024)
        surface_1024 = surface[fps_ids]
        normals_1024 = normals[fps_ids]
        fps100 = deterministic_fps(surface_1024, 100)
        atomic_savez(
            output,
            vertices=vertices,
            faces=faces,
            surface_points_1024=surface_1024,
            surface_normals_1024=normals_1024,
            fps_points_100=surface_1024[fps100],
            fps_normals_100=normals_1024[fps100],
        )
    atomic_json(output_dir / "index.json", {name: f"objects/{name}.npz" for name in names})


def translate_dense_occupancy(
    occupancy: np.ndarray, metric_shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Translate an official dense scene onto the unified fixed grid.

    TRUMANS motions are recentered by ``trumans_scene_shifts``.  Apply the
    same X/Z translation to the scene, quantized to the 2 cm voxel grid.  New
    margins are marked occupied because they are outside the released scan;
    treating unknown space as free would create artificial escape corridors.
    """
    occupancy = np.asarray(occupancy, dtype=bool)
    expected_shape = tuple(GRID_SHAPE.tolist())
    if occupancy.shape != expected_shape:
        raise ValueError(
            f"Expected official TRUMANS occupancy {expected_shape}, "
            f"got {occupancy.shape}"
        )
    voxel_shift = np.rint(
        np.asarray(metric_shift, dtype=np.float64) / VOXEL_SIZE
    ).astype(np.int64)
    if np.any(np.abs(voxel_shift) >= GRID_SHAPE):
        raise ValueError(f"Scene shift leaves the grid: {voxel_shift.tolist()}")

    translated = np.ones_like(occupancy, dtype=bool)
    source_slices = []
    destination_slices = []
    for size, offset in zip(GRID_SHAPE.tolist(), voxel_shift.tolist()):
        if offset >= 0:
            source_slices.append(slice(0, size - offset))
            destination_slices.append(slice(offset, size))
        else:
            source_slices.append(slice(-offset, size))
            destination_slices.append(slice(0, size + offset))
    translated[tuple(destination_slices)] = occupancy[tuple(source_slices)]
    return translated, voxel_shift


def trumans_scene_shifts() -> Dict[str, List[float]]:
    cache_path = OUTPUT_ROOT / "scenes/trumans_scene_shifts.json"
    if cache_path.is_file():
        with cache_path.open(encoding="utf-8") as file:
            return json.load(file)
    bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for path in sorted(TRUMANS_ROOT.glob("sequences/**/*.npz")):
        with np.load(path, allow_pickle=True) as data:
            scene = scalar_string(data["scene_name"])
            pelvis = np.asarray(data["joints"][:, 0][:, [0, 2]], dtype=np.float32)
        lower, upper = pelvis.min(0), pelvis.max(0)
        if scene in bounds:
            lower = np.minimum(lower, bounds[scene][0])
            upper = np.maximum(upper, bounds[scene][1])
        bounds[scene] = (lower, upper)
    shifts = {}
    for scene, (lower, upper) in bounds.items():
        center = 0.5 * (lower + upper)
        shifts[scene] = [-float(center[0]), 0.0, -float(center[1])]
    atomic_json(cache_path, shifts)
    return shifts


def build_scenes() -> None:
    coarse_stage_output = OUTPUT_ROOT / "scenes/coarse_stage"
    trumans_output = OUTPUT_ROOT / "scenes/trumans"
    coarse_stage_output.mkdir(parents=True, exist_ok=True)
    trumans_output.mkdir(parents=True, exist_ok=True)
    for source in sorted(COARSE_STAGE_SCENE_ROOT.glob("*.npy")):
        destination = coarse_stage_output / source.name
        if not destination.is_file():
            shutil.copy2(source, destination)

    shifts = trumans_scene_shifts()
    scene_index: Dict[str, Dict[str, Any]] = {}
    for scene, shift_list in sorted(shifts.items()):
        output = trumans_output / f"{scene}.npy"
        shift = np.asarray(shift_list, dtype=np.float32)
        official_path = TRUMANS_OCC_ROOT / f"{scene}.npy"
        if not official_path.is_file():
            raise FileNotFoundError(
                f"Missing official TRUMANS occupancy for {scene}: {official_path}"
            )
        voxel_shift = np.rint(shift / VOXEL_SIZE).astype(np.int64)
        if not output.is_file():
            official = np.load(official_path, mmap_mode="r")
            occupancy, voxel_shift = translate_dense_occupancy(official, shift)
            atomic_save(output, occupancy)
        scene_index[f"trumans/{scene}"] = {
            "relative_path": f"scenes/trumans/{scene}.npy",
            "translation": shift_list,
            "voxel_translation": voxel_shift.tolist(),
            "occupancy_source": str(official_path),
            "grid_lower": GRID_LOWER.tolist(),
            "grid_upper": GRID_UPPER.tolist(),
            "grid_shape": GRID_SHAPE.tolist(),
        }
    for path in sorted(coarse_stage_output.glob("*.npy")):
        scene_index[f"coarse_stage/{path.stem}"] = {
            "relative_path": f"scenes/coarse_stage/{path.name}",
            "translation": [0.0, 0.0, 0.0],
            "grid_lower": GRID_LOWER.tolist(),
            "grid_upper": GRID_UPPER.tolist(),
            "grid_shape": GRID_SHAPE.tolist(),
        }
    atomic_json(OUTPUT_ROOT / "scenes/index.json", scene_index)


def initialize() -> None:
    for directory in (
        OUTPUT_ROOT / "sequences/lingo",
        OUTPUT_ROOT / "sequences/trumans",
        OUTPUT_ROOT / "sequences/omomo_occ",
        OUTPUT_ROOT / "metadata/lingo",
        OUTPUT_ROOT / "metadata/trumans",
        OUTPUT_ROOT / "metadata/omomo_occ",
        OUTPUT_ROOT / "splits",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    schema = {
        "schema_version": 1,
        "coordinate_system": "metric_y_up",
        "fps": 30,
        "training_window": {"source_frames": 48, "step": 3, "model_frames": 16},
        "scene_grid": {
            "lower": GRID_LOWER.tolist(),
            "upper": GRID_UPPER.tolist(),
            "shape": GRID_SHAPE.tolist(),
            "voxel_size": VOXEL_SIZE,
        },
        "joint_indices_smplx55": JOINTS_IND,
        "sequence_fields": {
            "joints": "float32[T,28,3]",
            "global_orient": "float32[T,3]",
            "body_pose": "float32[T,63]",
            "global_rot6d": "float32[T,22,6]",
            "transl": "float32[T,3]",
            "betas": "float32[16]",
            "rest_human_offsets": "float32[24,3]",
            "object_trans": "float32[T,3] (zero when has_object=false)",
            "object_rotmat": "float32[T,3,3] (zero when has_object=false)",
            "contact_label": "float32[T,4]",
            "valid_frames": "bool[T]",
        },
    }
    atomic_json(OUTPUT_ROOT / "schema.json", schema)
    build_object_assets()
    build_scenes()


def convert_lingo(worker_id: int, num_workers: int) -> None:
    rows = read_csv(LINGO_ROOT / "manifest.csv")
    aligned = {item["motion_id"]: item for item in load_jsonl(LINGO_ROOT / "text/aligned_manifest.jsonl")}
    tasks = selected_shard(rows, worker_id, num_workers)
    for number, row in enumerate(tasks, 1):
        motion_id = row["motion_id"]
        sequence_id = f"lingo__{motion_id}"
        source_path = LINGO_ROOT / row["relative_path"]
        with np.load(source_path, allow_pickle=True) as data:
            joints = np.asarray(data["joints_yup"], dtype=np.float32)
            global_orient = np.asarray(data["global_orient"], dtype=np.float32)
            body_pose = np.asarray(data["body_pose"], dtype=np.float32)
            pelvis_translation = np.asarray(
                data["pelvis_translation_yup"], dtype=np.float32
            )
            transl = pelvis_translation - SMPLX_NEUTRAL_ROOT_OFFSET
            source_start = int(np.asarray(data["start_frame"]).item())
            left = int(np.asarray(data["left_hand_inter_frame"]).item())
            right = int(np.asarray(data["right_hand_inter_frame"]).item())
        left = -1 if left < 0 else left - source_start
        right = -1 if right < 0 else right - source_start
        global_rotations = axis_angle_global_rotations(global_orient, body_pose)
        valid = np.ones(len(joints), dtype=bool)
        arrays = {
            "joints": joints,
            "global_orient": global_orient,
            "body_pose": body_pose,
            "global_rot6d": matrix_to_rotation_6d(global_rotations),
            "transl": transl,
            "betas": np.zeros(16, dtype=np.float32),
            "gender": np.asarray("neutral"),
            "rest_human_offsets": rest_offsets_from_motion(joints, global_rotations, valid),
            "object_trans": np.zeros((len(joints), 3), dtype=np.float32),
            "object_rotmat": np.zeros((len(joints), 3, 3), dtype=np.float32),
            "contact_label": np.zeros((len(joints), 4), dtype=np.float32),
            "valid_frames": valid,
        }
        metadata = {
            "source_motion_id": motion_id,
            "group_id": motion_id,
            "scene_id": f"coarse_stage/{row['scene_name']}",
            "texts": aligned[motion_id]["texts"],
            "has_scene": True,
            "has_object": False,
            "has_contact": False,
            "object_name": "none",
            "left_hand_inter_frame": left,
            "right_hand_inter_frame": right,
            "source_path": str(source_path),
        }
        write_sequence("lingo", sequence_id, arrays, metadata)
        if number % 250 == 0:
            print(f"[lingo {worker_id}] {number}/{len(tasks)}", flush=True)


def convert_trumans(worker_id: int, num_workers: int, device: str, batch_size: int) -> None:
    rows = read_csv(TRUMANS_ROOT / "manifest.csv")
    tasks = selected_shard(rows, worker_id, num_workers)
    shifts = trumans_scene_shifts()
    body_models = BodyModelCache(device)
    for number, row in enumerate(tasks, 1):
        source_path = TRUMANS_ROOT / row["relative_path"]
        sequence_id = f"trumans__{row['motion_id']}__{row['variant']}__{stable_suffix(row['relative_path'], 8)}"
        output = OUTPUT_ROOT / "sequences/trumans" / f"{sequence_id}.npz"
        meta_path = OUTPUT_ROOT / "metadata/trumans" / f"{sequence_id}.json"
        if output.is_file() and meta_path.is_file():
            continue
        with np.load(source_path, allow_pickle=True) as data:
            global_orient = np.asarray(data["global_orient"], dtype=np.float32)
            body_pose = np.asarray(data["body_pose"], dtype=np.float32)
            left_hand = np.asarray(data["left_hand_pose"], dtype=np.float32)
            right_hand = np.asarray(data["right_hand_pose"], dtype=np.float32)
            hand_pose = np.concatenate([left_hand, right_hand], axis=-1)
            transl = np.asarray(data["transl"], dtype=np.float32)
            betas10 = np.asarray(data["betas"], dtype=np.float32).reshape(10)
            stored_joints = np.asarray(data["joints"], dtype=np.float32)
            valid = ~np.asarray(data["bad_frame_mask"], dtype=bool)
            intervals = np.asarray(data["action_intervals"], dtype=np.int32)
            action_texts = [str(x) for x in np.asarray(data["action_texts"]).reshape(-1).tolist()]
            scene = scalar_string(data["scene_name"])
            source_sequence = scalar_string(data["source_sequence"])
        reconstructed = body_models.joints(
            global_orient, body_pose, hand_pose, betas10, transl, "neutral", batch_size
        )
        # Preserve the released 22 body joints exactly; use SMPL-X only for the
        # six additional face/palm markers required by the Stage-1 contract.
        joints = reconstructed
        joints[:, :22] = stored_joints[:, :22]
        shift = np.asarray(shifts[scene], dtype=np.float32)
        joints = joints + shift
        transl = transl + shift
        global_rotations = axis_angle_global_rotations(global_orient, body_pose)
        padded_betas = np.pad(betas10, (0, 6)).astype(np.float32)
        arrays = {
            "joints": joints,
            "global_orient": global_orient,
            "body_pose": body_pose,
            "global_rot6d": matrix_to_rotation_6d(global_rotations),
            "transl": transl,
            "betas": padded_betas,
            "gender": np.asarray("neutral"),
            "rest_human_offsets": rest_offsets_from_motion(joints, global_rotations, valid),
            "object_trans": np.zeros((len(joints), 3), dtype=np.float32),
            "object_rotmat": np.zeros((len(joints), 3, 3), dtype=np.float32),
            "contact_label": np.zeros((len(joints), 4), dtype=np.float32),
            "valid_frames": valid,
            "action_intervals": intervals,
            "action_texts": np.asarray(action_texts),
        }
        metadata = {
            "source_motion_id": row["motion_id"],
            "group_id": source_sequence,
            "variant": row["variant"],
            "scene_id": f"trumans/{scene}",
            "texts": action_texts,
            "action_intervals": intervals.tolist(),
            "has_scene": True,
            "has_object": False,
            "has_contact": False,
            "object_name": "none",
            "scene_translation": shifts[scene],
            "source_path": str(source_path),
            "ignored_dynamic_object_fields": True,
        }
        write_sequence("trumans", sequence_id, arrays, metadata)
        if number % 20 == 0:
            print(f"[trumans {worker_id}] {number}/{len(tasks)}", flush=True)


def choose_placements(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    accepted = [candidate for candidate in payload.get("candidates", []) if candidate.get("accepted") is True]
    accepted.sort(key=lambda item: (int(item.get("rank", 10**9)), str(item.get("scene_id", ""))))
    chosen = []
    seen = set()
    for candidate in accepted:
        scene = str(candidate["scene_id"])
        if scene in seen:
            continue
        seen.add(scene)
        chosen.append(candidate)
        if len(chosen) == 4:
            break
    return chosen


def convert_omomo(worker_id: int, num_workers: int, device: str, batch_size: int) -> None:
    placement_paths = sorted(
        path for path in PLACEMENT_ROOT.glob("*.json") if path.name != "summary.json"
    )
    tasks = selected_shard(placement_paths, worker_id, num_workers)
    body_models = BodyModelCache(device)
    for number, placement_path in enumerate(tasks, 1):
        motion_id = placement_path.stem
        candidates = choose_placements(placement_path)
        if not candidates:
            continue
        motion_dir = OMOMO_ROOT / motion_id
        with np.load(motion_dir / "human.npz", allow_pickle=True) as human:
            poses = np.asarray(human["poses"], dtype=np.float32)
            transl = np.asarray(human["trans"], dtype=np.float32)
            betas = np.asarray(human["betas"], dtype=np.float32).reshape(16)
            gender = scalar_string(human["gender"]).lower()
        with np.load(motion_dir / "object.npz", allow_pickle=True) as obj:
            object_angles = np.asarray(obj["angles"], dtype=np.float32)
            object_trans = np.asarray(obj["trans"], dtype=np.float32)
            object_name = scalar_string(obj["name"])
        global_orient = poses[:, :3]
        body_pose = poses[:, 3:66]
        hand_pose = poses[:, 66:156]
        joints = body_models.joints(
            global_orient, body_pose, hand_pose, betas, transl, gender, batch_size
        )
        global_rotations = axis_angle_global_rotations(global_orient, body_pose)
        object_rotations = Rotation.from_rotvec(object_angles).as_matrix().astype(np.float32)
        valid = np.ones(len(joints), dtype=bool)
        rest_offsets = rest_offsets_from_motion(joints, global_rotations, valid)
        contact_path = CONTACT_ROOT / f"{motion_id}.npy"
        has_contact = contact_path.is_file()
        if has_contact:
            contact = np.asarray(np.load(contact_path), dtype=np.float32)
        else:
            contact = np.zeros((len(joints), 4), dtype=np.float32)
        text = (motion_dir / "text.txt").read_text(encoding="utf-8").strip()
        texts = [line.strip() for line in text.splitlines() if line.strip()] or ["interact with object"]

        for candidate_index, candidate in enumerate(candidates):
            scene = str(candidate["scene_id"])
            sequence_id = f"omomo__{motion_id}__scene-{scene}__c{candidate_index}"
            output = OUTPUT_ROOT / "sequences/omomo_occ" / f"{sequence_id}.npz"
            meta_path = OUTPUT_ROOT / "metadata/omomo_occ" / f"{sequence_id}.json"
            if output.is_file() and meta_path.is_file():
                continue
            rotation = yaw_matrix(float(candidate["yaw"]))
            translation = np.asarray(candidate["translation"], dtype=np.float32)
            placed_joints = transform_points(joints, rotation, translation)
            placed_transl = transform_points(transl, rotation, translation)
            placed_object_trans = transform_points(object_trans, rotation, translation)
            placed_global_rotations = np.einsum("ij,tkjl->tkil", rotation, global_rotations)
            placed_object_rotations = np.einsum("ij,tjk->tik", rotation, object_rotations)
            placed_global_orient = Rotation.from_matrix(
                placed_global_rotations[:, 0]
            ).as_rotvec().astype(np.float32)
            arrays = {
                "joints": placed_joints,
                "global_orient": placed_global_orient,
                "body_pose": body_pose,
                "global_rot6d": matrix_to_rotation_6d(placed_global_rotations),
                "transl": placed_transl,
                "betas": betas,
                "gender": np.asarray(gender),
                "rest_human_offsets": rest_offsets,
                "object_trans": placed_object_trans,
                "object_rotmat": placed_object_rotations,
                "contact_label": contact,
                "valid_frames": valid,
            }
            metadata = {
                "source_motion_id": motion_id,
                "group_id": motion_id,
                "scene_id": f"coarse_stage/{scene}",
                "texts": texts,
                "has_scene": True,
                "has_object": True,
                "has_contact": bool(has_contact),
                "object_name": object_name,
                "placement": {
                    "candidate_index": candidate_index,
                    "rank": int(candidate.get("rank", -1)),
                    "yaw": float(candidate["yaw"]),
                    "translation": translation.tolist(),
                    "support_ratio": float(candidate.get("support_ratio", 0.0)),
                    "human_collision_ratio": float(candidate.get("human", {}).get("collision_ratio", 0.0)),
                    "object_collision_ratio": float(candidate.get("object", {}).get("collision_ratio", 0.0)),
                },
                "source_path": str(motion_dir),
                "contact_source": "legacy_coarse_stage" if has_contact else "unavailable",
            }
            write_sequence("omomo_occ", sequence_id, arrays, metadata)
        if number % 25 == 0:
            print(f"[omomo {worker_id}] {number}/{len(tasks)}", flush=True)


def split_name(group_id: str) -> str:
    value = int(hashlib.sha1(group_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if value % 20 == 0 else "train"


def window_starts(num_frames: int, window: int = 48, stride: int = 24) -> List[int]:
    starts = list(range(0, num_frames - window + 1, stride))
    last = num_frames - window
    if last >= 0 and (not starts or starts[-1] != last):
        starts.append(last)
    return starts


def trumans_action_start(interval: Sequence[int], num_frames: int, valid: np.ndarray) -> int:
    center = 0.5 * (float(interval[0]) + float(interval[1]))
    preferred = int(round(center - 24.0))
    preferred = max(0, min(num_frames - 48, preferred))
    candidates = sorted(
        set(max(0, min(num_frames - 48, preferred + delta)) for delta in range(-24, 25))
    )
    return min(candidates, key=lambda start: (int((~valid[start : start + 48]).sum()), abs(start - preferred)))


def root_matrix_from_6d(value: np.ndarray) -> np.ndarray:
    first = value[:3]
    second = value[3:6]
    first = first / max(np.linalg.norm(first), 1e-8)
    second = second - np.dot(first, second) * first
    second = second / max(np.linalg.norm(second), 1e-8)
    third = np.cross(first, second)
    return np.stack([first, second, third], axis=0)


def update_stats(
    stats: Dict[str, np.ndarray],
    data: Any,
    start: int,
) -> None:
    ids = np.arange(start, start + 48, 3)
    joints = np.asarray(data["joints"][ids], dtype=np.float32)
    init = np.asarray([joints[0, 0, 0], 0.0, joints[0, 0, 2]], dtype=np.float32)
    root_rotation = root_matrix_from_6d(np.asarray(data["global_rot6d"][start, 0]))
    euler = Rotation.from_matrix(root_rotation).as_euler("zxy")
    shift = Rotation.from_euler("zxy", [0.0, 0.0, -euler[2]]).as_matrix().astype(np.float32)
    local_joints = (joints - init) @ shift.T
    stats["human_min"] = np.minimum(stats["human_min"], local_joints.min((0, 1)))
    stats["human_max"] = np.maximum(stats["human_max"], local_joints.max((0, 1)))
    if bool(np.asarray(data["object_rotmat"]).any()):
        obj = (np.asarray(data["object_trans"][ids], dtype=np.float32) - init) @ shift.T
        stats["object_min"] = np.minimum(stats["object_min"], obj.min(0))
        stats["object_max"] = np.maximum(stats["object_max"], obj.max(0))


def encode_texts(texts: Sequence[str], device: str) -> np.ndarray:
    import clip

    model, _ = clip.load("ViT-L/14@336px", device=device)
    model.eval()
    output = []
    for start in range(0, len(texts), 128):
        tokens = clip.tokenize(list(texts[start : start + 128]), truncate=True).to(device)
        with torch.inference_mode():
            features = model.encode_text(tokens).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        output.append(features.cpu().numpy().astype(np.float32))
    return np.concatenate(output, axis=0)


def finalize(device: str) -> None:
    metadata_paths = sorted((OUTPUT_ROOT / "metadata").glob("*/*.json"))
    sequences = []
    for path in metadata_paths:
        with path.open(encoding="utf-8") as file:
            item = json.load(file)
        item["split"] = split_name(item["group_id"])
        sequences.append(item)
    sequences.sort(key=lambda item: (item["source"], item["sequence_id"]))
    atomic_jsonl(OUTPUT_ROOT / "manifest.jsonl", sequences)

    unique_texts = sorted({text for item in sequences for text in item["texts"] if text.strip()})
    text_to_index = {text: index for index, text in enumerate(unique_texts)}
    feature_path = OUTPUT_ROOT / "text_features.npy"
    if not feature_path.is_file():
        atomic_save(feature_path, encode_texts(unique_texts, device))
    atomic_json(OUTPUT_ROOT / "text_to_index.json", text_to_index)

    windows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    stats = {
        "human_min": np.full(3, np.inf, dtype=np.float32),
        "human_max": np.full(3, -np.inf, dtype=np.float32),
        "object_min": np.full(3, np.inf, dtype=np.float32),
        "object_max": np.full(3, -np.inf, dtype=np.float32),
    }
    source_counts: Dict[str, Dict[str, int]] = {}
    for sequence in sequences:
        path = OUTPUT_ROOT / sequence["relative_path"]
        with np.load(path, allow_pickle=True) as data:
            num_frames = int(sequence["num_frames"])
            valid = np.asarray(data["valid_frames"], dtype=bool)
            window_specs: List[Tuple[int, List[str], int]] = []
            if sequence["source"] == "trumans":
                for action_index, (interval, text) in enumerate(
                    zip(sequence["action_intervals"], sequence["texts"])
                ):
                    start = trumans_action_start(interval, num_frames, valid)
                    if (~valid[start : start + 48]).any():
                        continue
                    window_specs.append((start, [text], action_index))
            else:
                for start in window_starts(num_frames):
                    if (~valid[start : start + 48]).any():
                        continue
                    window_specs.append((start, list(sequence["texts"]), -1))

            for local_index, (start, texts, action_index) in enumerate(window_specs):
                sample_id = f"{sequence['sequence_id']}__w{start:06d}"
                window = {
                    "sample_id": sample_id,
                    "sequence_id": sequence["sequence_id"],
                    "sequence_path": sequence["relative_path"],
                    "source": sequence["source"],
                    "group_id": sequence["group_id"],
                    "scene_id": sequence["scene_id"],
                    "start": int(start),
                    "end": int(start + 48),
                    "step": 3,
                    "texts": texts,
                    "text_ids": [text_to_index[text] for text in texts],
                    "action_index": int(action_index),
                    "has_scene": bool(sequence["has_scene"]),
                    "has_object": bool(sequence["has_object"]),
                    "has_contact": bool(sequence["has_contact"]),
                    "object_name": sequence["object_name"],
                }
                windows[sequence["split"]].append(window)
                # Normalization is a learned training artifact. Validation
                # windows must never influence it, even when they contain a
                # larger spatial extent.
                if sequence["split"] == "train":
                    update_stats(stats, data, start)
        source_counts.setdefault(sequence["source"], {"sequences": 0, "frames": 0, "windows": 0})
        source_counts[sequence["source"]]["sequences"] += 1
        source_counts[sequence["source"]]["frames"] += sequence["num_frames"]
        source_counts[sequence["source"]]["windows"] += len(window_specs)

    for split in ("train", "val"):
        windows[split].sort(key=lambda item: item["sample_id"])
        atomic_jsonl(OUTPUT_ROOT / f"windows_{split}.jsonl", windows[split])
    norm = np.stack(
        [stats["human_min"], stats["human_max"], stats["object_min"], stats["object_max"]],
        axis=0,
    ).astype(np.float32)
    atomic_save(OUTPUT_ROOT / "norm.npy", norm)
    summary = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": source_counts,
        "total_sequences": len(sequences),
        "total_windows": sum(len(value) for value in windows.values()),
        "train_windows": len(windows["train"]),
        "val_windows": len(windows["val"]),
        "unique_texts": len(unique_texts),
        "normalization_split": "train",
        "norm": norm.tolist(),
    }
    atomic_json(OUTPUT_ROOT / "summary.json", summary)
    for split in ("train", "val"):
        groups = sorted({item["group_id"] for item in windows[split]})
        (OUTPUT_ROOT / "splits" / f"{split}_groups.txt").write_text(
            "\n".join(groups) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def repair_lingo_transl() -> None:
    """Repair old unified LINGO files that stored pelvis position as SMPL-X trans."""
    paths = sorted((OUTPUT_ROOT / "sequences/lingo").glob("*.npz"))
    repaired = skipped = 0
    for number, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=True) as data:
            arrays = {key: np.asarray(data[key]).copy() for key in data.files}
        pelvis = np.asarray(arrays["joints"][:, 0], dtype=np.float32)
        current = np.asarray(arrays["transl"], dtype=np.float32)
        corrected = pelvis - SMPLX_NEUTRAL_ROOT_OFFSET
        if np.allclose(current, corrected, atol=2e-5, rtol=0.0):
            skipped += 1
        elif np.allclose(current, pelvis, atol=2e-5, rtol=0.0):
            arrays["transl"] = corrected.astype(np.float32)
            atomic_savez(path, **arrays)
            repaired += 1
        else:
            raise ValueError(
                f"{path}: transl is neither corrected SMPL-X trans nor legacy pelvis position"
            )
        if number % 250 == 0:
            print(f"[repair_lingo_transl] {number}/{len(paths)}", flush=True)
    schema_path = OUTPUT_ROOT / "schema.json"
    with schema_path.open(encoding="utf-8") as file:
        schema = json.load(file)
    schema["sequence_fields"]["transl"] = "float32[T,3] SMPL-X model translation"
    schema["smplx_neutral_root_offset"] = SMPLX_NEUTRAL_ROOT_OFFSET.tolist()
    atomic_json(schema_path, schema)
    print(
        json.dumps(
            {
                "files": len(paths),
                "repaired": repaired,
                "already_correct": skipped,
                "root_offset": SMPLX_NEUTRAL_ROOT_OFFSET.tolist(),
            },
            indent=2,
        ),
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=[
            "init",
            "lingo",
            "trumans",
            "omomo",
            "repair_lingo_transl",
            "finalize",
        ],
    )
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.worker_id < args.num_workers:
        raise ValueError("worker-id must lie in [0, num-workers)")
    if args.phase == "init":
        initialize()
    elif args.phase == "lingo":
        convert_lingo(args.worker_id, args.num_workers)
    elif args.phase == "trumans":
        convert_trumans(args.worker_id, args.num_workers, args.device, args.batch_size)
    elif args.phase == "omomo":
        convert_omomo(args.worker_id, args.num_workers, args.device, args.batch_size)
    elif args.phase == "repair_lingo_transl":
        repair_lingo_transl()
    elif args.phase == "finalize":
        finalize(args.device)


if __name__ == "__main__":
    main()
