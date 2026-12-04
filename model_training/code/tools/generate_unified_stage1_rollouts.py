#!/usr/bin/env python3
"""Run frozen Stage-1 inference on deterministic Unified OMOMO-OCC windows.

This is an audit/rollout-production precursor, not a formal Stage-2 dataset
builder.  It saves paired metric-native229 states and descriptive metrics while
deliberately leaving scene/object SDF construction to the formal rollout step.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Sequence

import hydra
import numpy as np
from hydra import compose, initialize_config_dir
from pytorch3d import transforms
import torch


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
os.environ.setdefault("ROOT_DIR", str(CODE_ROOT.parent))

from datasets.stage2_rollout import metric_legacy232_to_native229  # noqa: E402
from datasets.interweave_coarse_stage_adapter import InterWeaveCoarseStageAdapter  # noqa: E402
from test_hosi_unified import (  # noqa: E402
    _init_model_safe,
    _seed_everything,
    _validate_loaded_model_state_keys,
    validate_checkpoint_contract,
)


SCHEMA = "interweave_unified_stage1_audit_v1"
SELECTION_SCHEMA = "interweave_unified_stage1_selection_v1"
HOLDOUT_SCENES = (
    "1d89a45b-bb91-40af-9182-6dbb87517097",
    "2a6c3151-0e15-42e4-878a-e890e9a9d946",
    "2d38c33c-6311-4497-b68e-018b544912a2",
    "4ad6d9bd-5131-4926-a8e5-801140c7127d",
    "5a2a7c8d-8a68-47b2-9193-69d73c9e2d95",
    "a3df624b-0917-46e9-ac15-fab766276c72",
)
UPPER_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 25, 27)
WRIST_PALM_JOINTS = (20, 21, 25, 27)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**31 - 1)


def atomic_json(path: Path, value: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def scene_suffix(scene_id: str) -> str:
    return str(scene_id).replace("\\", "/").rsplit("/", 1)[-1]


def select_unique_sequences(
    windows: Sequence[Dict],
    *,
    split: str,
    count: int,
    source: str,
    seed: int,
    holdout_scenes: Iterable[str],
) -> List[Dict]:
    holdout = set(str(item) for item in holdout_scenes)
    grouped: Dict[str, List[tuple[int, Dict]]] = {}
    for index, window in enumerate(windows):
        if str(window.get("source")) != source:
            continue
        if not bool(window.get("has_object")) or not bool(window.get("has_contact")):
            continue
        if scene_suffix(str(window.get("scene_id", ""))) in holdout:
            continue
        sequence_id = str(window.get("sequence_id", ""))
        if not sequence_id:
            raise ValueError(f"Unified window {index} has no sequence_id")
        grouped.setdefault(sequence_id, []).append((index, window))

    candidates = []
    for sequence_id, items in grouped.items():
        items.sort(key=lambda item: (int(item[1].get("start", 0)), item[0]))
        index, window = items[len(items) // 2]
        candidates.append(
            {
                "dataset_index": int(index),
                "split": split,
                "sequence_id": sequence_id,
                "sample_id": str(window.get("sample_id", f"{sequence_id}:{index}")),
                "scene_id": str(window.get("scene_id", "")),
                "object_name": str(window.get("object_name", "")),
                "start": int(window.get("start", 0)),
                "end": int(window.get("end", 0)),
            }
        )
    candidates.sort(
        key=lambda item: (
            stable_seed("selection", seed, split, item["sequence_id"]),
            item["sequence_id"],
        )
    )
    if count > len(candidates):
        raise ValueError(
            f"Requested {count} {split} sequences but only {len(candidates)} are eligible"
        )
    return candidates[:count]


def select_all_windows(
    windows: Sequence[Dict],
    *,
    split: str,
    source: str,
    holdout_scenes: Iterable[str],
    hand_pose_groups: Iterable[str],
) -> List[Dict]:
    """Select every eligible window in stable dataset-index order."""
    holdout = set(str(item) for item in holdout_scenes)
    hand_groups = set(str(item) for item in hand_pose_groups)
    selected = []
    for index, window in enumerate(windows):
        if str(window.get("source")) != source:
            continue
        if not bool(window.get("has_object")) or not bool(window.get("has_contact")):
            continue
        if scene_suffix(str(window.get("scene_id", ""))) in holdout:
            continue
        if str(window.get("group_id", "")) not in hand_groups:
            continue
        sequence_id = str(window.get("sequence_id", ""))
        if not sequence_id:
            raise ValueError(f"Unified window {index} has no sequence_id")
        selected.append(
            {
                "dataset_index": int(index),
                "split": split,
                "sequence_id": sequence_id,
                "sample_id": str(window.get("sample_id", f"{sequence_id}:{index}")),
                "scene_id": str(window.get("scene_id", "")),
                "object_name": str(window.get("object_name", "")),
                "start": int(window.get("start", 0)),
                "end": int(window.get("end", 0)),
            }
        )
    return selected


def build_dataset(
    root: str, split: str, device: str, overlay: str, batch_size: int = 1
) -> InterWeaveCoarseStageAdapter:
    return InterWeaveCoarseStageAdapter(
        root=root,
        split=split,
        device=device,
        mesh_grid=[-0.6, 0.6, 0.1, 1.2, -0.6, 0.6],
        batch_size=batch_size,
        step=3,
        nb_voxels=[32, 32, 32],
        train=False,
        load_scene=True,
        load_language=True,
        load_pelvis_goal=True,
        load_scene_goal=True,
        load_object_goal=True,
        use_random_frame_bps=False,
        use_object_keypoints=False,
        max_window_size=16,
        use_pi=True,
        vis=False,
        start_type="stand",
        random_text=False,
        seed=0,
        progress_jitter=0,
        scene_device_cache_size=2,
        nearest_free_cache_size=1,
        scene_goal_policy="legacy_world_origin",
        omomo_text_policy="plain_clip_overlay",
        plain_text_overlay=overlay,
    )


def set_dataset_norm(dataset: InterWeaveCoarseStageAdapter, norm: np.ndarray, device: torch.device) -> None:
    if tuple(norm.shape) != (4, 3):
        raise ValueError(f"Normalization must be [4,3], got {norm.shape}")
    dataset.min, dataset.max, dataset.obj_min, dataset.obj_max = [
        np.asarray(value, dtype=np.float32).copy() for value in norm
    ]
    dataset.min_torch = torch.as_tensor(dataset.min, device=device)
    dataset.max_torch = torch.as_tensor(dataset.max, device=device)
    dataset.obj_min_torch = torch.as_tensor(dataset.obj_min, device=device)
    dataset.obj_max_torch = torch.as_tensor(dataset.obj_max, device=device)


def normalize_metric(value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    return -1.0 + 2.0 * (value - lower) / (upper - lower)


def denormalize_metric(value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    return (value + 1.0) * (upper - lower) / 2.0 + lower


def as_tensor(value, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(value, device=device, dtype=dtype)


def project_rotation(raw_matrix: torch.Tensor) -> torch.Tensor:
    six = transforms.matrix_to_rotation_6d(raw_matrix)
    return transforms.rotation_6d_to_matrix(six)


def mean_norm_cm(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(prediction - target, dim=-1).mean() * 100.0)


def contact_statistics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, float | List[float]]:
    predicted = prediction > 0.5
    truth = target > 0.5

    def one(mask: torch.Tensor) -> tuple[float, float, float, float]:
        tp = int((predicted & truth & mask).sum())
        fp = int((predicted & ~truth & mask).sum())
        fn = int((~predicted & truth & mask).sum())
        correct = int(((predicted == truth) & mask).sum())
        total = int(mask.sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        accuracy = correct / total if total else 0.0
        return precision, recall, f1, accuracy

    precision, recall, f1, accuracy = one(valid)
    per_channel = [one(valid[:, channel : channel + 1])[2] for channel in range(4)]
    return {
        "contact_precision": precision,
        "contact_recall": recall,
        "contact_f1": f1,
        "contact_accuracy": accuracy,
        "contact_f1_per_channel": per_channel,
    }


def evaluate(
    pred_legacy_metric: torch.Tensor,
    target_legacy_metric: torch.Tensor,
    contact_valid: torch.Tensor,
    prefix_frames: int,
) -> Dict:
    valid_frames = slice(prefix_frames, pred_legacy_metric.shape[0])
    pred_joints = pred_legacy_metric[valid_frames, :84].reshape(-1, 28, 3)
    target_joints = target_legacy_metric[valid_frames, :84].reshape(-1, 28, 3)
    pred_object = pred_legacy_metric[valid_frames, 216:219]
    target_object = target_legacy_metric[valid_frames, 216:219]
    pred_object_rot = project_rotation(
        pred_legacy_metric[valid_frames, 219:228].reshape(-1, 3, 3)
    )
    target_object_rot = project_rotation(
        target_legacy_metric[valid_frames, 219:228].reshape(-1, 3, 3)
    )
    delta = pred_object_rot @ target_object_rot.transpose(-1, -2)
    cosine = ((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    rotation_degrees = torch.rad2deg(torch.acos(cosine))
    metrics: Dict[str, object] = {
        "mpjpe_cm": mean_norm_cm(pred_joints, target_joints),
        "upper_mpjpe_cm": mean_norm_cm(
            pred_joints[:, list(UPPER_JOINTS)], target_joints[:, list(UPPER_JOINTS)]
        ),
        "wrist_palm_mpjpe_cm": mean_norm_cm(
            pred_joints[:, list(WRIST_PALM_JOINTS)],
            target_joints[:, list(WRIST_PALM_JOINTS)],
        ),
        "object_translation_error_cm": mean_norm_cm(pred_object, target_object),
        "object_final_error_cm": float(
            torch.linalg.vector_norm(pred_object[-1] - target_object[-1]) * 100.0
        ),
        "object_rotation_error_deg": float(rotation_degrees.mean()),
        "prefix_max_abs_native229": 0.0,
    }
    frame_mask = torch.ones_like(contact_valid, dtype=torch.bool)
    frame_mask[:prefix_frames] = False
    metrics.update(
        contact_statistics(
            pred_legacy_metric[:, 228:232],
            target_legacy_metric[:, 228:232],
            contact_valid.bool() & frame_mask,
        )
    )
    return metrics


def compose_model_config(
    checkpoint: str,
    norm_path: str,
    sampler_steps: int,
    device: str,
    batch_size: int = 1,
):
    overrides = [
        f"ckpt_path={checkpoint}",
        f"dataset_norm_path={norm_path}",
        "require_checkpoint_metadata=false",
        "sample_type=ddim",
        f"comparison_timesteps={sampler_steps}",
        f"sampler.pelvis.ddim_timesteps={sampler_steps}",
        f"device={device}",
        f"batch_size={batch_size}",
        "auto_regre_num=2",
        "vis=false",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CODE_ROOT / "config")):
        return compose(config_name="sample_stage1", overrides=overrides)


def prepare_sample(
    dataset: InterWeaveCoarseStageAdapter,
    index: int,
    unified_norm: np.ndarray,
    stage1_norm: np.ndarray,
    device: torch.device,
) -> tuple[Dict, torch.Tensor, torch.Tensor]:
    # The adapter must read/decode its on-disk Unified normalization first.
    set_dataset_norm(dataset, unified_norm, device)
    sample = dataset[index]
    joints_metric = as_tensor(sample["joints_canonical"], device)
    object_unified = as_tensor(sample["object_trans"], device)
    unified_lower = as_tensor(unified_norm[2], device)
    unified_upper = as_tensor(unified_norm[3], device)
    object_metric = denormalize_metric(object_unified, unified_lower, unified_upper)

    # Stage-1 e240 was trained with CoarseStage statistics.  Re-encode only the
    # metric translation/position fields; rotations and labels are unchanged.
    set_dataset_norm(dataset, stage1_norm, device)
    human_lower = as_tensor(stage1_norm[0], device)
    human_upper = as_tensor(stage1_norm[1], device)
    object_lower = as_tensor(stage1_norm[2], device)
    object_upper = as_tensor(stage1_norm[3], device)
    joints_stage1 = normalize_metric(joints_metric, human_lower, human_upper).flatten(-2)
    object_stage1 = normalize_metric(object_metric, object_lower, object_upper)

    target_legacy_metric = torch.cat(
        (
            joints_metric.flatten(-2),
            as_tensor(sample["global_rot_6d"], device).flatten(-2),
            object_metric,
            as_tensor(sample["object_rot_mat"], device).flatten(-2),
            as_tensor(sample["contact_label"], device),
        ),
        dim=-1,
    )
    target_stage1_normalized = torch.cat(
        (
            joints_stage1,
            as_tensor(sample["global_rot_6d"], device).flatten(-2),
            object_stage1,
            as_tensor(sample["object_rot_mat"], device).flatten(-2),
            as_tensor(sample["contact_label"], device),
        ),
        dim=-1,
    )
    if target_stage1_normalized.shape != (16, 232):
        raise ValueError(f"Unexpected Stage-1 input shape {target_stage1_normalized.shape}")
    return sample, target_stage1_normalized, target_legacy_metric


@torch.no_grad()
def infer_one(
    dataset: InterWeaveCoarseStageAdapter,
    sampler,
    selection: Dict,
    unified_norm: np.ndarray,
    stage1_norm: np.ndarray,
    base_seed: int,
    device: torch.device,
    prefix_frames: int,
) -> tuple[Dict, Dict]:
    sample, target_normalized, target_metric = prepare_sample(
        dataset,
        int(selection["dataset_index"]),
        unified_norm,
        stage1_norm,
        device,
    )
    sample_seed = stable_seed(
        "unified-stage1-audit", base_seed, selection["split"], selection["sample_id"]
    )
    _seed_everything(sample_seed)

    fixed = target_normalized[None, :prefix_frames]
    mat = as_tensor(sample["mat"], device)[None]
    scene_flag = as_tensor([int(sample["scene_flag"])], device, torch.long)
    text_embedding = as_tensor(sample["text_clip_embedding"], device)[None]
    pelvis_goal = as_tensor(sample["pelvis_goal"], device)[None]
    scene_goal = as_tensor(sample["scene_goal"], device)[None]
    object_goal = as_tensor(sample["object_goal"], device)[None]
    need_scene = as_tensor([bool(sample["need_scene"])], device, torch.bool)
    need_pelvis = as_tensor([bool(sample["need_pelvis_dir"])], device, torch.bool)
    pi = as_tensor([int(sample["pi"])], device, torch.long)
    end_pi = as_tensor([int(sample["end_pi"])], device, torch.long)
    seq_length = as_tensor([int(sample["seg_len"])], device, torch.long)
    need_pi = as_tensor([bool(sample["need_pi"])], device, torch.bool)
    is_loco = as_tensor([bool(sample["is_loco"])], device, torch.bool)
    is_object = as_tensor([bool(sample["is_object"])], device, torch.bool)
    obj_bps = as_tensor(sample["obj_bps_data"], device)[None]
    object_points = as_tensor(sample["object_points"], device)[None]
    object_reference = as_tensor(sample["obj_rot_mat_ref"], device)[None]
    object_name = str(sample["object_name"])
    rest_vertices = {object_name: as_tensor(sample["object_surface_points"], device)}
    sequence_names = {0: f"audit_{object_name}"}

    started = time.perf_counter()
    samples, _ = sampler.ddim_sample_loop(
        fixed,
        mat,
        scene_flag,
        text_embedding,
        pelvis_goal,
        scene_goal,
        object_goal,
        need_scene,
        need_pelvis,
        pi,
        end_pi,
        seq_length,
        need_pi,
        is_loco,
        is_object,
        obj_bps,
        object_points,
        object_reference,
        rest_vertices,
        sequence_names,
        obj_rot_mat_prefix=None,
        object_only=False,
    )
    elapsed = time.perf_counter() - started
    prediction = samples[-1][0]

    stage1_lower_h = as_tensor(stage1_norm[0], device)
    stage1_upper_h = as_tensor(stage1_norm[1], device)
    stage1_lower_o = as_tensor(stage1_norm[2], device)
    stage1_upper_o = as_tensor(stage1_norm[3], device)
    pred_metric = prediction.clone()
    pred_metric[:, :84] = denormalize_metric(
        prediction[:, :84].reshape(16, 28, 3), stage1_lower_h, stage1_upper_h
    ).flatten(-2)
    pred_metric[:, 216:219] = denormalize_metric(
        prediction[:, 216:219], stage1_lower_o, stage1_upper_o
    )
    pred_native = metric_legacy232_to_native229(pred_metric)
    target_native = metric_legacy232_to_native229(target_metric)
    pred_native[:prefix_frames] = target_native[:prefix_frames]

    contact_valid = as_tensor(sample["contact_valid_mask"], device, torch.bool)
    metrics = evaluate(pred_metric, target_metric, contact_valid, prefix_frames)
    metrics["prefix_max_abs_native229"] = float(
        (pred_native[:prefix_frames] - target_native[:prefix_frames]).abs().max()
    )
    metrics["inference_seconds"] = elapsed

    record = {
        "schema": SCHEMA,
        "state_space": "metric_native229",
        "stage1_state": pred_native.cpu(),
        "target_state": target_native.cpu(),
        "sample_id": str(sample["sample_id"]),
        "sequence_id": str(sample["sequence_id"]),
        "scene_name": str(sample["scene_id"]),
        "object_name": object_name,
        "split": str(selection["split"]),
        "dataset_index": int(selection["dataset_index"]),
        "text": str(sample["text"]),
        "preserve_prefix_frames": prefix_frames,
        "sample_seed": sample_seed,
        "contact_valid_mask": contact_valid.cpu(),
        "hand_pose": torch.as_tensor(sample["hand_pose"], dtype=torch.float32).cpu(),
        "hand_pose_valid_mask": torch.as_tensor(
            sample["hand_pose_valid_mask"], dtype=torch.bool
        ).cpu(),
        "object_rest_points": torch.as_tensor(
            sample["object_surface_points"], dtype=torch.float32
        ).cpu(),
        "object_rest_normals": torch.as_tensor(
            sample["rest_pose_obj_normals"], dtype=torch.float32
        ).cpu(),
        "object_rotation_reference": torch.as_tensor(
            sample["obj_rot_mat_ref"], dtype=torch.float32
        ).cpu(),
        "canonical_to_world": torch.as_tensor(sample["mat"], dtype=torch.float32).cpu(),
        "metrics": metrics,
        "formal_stage2_ready": False,
        "missing_formal_geometry": ["scene_points", "scene_sdf", "object_sdf"],
    }
    result = {
        **selection,
        "sample_seed": sample_seed,
        "text": str(sample["text"]),
        "metrics": metrics,
    }
    return record, result


@torch.no_grad()
def infer_batch(
    dataset: InterWeaveCoarseStageAdapter,
    sampler,
    selections: Sequence[Dict],
    unified_norm: np.ndarray,
    stage1_norm: np.ndarray,
    base_seed: int,
    device: torch.device,
    prefix_frames: int,
) -> tuple[List[Dict], List[Dict]]:
    """Infer one fixed, deterministic batch of heterogeneous Unified windows."""
    prepared = [
        prepare_sample(
            dataset,
            int(selection["dataset_index"]),
            unified_norm,
            stage1_norm,
            device,
        )
        for selection in selections
    ]
    samples = [item[0] for item in prepared]
    targets_normalized = torch.stack([item[1] for item in prepared], dim=0)
    targets_metric = torch.stack([item[2] for item in prepared], dim=0)
    sample_seeds = [
        stable_seed(
            "unified-stage1-rollout",
            base_seed,
            selection["split"],
            selection["sample_id"],
        )
        for selection in selections
    ]
    batch_seed = stable_seed(
        "unified-stage1-fixed-batch-v1",
        base_seed,
        selections[0]["split"],
        *[selection["sample_id"] for selection in selections],
    )
    _seed_everything(batch_seed)

    fixed = targets_normalized[:, :prefix_frames]
    mat = torch.stack([as_tensor(sample["mat"], device) for sample in samples])
    scene_flag = as_tensor(
        [int(sample["scene_flag"]) for sample in samples], device, torch.long
    )
    text_embedding = torch.stack(
        [as_tensor(sample["text_clip_embedding"], device) for sample in samples]
    )
    pelvis_goal = torch.stack(
        [as_tensor(sample["pelvis_goal"], device) for sample in samples]
    )
    scene_goal = torch.stack(
        [as_tensor(sample["scene_goal"], device) for sample in samples]
    )
    object_goal = torch.stack(
        [as_tensor(sample["object_goal"], device) for sample in samples]
    )
    need_scene = as_tensor(
        [bool(sample["need_scene"]) for sample in samples], device, torch.bool
    )
    need_pelvis = as_tensor(
        [bool(sample["need_pelvis_dir"]) for sample in samples], device, torch.bool
    )
    pi = as_tensor([int(sample["pi"]) for sample in samples], device, torch.long)
    end_pi = as_tensor(
        [int(sample["end_pi"]) for sample in samples], device, torch.long
    )
    seq_length = as_tensor(
        [int(sample["seg_len"]) for sample in samples], device, torch.long
    )
    need_pi = as_tensor(
        [bool(sample["need_pi"]) for sample in samples], device, torch.bool
    )
    is_loco = as_tensor(
        [bool(sample["is_loco"]) for sample in samples], device, torch.bool
    )
    is_object = as_tensor(
        [bool(sample["is_object"]) for sample in samples], device, torch.bool
    )
    obj_bps = torch.stack(
        [as_tensor(sample["obj_bps_data"], device) for sample in samples]
    )
    object_points = torch.stack(
        [as_tensor(sample["object_points"], device) for sample in samples]
    )
    object_reference = torch.stack(
        [as_tensor(sample["obj_rot_mat_ref"], device) for sample in samples]
    )[:, None]
    rest_vertices = {}
    for sample in samples:
        object_name = str(sample["object_name"])
        rest_vertices[object_name] = as_tensor(
            sample["object_surface_points"], device
        )
    sequence_names = {
        index: f"audit_{sample['object_name']}" for index, sample in enumerate(samples)
    }

    started = time.perf_counter()
    generated, _ = sampler.ddim_sample_loop(
        fixed,
        mat,
        scene_flag,
        text_embedding,
        pelvis_goal,
        scene_goal,
        object_goal,
        need_scene,
        need_pelvis,
        pi,
        end_pi,
        seq_length,
        need_pi,
        is_loco,
        is_object,
        obj_bps,
        object_points,
        object_reference,
        rest_vertices,
        sequence_names,
        obj_rot_mat_prefix=None,
        object_only=False,
    )
    elapsed = time.perf_counter() - started
    predictions = generated[-1]

    human_lower = as_tensor(stage1_norm[0], device)
    human_upper = as_tensor(stage1_norm[1], device)
    object_lower = as_tensor(stage1_norm[2], device)
    object_upper = as_tensor(stage1_norm[3], device)
    records: List[Dict] = []
    results: List[Dict] = []
    for batch_position, (selection, sample) in enumerate(zip(selections, samples)):
        prediction = predictions[batch_position]
        pred_metric = prediction.clone()
        pred_metric[:, :84] = denormalize_metric(
            prediction[:, :84].reshape(16, 28, 3), human_lower, human_upper
        ).flatten(-2)
        pred_metric[:, 216:219] = denormalize_metric(
            prediction[:, 216:219], object_lower, object_upper
        )
        target_metric = targets_metric[batch_position]
        pred_native = metric_legacy232_to_native229(pred_metric)
        target_native = metric_legacy232_to_native229(target_metric)
        pred_native[:prefix_frames] = target_native[:prefix_frames]

        contact_valid = as_tensor(
            sample["contact_valid_mask"], device, torch.bool
        )
        metrics = evaluate(
            pred_metric, target_metric, contact_valid, prefix_frames
        )
        metrics["prefix_max_abs_native229"] = float(
            (pred_native[:prefix_frames] - target_native[:prefix_frames])
            .abs()
            .max()
        )
        metrics["inference_seconds"] = elapsed / len(selections)
        object_name = str(sample["object_name"])
        object_asset = dataset.unified._load_object(object_name)
        if object_asset is None:
            raise ValueError(f"Unified object asset missing: {object_name}")
        object_normals = torch.as_tensor(
            object_asset["surface_normals_1024"], dtype=torch.float32
        )
        object_rest_points = torch.as_tensor(
            sample["object_surface_points"], dtype=torch.float32
        )
        if object_normals.shape != object_rest_points.shape:
            raise ValueError(
                f"Object point/normal mismatch for {object_name}: "
                f"{object_rest_points.shape} vs {object_normals.shape}"
            )
        record = {
            "schema": "interweave_unified_stage1_rollout_v1",
            "state_space": "metric_native229",
            "stage1_state": pred_native.cpu(),
            "target_state": target_native.cpu(),
            "sample_id": str(sample["sample_id"]),
            "sequence_id": str(sample["sequence_id"]),
            "scene_name": str(sample["scene_id"]),
            "object_name": object_name,
            "split": str(selection["split"]),
            "dataset_index": int(selection["dataset_index"]),
            "text": str(sample["text"]),
            "preserve_prefix_frames": prefix_frames,
            "sample_seed": sample_seeds[batch_position],
            "batch_seed": batch_seed,
            "batch_position": batch_position,
            "batch_size_actual": len(selections),
            "rng_contract": "fixed_batch_v1",
            "contact_valid_mask": contact_valid.cpu(),
            "hand_pose": torch.as_tensor(
                sample["hand_pose"], dtype=torch.float32
            ).cpu(),
            "hand_pose_valid_mask": torch.as_tensor(
                sample["hand_pose_valid_mask"], dtype=torch.bool
            ).cpu(),
            "object_rest_points": object_rest_points.cpu(),
            "object_rest_normals": object_normals.cpu(),
            "object_rotation_reference": torch.as_tensor(
                sample["obj_rot_mat_ref"], dtype=torch.float32
            ).cpu(),
            "canonical_to_world": torch.as_tensor(
                sample["mat"], dtype=torch.float32
            ).cpu(),
            "metrics": metrics,
            "formal_stage2_ready": False,
            "missing_formal_geometry": ["scene_points", "scene_sdf", "object_sdf"],
        }
        result = {
            **selection,
            "sample_seed": sample_seeds[batch_position],
            "batch_seed": batch_seed,
            "batch_position": batch_position,
            "text": str(sample["text"]),
            "metrics": metrics,
        }
        records.append(record)
        results.append(result)
    return records, results


def aggregate_metrics(results: Sequence[Dict]) -> Dict:
    scalar_keys = sorted(
        {
            key
            for result in results
            for key, value in result["metrics"].items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
    )
    means = {}
    for key in scalar_keys:
        values = [
            float(result["metrics"][key])
            for result in results
            if isinstance(result["metrics"].get(key), (int, float))
            and math.isfinite(float(result["metrics"][key]))
        ]
        if values:
            means[key] = float(np.mean(values))
    channel_values = [
        result["metrics"].get("contact_f1_per_channel") for result in results
    ]
    channel_values = [value for value in channel_values if isinstance(value, list)]
    if channel_values:
        means["contact_f1_per_channel"] = np.asarray(channel_values).mean(axis=0).tolist()
    return means


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage-1 audit inference")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("shard-id must be in [0,num-shards)")
    device = torch.device(args.device)
    output_root = Path(args.output_root).resolve()
    shard_summary = output_root / f"shard_{args.shard_id}_summary.json"
    if shard_summary.exists():
        raise FileExistsError(shard_summary)

    datasets = {
        split: build_dataset(args.dataset_root, split, str(device), args.plain_text_overlay)
        for split, count in (("train", args.train_samples), ("val", args.val_samples))
        if count > 0
    }
    selections: List[Dict] = []
    for split, count in (("train", args.train_samples), ("val", args.val_samples)):
        if count <= 0:
            continue
        selections.extend(
            select_unique_sequences(
                datasets[split].unified.windows,
                split=split,
                count=count,
                source=args.source,
                seed=args.seed,
                holdout_scenes=HOLDOUT_SCENES,
            )
        )
    assigned = [
        item for position, item in enumerate(selections) if position % args.num_shards == args.shard_id
    ]
    selection_doc = {
        "schema": SELECTION_SCHEMA,
        "seed": args.seed,
        "source": args.source,
        "requested": {"train": args.train_samples, "val": args.val_samples},
        "holdout_scene_ids": list(HOLDOUT_SCENES),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "records": assigned,
    }
    atomic_json(output_root / f"selection_shard_{args.shard_id}.json", selection_doc)
    if args.selection_only:
        print(f"Selection-only PASS: shard={args.shard_id}, records={len(assigned)}", flush=True)
        return

    checkpoint = str(Path(args.checkpoint).resolve())
    norm_path = str(Path(args.stage1_norm).resolve())
    cfg = compose_model_config(checkpoint, norm_path, args.sampler_steps, str(device))
    validate_checkpoint_contract(cfg)
    model = _init_model_safe(cfg, device)
    _validate_loaded_model_state_keys(cfg, model)
    sampler = hydra.utils.instantiate(cfg.sampler.pelvis)

    stage1_norm = np.load(norm_path).astype(np.float32)
    unified_norm = np.load(Path(args.dataset_root) / "norm.npy").astype(np.float32)
    for dataset in datasets.values():
        set_dataset_norm(dataset, stage1_norm, device)
    active_dataset = next(iter(datasets.values()))
    sampler.set_dataset_and_model(active_dataset, model)

    results = []
    started = time.time()
    for position, selection in enumerate(assigned, start=1):
        dataset = datasets[selection["split"]]
        if sampler.dataset is not dataset:
            sampler.set_dataset_and_model(dataset, model)
        record, result = infer_one(
            dataset,
            sampler,
            selection,
            unified_norm,
            stage1_norm,
            args.seed,
            device,
            args.preserve_prefix_frames,
        )
        destination = (
            output_root
            / "records"
            / selection["split"]
            / f"{safe_name(selection['sample_id'])}__idx{selection['dataset_index']}.pt"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(record, temporary)
        os.replace(temporary, destination)
        result["record_path"] = str(destination)
        result["record_sha256"] = sha256_file(destination)
        results.append(result)
        atomic_json(
            output_root / f"shard_{args.shard_id}_status.json",
            {
                "schema": SCHEMA,
                "status": "running",
                "completed": len(results),
                "assigned": len(assigned),
                "last_sample_id": result["sample_id"],
                "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        )
        print(
            f"[{position}/{len(assigned)}] {selection['split']} {selection['sample_id']} "
            f"upper={result['metrics']['upper_mpjpe_cm']:.2f}cm "
            f"obj={result['metrics']['object_translation_error_cm']:.2f}cm "
            f"contact_f1={result['metrics']['contact_f1']:.3f}",
            flush=True,
        )

    summary = {
        "schema": SCHEMA,
        "status": "complete",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "sample_count": len(results),
        "elapsed_seconds": time.time() - started,
        "checkpoint": {"path": checkpoint, "sha256": sha256_file(checkpoint)},
        "stage1_norm": {"path": norm_path, "sha256": sha256_file(norm_path)},
        "unified_norm": {
            "path": str(Path(args.dataset_root) / "norm.npy"),
            "sha256": sha256_file(Path(args.dataset_root) / "norm.npy"),
        },
        "sampler": {"type": "ddim", "steps": args.sampler_steps},
        "preserve_prefix_frames": args.preserve_prefix_frames,
        "selection": selection_doc,
        "mean_metrics": aggregate_metrics(results),
        "results": results,
    }
    atomic_json(shard_summary, summary)
    atomic_json(
        output_root / f"shard_{args.shard_id}_status.json",
        {
            "schema": SCHEMA,
            "status": "complete",
            "completed": len(results),
            "assigned": len(assigned),
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    print(f"COMPLETE shard={args.shard_id} samples={len(results)} output={shard_summary}", flush=True)


def _record_destination(output_root: Path, selection: Dict) -> Path:
    return (
        output_root
        / "records"
        / selection["split"]
        / f"{safe_name(selection['sample_id'])}__idx{selection['dataset_index']}.pt"
    )


def _load_existing_result(
    path: Path,
    selection: Dict,
    expected_batch_seed: int,
    checkpoint_sha256: str,
) -> Dict:
    record = torch.load(path, map_location="cpu")
    if record.get("schema") != "interweave_unified_stage1_rollout_v1":
        raise ValueError(f"Unexpected rollout schema: {path}")
    if record.get("state_space") != "metric_native229":
        raise ValueError(f"Unexpected state space: {path}")
    if str(record.get("sample_id")) != str(selection["sample_id"]):
        raise ValueError(f"Sample id mismatch: {path}")
    if int(record.get("dataset_index", -1)) != int(selection["dataset_index"]):
        raise ValueError(f"Dataset index mismatch: {path}")
    if int(record.get("batch_seed", -1)) != int(expected_batch_seed):
        raise ValueError(f"Fixed-batch RNG mismatch: {path}")
    provenance = record.get("stage1_provenance", {})
    if provenance.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError(f"Checkpoint provenance mismatch: {path}")
    stage1_state = torch.as_tensor(record["stage1_state"])
    target_state = torch.as_tensor(record["target_state"])
    if stage1_state.shape != (16, 229) or target_state.shape != (16, 229):
        raise ValueError(f"Invalid rollout tensor shape: {path}")
    prefix = int(record.get("preserve_prefix_frames", -1))
    if prefix != 2 or not torch.equal(stage1_state[:prefix], target_state[:prefix]):
        raise ValueError(f"Invalid preserved prefix: {path}")
    return {
        **selection,
        "sample_seed": int(record["sample_seed"]),
        "batch_seed": int(record["batch_seed"]),
        "batch_position": int(record["batch_position"]),
        "text": str(record["text"]),
        "metrics": record["metrics"],
        "record_path": str(path),
        "record_sha256": sha256_file(path),
    }


def run_full(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage-1 rollout inference")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("shard-id must be in [0,num-shards)")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    device = torch.device(args.device)
    output_root = Path(args.output_root).resolve()
    shard_summary = output_root / f"shard_{args.shard_id}_summary.json"
    if shard_summary.exists():
        if not args.resume:
            raise FileExistsError(shard_summary)
        existing_summary = json.loads(shard_summary.read_text(encoding="utf-8"))
        if existing_summary.get("status") != "complete":
            raise ValueError(f"Invalid existing summary: {shard_summary}")
        print(f"RESUME shard already complete: {shard_summary}", flush=True)
        return

    split_counts = {
        "train": args.train_samples,
        "val": args.val_samples,
    }
    active_splits = [
        split
        for split in ("train", "val")
        if args.selection_mode == "all-windows" or split_counts[split] > 0
    ]
    datasets = {
        split: build_dataset(
            args.dataset_root,
            split,
            str(device),
            args.plain_text_overlay,
            batch_size=args.batch_size,
        )
        for split in active_splits
    }
    selections: List[Dict] = []
    selected_counts = {}
    for split in active_splits:
        dataset = datasets[split]
        if args.selection_mode == "all-windows":
            selected = select_all_windows(
                dataset.unified.windows,
                split=split,
                source=args.source,
                holdout_scenes=HOLDOUT_SCENES,
                hand_pose_groups=dataset.unified.hand_pose_index.keys(),
            )
            selected.sort(
                key=lambda item: (
                    item["scene_id"],
                    item["dataset_index"],
                    item["sample_id"],
                )
            )
            if args.max_windows_per_split > 0:
                selected = selected[: args.max_windows_per_split]
        else:
            selected = select_unique_sequences(
                dataset.unified.windows,
                split=split,
                count=split_counts[split],
                source=args.source,
                seed=args.seed,
                holdout_scenes=HOLDOUT_SCENES,
            )
        selected_counts[split] = len(selected)
        selections.extend(selected)
    assigned = [
        item
        for position, item in enumerate(selections)
        if position % args.num_shards == args.shard_id
    ]
    selection_doc = {
        "schema": "interweave_unified_stage1_rollout_selection_v1",
        "selection_mode": args.selection_mode,
        "seed": args.seed,
        "source": args.source,
        "eligible_requires": ["has_object", "has_contact", "has_hand_pose"],
        "selected_counts": selected_counts,
        "holdout_scene_ids": list(HOLDOUT_SCENES),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "batch_size": args.batch_size,
        "records": assigned,
    }
    selection_path = output_root / f"selection_shard_{args.shard_id}.json"
    if selection_path.exists() and args.resume:
        old_selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if old_selection != selection_doc:
            raise ValueError(f"Resume selection contract changed: {selection_path}")
    else:
        atomic_json(selection_path, selection_doc)
    if args.selection_only:
        print(
            f"Selection-only PASS: shard={args.shard_id}, records={len(assigned)}, "
            f"counts={selected_counts}",
            flush=True,
        )
        return

    checkpoint = str(Path(args.checkpoint).resolve())
    norm_path = str(Path(args.stage1_norm).resolve())
    checkpoint_sha = sha256_file(checkpoint)
    stage1_norm_sha = sha256_file(norm_path)
    unified_norm_path = Path(args.dataset_root) / "norm.npy"
    unified_norm_sha = sha256_file(unified_norm_path)
    provenance = {
        "checkpoint_path": checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "stage1_norm_path": norm_path,
        "stage1_norm_sha256": stage1_norm_sha,
        "unified_norm_path": str(unified_norm_path),
        "unified_norm_sha256": unified_norm_sha,
        "sampler": {"type": "ddim", "steps": args.sampler_steps},
        "preserve_prefix_frames": args.preserve_prefix_frames,
        "selection_mode": args.selection_mode,
        "batch_size": args.batch_size,
    }
    cfg = compose_model_config(
        checkpoint,
        norm_path,
        args.sampler_steps,
        str(device),
        batch_size=args.batch_size,
    )
    validate_checkpoint_contract(cfg)
    model = _init_model_safe(cfg, device)
    _validate_loaded_model_state_keys(cfg, model)
    sampler = hydra.utils.instantiate(cfg.sampler.pelvis)
    stage1_norm = np.load(norm_path).astype(np.float32)
    unified_norm = np.load(unified_norm_path).astype(np.float32)
    for dataset in datasets.values():
        set_dataset_norm(dataset, stage1_norm, device)
    active_dataset = next(iter(datasets.values()))
    sampler.set_dataset_and_model(active_dataset, model)

    grouped: Dict[tuple[str, str], List[Dict]] = {}
    for selection in assigned:
        key = (selection["split"], selection["scene_id"])
        grouped.setdefault(key, []).append(selection)
    batches: List[List[Dict]] = []
    for group in grouped.values():
        for start in range(0, len(group), args.batch_size):
            batches.append(group[start : start + args.batch_size])

    results: List[Dict] = []
    inferred_records = 0
    resumed_records = 0
    started = time.time()
    for batch_index, batch in enumerate(batches, start=1):
        split = batch[0]["split"]
        dataset = datasets[split]
        if sampler.dataset is not dataset:
            sampler.set_dataset_and_model(dataset, model)
        expected_batch_seed = stable_seed(
            "unified-stage1-fixed-batch-v1",
            args.seed,
            split,
            *[selection["sample_id"] for selection in batch],
        )
        destinations = [
            _record_destination(output_root, selection) for selection in batch
        ]
        existing_mask = [destination.exists() for destination in destinations]
        if any(existing_mask) and not args.resume:
            raise FileExistsError(
                destinations[existing_mask.index(True)]
            )

        generated_records = generated_results = None
        if not all(existing_mask):
            generated_records, generated_results = infer_batch(
                dataset,
                sampler,
                batch,
                unified_norm,
                stage1_norm,
                args.seed,
                device,
                args.preserve_prefix_frames,
            )
            for record in generated_records:
                record["stage1_provenance"] = provenance

        batch_results = []
        for position, (selection, destination, exists) in enumerate(
            zip(batch, destinations, existing_mask)
        ):
            if exists:
                result = _load_existing_result(
                    destination,
                    selection,
                    expected_batch_seed,
                    checkpoint_sha,
                )
                resumed_records += 1
            else:
                assert generated_records is not None and generated_results is not None
                record = generated_records[position]
                result = generated_results[position]
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                torch.save(record, temporary)
                os.replace(temporary, destination)
                result["record_path"] = str(destination)
                result["record_sha256"] = sha256_file(destination)
                inferred_records += 1
            batch_results.append(result)
        results.extend(batch_results)
        atomic_json(
            output_root / f"shard_{args.shard_id}_status.json",
            {
                "schema": "interweave_unified_stage1_rollout_v1",
                "status": "running",
                "completed": len(results),
                "assigned": len(assigned),
                "batches_completed": batch_index,
                "batches_total": len(batches),
                "inferred_records": inferred_records,
                "resumed_records": resumed_records,
                "last_sample_id": batch[-1]["sample_id"],
                "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        )
        mean_seconds = float(
            np.mean([item["metrics"]["inference_seconds"] for item in batch_results])
        )
        print(
            f"[batch {batch_index}/{len(batches)}] split={split} "
            f"size={len(batch)} completed={len(results)}/{len(assigned)} "
            f"seconds_per_sample={mean_seconds:.3f}",
            flush=True,
        )

    summary = {
        "schema": "interweave_unified_stage1_rollout_v1",
        "status": "complete",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "sample_count": len(results),
        "elapsed_seconds": time.time() - started,
        "inferred_records": inferred_records,
        "resumed_records": resumed_records,
        "max_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "stage1": provenance,
        "selection": {
            "path": str(selection_path),
            "sha256": sha256_file(selection_path),
        },
        "mean_metrics": aggregate_metrics(results),
        "results": results,
    }
    atomic_json(shard_summary, summary)
    atomic_json(
        output_root / f"shard_{args.shard_id}_status.json",
        {
            "schema": "interweave_unified_stage1_rollout_v1",
            "status": "complete",
            "completed": len(results),
            "assigned": len(assigned),
            "inferred_records": inferred_records,
            "resumed_records": resumed_records,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    print(
        f"COMPLETE shard={args.shard_id} samples={len(results)} "
        f"inferred={inferred_records} resumed={resumed_records} "
        f"output={shard_summary}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--plain-text-overlay", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage1-norm", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--train-samples", type=int, default=400)
    parser.add_argument("--val-samples", type=int, default=100)
    parser.add_argument(
        "--selection-mode",
        default="unique-sequences",
        choices=("unique-sequences", "all-windows"),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-windows-per-split", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--source", default="omomo_occ", choices=("omomo_occ",))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler-steps", type=int, default=50, choices=(50,))
    parser.add_argument("--preserve-prefix-frames", type=int, default=2, choices=(2,))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--selection-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_full(parse_args())
