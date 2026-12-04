#!/usr/bin/env python3
"""Search rigid Y-up placements of swept motion occupancy in 3-D scenes.

This is a deliberately inspectable first-stage searcher.  It uses three
height-band projections for fast candidate generation, then checks the full
human and object sparse occupancy against the 3-D scene volume.  Scene floor
layers are support, not obstacles.  No motion-envelope dilation is applied.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.signal import correlate
from scipy.spatial.transform import Rotation


DATA_ROOT = Path(os.environ.get("INTERWEAVE_DATA_ROOT", "/path/to/InterWeave-data"))
INTERACT_ROOT = Path(os.environ.get("INTERACT_ROOT", "/path/to/InterAct"))
DEFAULT_OCC_ROOT = DATA_ROOT / "motion_occ_002/interact/omomo_correct_v2"
DEFAULT_MOTION_ROOT = (
    DATA_ROOT / "motion/interact/omomo_correct_v2/sequences_canonical"
)
DEFAULT_OBJECT_ROOT = INTERACT_ROOT / "omomo_correct_v2/objects"
DEFAULT_SCENE_ROOT = DATA_ROOT / "scene/coarse_stage"
DEFAULT_OUTPUT_ROOT = DATA_ROOT / "placements/occ_search_all_002_54"
HEIGHT_BANDS = ((0.08, 0.50), (0.50, 1.20), (1.20, 2.40))


def scalar_string(value: Any) -> str:
    array = np.asarray(value)
    return str(array.item() if array.ndim == 0 else array.reshape(-1)[0])


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def load_scene(path: Path) -> np.ndarray:
    array = np.load(path, mmap_mode="r")
    if array.ndim != 3:
        raise ValueError(f"Expected 3-D scene, got {array.shape}: {path}")
    occupancy = array < 0 if np.issubdtype(array.dtype, np.floating) else array.astype(bool)
    return np.asarray(occupancy, dtype=bool)


def resolve_object_mesh(object_root: Path, object_name: str) -> Path:
    directory = object_root / object_name
    preferred = directory / f"{object_name}.obj"
    if preferred.is_file():
        return preferred
    candidates = sorted(directory.glob("*.obj"))
    if not candidates:
        raise FileNotFoundError(f"No OBJ mesh found under {directory}")
    return candidates[0]


def motion_anchor(motion_dir: Path, object_root: Path) -> tuple[np.ndarray, str]:
    object_data = load_npz(motion_dir / "object.npz")
    object_name = scalar_string(object_data["name"])
    mesh = trimesh.load(resolve_object_mesh(object_root, object_name), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    rotation = Rotation.from_rotvec(np.asarray(object_data["angles"])[0]).as_matrix()
    vertices = vertices @ rotation.T + np.asarray(object_data["trans"])[0]
    bottom = float(vertices[:, 1].min())
    bottom_vertices = vertices[vertices[:, 1] <= bottom + 0.03]
    if not len(bottom_vertices):
        bottom_vertices = vertices[np.argsort(vertices[:, 1])[: max(1, len(vertices) // 100)]]
    return np.asarray([bottom_vertices[:, 0].mean(), 0.0, bottom_vertices[:, 2].mean()]), object_name


def rotate_xz(points: np.ndarray, yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.empty((len(points), 2), dtype=np.float64)
    result[:, 0] = cosine * points[:, 0] + sine * points[:, 1]
    result[:, 1] = -sine * points[:, 0] + cosine * points[:, 1]
    return result


def unique_offsets(points_xz: np.ndarray, voxel_size: float) -> np.ndarray:
    offsets = np.rint(points_xz / voxel_size).astype(np.int32)
    return np.unique(offsets, axis=0)


def kernel_from_offsets(offsets: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    if not len(offsets):
        return np.zeros((1, 1), dtype=np.float32), (0, 0)
    half_x = int(np.max(np.abs(offsets[:, 0])))
    half_z = int(np.max(np.abs(offsets[:, 1])))
    kernel = np.zeros((2 * half_x + 1, 2 * half_z + 1), dtype=np.float32)
    kernel[offsets[:, 0] + half_x, offsets[:, 1] + half_z] = 1.0
    return kernel, (half_x, half_z)


def correlation(scene_map: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    kernel, _ = kernel_from_offsets(offsets)
    return correlate(scene_map.astype(np.float32), kernel, mode="same", method="fft")


def perception_window_map(
    scene: np.ndarray,
    voxel_size: float,
    lower_y: float,
    size: float,
) -> tuple[np.ndarray, tuple[int, int], int]:
    """Return voxel counts in an axis-aligned perception crop at every XZ center."""
    side = max(1, int(round(size / voxel_size)))
    y0 = max(0, int(round(lower_y / voxel_size)))
    y1 = min(scene.shape[1], y0 + side)
    vertical_counts = scene[:, y0:y1, :].sum(axis=1, dtype=np.int32)
    kernel = np.ones((side, side), dtype=np.float32)
    counts = correlate(
        vertical_counts.astype(np.float32), kernel, mode="same", method="fft"
    )
    return np.maximum(np.rint(counts), 0).astype(np.int32), (y0, y1), side


def directional_quadrant_map(
    scene_surface: np.ndarray,
    y_indices: tuple[int, int],
    side: int,
    min_quadrant_voxels: int,
) -> np.ndarray:
    """Coarse count of occupied XZ quadrants around every crop center."""
    y0, y1 = y_indices
    vertical_counts = scene_surface[:, y0:y1, :].sum(axis=1, dtype=np.int32)
    split = side // 2
    active = np.zeros(vertical_counts.shape, dtype=np.int16)
    for x_slice, z_slice in (
        (slice(0, split), slice(0, split)),
        (slice(0, split), slice(split, side)),
        (slice(split, side), slice(0, split)),
        (slice(split, side), slice(split, side)),
    ):
        kernel = np.zeros((side, side), dtype=np.float32)
        kernel[x_slice, z_slice] = 1.0
        counts = correlate(
            vertical_counts.astype(np.float32), kernel, mode="same", method="fft"
        )
        active += np.rint(counts).astype(np.int32) >= min_quadrant_voxels
    return active


def perception_metrics(
    root_translations: np.ndarray,
    anchor_motion: np.ndarray,
    center: tuple[int, int],
    yaw: float,
    window_counts: np.ndarray,
    side: int,
    voxel_size: float,
    min_voxels: int,
    scene_surface: np.ndarray,
    y_indices: tuple[int, int],
    min_sector_voxels: int,
    min_directional_sectors: int,
    min_directional_entropy: float,
    min_scattering: float,
    geometry_cache: dict[tuple[int, int], tuple[int, float, float]],
) -> dict[str, Any]:
    local = root_translations[:, (0, 2)] - anchor_motion[None, (0, 2)]
    offsets = np.rint(rotate_xz(local, yaw) / voxel_size).astype(np.int32)
    centers = offsets + np.asarray(center, dtype=np.int32)[None]
    # correlate(..., mode="same") treats even kernels asymmetrically. These
    # bounds match its fully supported interior and reject truncated crops.
    left = side // 2
    right = side - left - 1
    valid = (
        (centers[:, 0] >= left)
        & (centers[:, 0] < window_counts.shape[0] - right)
        & (centers[:, 1] >= left)
        & (centers[:, 1] < window_counts.shape[1] - right)
    )
    counts = np.zeros(len(centers), dtype=np.int32)
    ids = np.flatnonzero(valid)
    if len(ids):
        counts[ids] = window_counts[centers[ids, 0], centers[ids, 1]]
    perceived = valid & (counts >= min_voxels)
    active_sectors = np.zeros(len(centers), dtype=np.int16)
    entropies = np.zeros(len(centers), dtype=np.float32)
    scatterings = np.zeros(len(centers), dtype=np.float32)
    y0, y1 = y_indices
    for frame_id in ids:
        key = (int(centers[frame_id, 0]), int(centers[frame_id, 1]))
        cached = geometry_cache.get(key)
        if cached is None:
            cx, cz = key
            x0, x1 = cx - left, cx + right + 1
            z0, z1 = cz - left, cz + right + 1
            local_points = np.argwhere(scene_surface[x0:x1, y0:y1, z0:z1])
            if len(local_points):
                dx = local_points[:, 0].astype(np.float64) - left
                dz = local_points[:, 2].astype(np.float64) - left
                angles = np.mod(np.arctan2(dz, dx), 2.0 * np.pi)
                bins = np.floor(angles / (2.0 * np.pi / 8.0)).astype(np.int32)
                sector_counts = np.bincount(bins, minlength=8)
                sectors = int(np.sum(sector_counts >= min_sector_voxels))
                probabilities = sector_counts[sector_counts > 0] / sector_counts.sum()
                entropy = float(
                    -np.sum(probabilities * np.log(probabilities)) / np.log(8.0)
                )
                if len(local_points) >= 3:
                    covariance = np.cov(local_points.astype(np.float64), rowvar=False)
                    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
                    scattering = float(eigenvalues[0] / max(eigenvalues[-1], 1e-12))
                else:
                    scattering = 0.0
            else:
                sectors, entropy, scattering = 0, 0.0, 0.0
            cached = (sectors, entropy, scattering)
            geometry_cache[key] = cached
        active_sectors[frame_id], entropies[frame_id], scatterings[frame_id] = cached
    directional = (
        (active_sectors >= min_directional_sectors)
        & (entropies >= min_directional_entropy)
    )
    nonplanar = scatterings >= min_scattering
    rich = perceived & directional & nonplanar
    longest_empty = current = 0
    for value in perceived:
        current = 0 if value else current + 1
        longest_empty = max(longest_empty, current)
    return {
        "frames": int(len(counts)),
        "coverage": float(perceived.mean()) if len(perceived) else 0.0,
        "perceived_frames": int(perceived.sum()),
        "min_voxels": int(counts.min()) if len(counts) else 0,
        "mean_voxels": float(counts.mean()) if len(counts) else 0.0,
        "max_voxels": int(counts.max()) if len(counts) else 0,
        "out_of_bounds_frames": int((~valid).sum()),
        "longest_empty_run": int(longest_empty),
        "directional_coverage": float(directional.mean()) if len(directional) else 0.0,
        "nonplanar_coverage": float(nonplanar.mean()) if len(nonplanar) else 0.0,
        "rich_coverage": float(rich.mean()) if len(rich) else 0.0,
        "min_active_sectors": int(active_sectors.min()) if len(active_sectors) else 0,
        "mean_active_sectors": float(active_sectors.mean()) if len(active_sectors) else 0.0,
        "mean_directional_entropy": float(entropies.mean()) if len(entropies) else 0.0,
        "mean_scattering": float(scatterings.mean()) if len(scatterings) else 0.0,
    }


def transformed_scene_indices(
    points: np.ndarray,
    anchor_motion: np.ndarray,
    center: tuple[int, int],
    yaw: float,
    scene_shape: tuple[int, int, int],
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_xz = points[:, (0, 2)] - anchor_motion[None, (0, 2)]
    rotated = rotate_xz(local_xz, yaw)
    nx, ny, nz = scene_shape
    anchor_scene = np.asarray(
        [
            (center[0] - 0.5 * (nx - 1)) * voxel_size,
            0.0,
            (center[1] - 0.5 * (nz - 1)) * voxel_size,
        ],
        dtype=np.float64,
    )
    world = np.empty_like(points, dtype=np.float64)
    world[:, 0] = rotated[:, 0] + anchor_scene[0]
    world[:, 1] = points[:, 1]
    world[:, 2] = rotated[:, 1] + anchor_scene[2]
    indices = np.rint(
        np.column_stack(
            (
                world[:, 0] / voxel_size + 0.5 * (nx - 1),
                world[:, 1] / voxel_size,
                world[:, 2] / voxel_size + 0.5 * (nz - 1),
            )
        )
    ).astype(np.int32)
    shape = np.asarray(scene_shape, dtype=np.int32)
    valid = np.all((indices >= 0) & (indices < shape), axis=1)
    return indices, valid, anchor_scene


def exact_metrics(
    points: np.ndarray,
    obstacle: np.ndarray,
    anchor_motion: np.ndarray,
    center: tuple[int, int],
    yaw: float,
    voxel_size: float,
) -> dict[str, Any]:
    indices, valid, anchor_scene = transformed_scene_indices(
        points, anchor_motion, center, yaw, obstacle.shape, voxel_size
    )
    shape = np.asarray(obstacle.shape, dtype=np.int32)
    # LINGO/CoarseStage scenes are vertically cropped at 2 m. Geometry above that
    # crop is unknown rather than occupied, so keep it auditable but do not
    # reject an otherwise valid placement. All lateral and lower-bound exits
    # remain hard out-of-bounds failures.
    above_scene = (
        (indices[:, 1] >= shape[1])
        & (indices[:, 0] >= 0) & (indices[:, 0] < shape[0])
        & (indices[:, 2] >= 0) & (indices[:, 2] < shape[2])
    )
    hard_out_of_bounds = (~valid) & (~above_scene)
    collision = np.zeros(len(points), dtype=bool)
    valid_ids = np.flatnonzero(valid)
    if len(valid_ids):
        coord = indices[valid_ids]
        collision[valid_ids] = obstacle[coord[:, 0], coord[:, 1], coord[:, 2]]
    return {
        "total": int(len(points)),
        "collision": int(collision.sum()),
        "collision_ratio": float(collision.mean()) if len(points) else 0.0,
        "out_of_bounds": int(hard_out_of_bounds.sum()),
        "out_of_bounds_ratio": float(hard_out_of_bounds.mean()) if len(points) else 0.0,
        "above_scene": int(above_scene.sum()),
        "above_scene_ratio": float(above_scene.mean()) if len(points) else 0.0,
        "anchor_scene": anchor_scene.tolist(),
    }


def select_centers(
    collision_map: np.ndarray,
    support_map: np.ndarray,
    valid: np.ndarray,
    perception_counts: np.ndarray,
    direction_counts: np.ndarray,
    per_yaw: int,
    nms_radius: int,
) -> list[tuple[int, int]]:
    coords = np.argwhere(valid)
    if not len(coords):
        return []
    collisions = collision_map[coords[:, 0], coords[:, 1]]
    supports = support_map[coords[:, 0], coords[:, 1]]
    perceptions = perception_counts[coords[:, 0], coords[:, 1]]
    directions = direction_counts[coords[:, 0], coords[:, 1]]
    # Feasibility first, then prefer candidates that actually perceive scene
    # geometry instead of maximizing empty-space clearance.
    order = np.lexsort((-perceptions, -directions, -supports, collisions))
    selected: list[tuple[int, int]] = []
    for index in order:
        center = (int(coords[index, 0]), int(coords[index, 1]))
        if any((center[0] - old[0]) ** 2 + (center[1] - old[1]) ** 2 < nms_radius**2 for old in selected):
            continue
        selected.append(center)
        if len(selected) >= per_yaw:
            break
    return selected


def search_motion(args: argparse.Namespace, motion_name: str, scene_paths: list[Path]) -> dict[str, Any]:
    occ_path = args.occ_root / f"{motion_name}.npz"
    occ = load_npz(occ_path)
    origin = np.asarray(occ["origin"], dtype=np.float64)
    motion_voxel_size = float(np.asarray(occ["voxel_size"]).item())
    scene_voxel_size = float(args.scene_voxel_size)
    # Motion OCC and scene OCC are independent metric grids.  OMOMO is sampled
    # at 4 cm, whereas the LINGO/CoarseStage (300, 100, 400) scenes span
    # [-3, 3] x [0, 2] x [-4, 4] metres and therefore use 2 cm voxels.
    human_points = origin + (np.asarray(occ["human_indices"], dtype=np.float64) + 0.5) * motion_voxel_size
    object_points = origin + (np.asarray(occ["object_indices"], dtype=np.float64) + 0.5) * motion_voxel_size
    union_points = origin + (np.asarray(occ["union_indices"], dtype=np.float64) + 0.5) * motion_voxel_size
    anchor_motion, object_name = motion_anchor(args.motion_root / motion_name, args.object_root)
    human_motion = load_npz(args.motion_root / motion_name / "human.npz")
    root_translations = np.asarray(human_motion["trans"], dtype=np.float64)
    local_union_xz = union_points[:, (0, 2)] - anchor_motion[None, (0, 2)]
    bottom_limit = max(0.08, float(np.percentile(union_points[:, 1], 2.0) + 0.06))
    support_points = union_points[union_points[:, 1] <= bottom_limit]
    local_support_xz = support_points[:, (0, 2)] - anchor_motion[None, (0, 2)]
    yaws = np.deg2rad(np.arange(0.0, 360.0, args.yaw_step))
    all_candidates: list[dict[str, Any]] = []

    for scene_index, scene_path in enumerate(scene_paths, start=1):
        scene = load_scene(scene_path)
        scene_surface = scene & ~binary_erosion(scene)
        obstacle = scene.copy()
        obstacle[:, : args.floor_layers, :] = False
        floor_mask = np.any(scene[:, : args.floor_layers, :], axis=1)
        obstacle_2d = np.any(obstacle, axis=1)
        clearance = distance_transform_edt(~obstacle_2d)
        perception_map, perception_y_indices, perception_side = perception_window_map(
            scene_surface,
            scene_voxel_size,
            args.perception_lower_y,
            args.perception_size,
        )
        direction_map = directional_quadrant_map(
            scene_surface,
            perception_y_indices,
            perception_side,
            args.min_quadrant_voxels,
        )
        geometry_cache: dict[tuple[int, int], tuple[int, float, float]] = {}
        scene_band_maps = []
        for lower, upper in HEIGHT_BANDS:
            lo = max(args.floor_layers, int(math.floor(lower / scene_voxel_size)))
            hi = min(scene.shape[1], int(math.ceil(upper / scene_voxel_size)) + 1)
            scene_band_maps.append(np.any(obstacle[:, lo:hi, :], axis=1))

        for yaw in yaws:
            rotated_union = rotate_xz(local_union_xz, float(yaw))
            all_offsets = unique_offsets(rotated_union, scene_voxel_size)
            collision_map = np.zeros(scene.shape[::2], dtype=np.float32)
            for (lower, upper), scene_band in zip(HEIGHT_BANDS, scene_band_maps):
                band_points = union_points[(union_points[:, 1] >= lower) & (union_points[:, 1] < upper)]
                local = band_points[:, (0, 2)] - anchor_motion[None, (0, 2)]
                offsets = unique_offsets(rotate_xz(local, float(yaw)), scene_voxel_size)
                if len(offsets):
                    collision_map += correlation(scene_band, offsets)

            support_offsets = unique_offsets(rotate_xz(local_support_xz, float(yaw)), scene_voxel_size)
            support_counts = correlation(floor_mask, support_offsets)
            # FFT correlation can overshoot by ~1e-7 around exact integer counts.
            support_map = np.clip(
                support_counts / max(1, len(support_offsets)), 0.0, 1.0
            )
            min_x, min_z = all_offsets.min(axis=0)
            max_x, max_z = all_offsets.max(axis=0)
            valid = np.zeros(scene.shape[::2], dtype=bool)
            x0, x1 = max(0, -int(min_x)), min(scene.shape[0], scene.shape[0] - int(max_x))
            z0, z1 = max(0, -int(min_z)), min(scene.shape[2], scene.shape[2] - int(max_z))
            if x1 > x0 and z1 > z0:
                valid[x0:x1, z0:z1] = True
            valid &= support_map >= args.min_support
            centers = select_centers(
                collision_map, support_map, valid, perception_map,
                direction_map,
                args.per_yaw, args.nms_radius,
            )
            for center in centers:
                human = exact_metrics(
                    human_points, obstacle, anchor_motion, center, float(yaw), scene_voxel_size
                )
                obj = exact_metrics(
                    object_points, obstacle, anchor_motion, center, float(yaw), scene_voxel_size
                )
                support = float(support_map[center])
                perception = perception_metrics(
                    root_translations,
                    anchor_motion,
                    center,
                    float(yaw),
                    perception_map,
                    perception_side,
                    scene_voxel_size,
                    args.min_perception_voxels,
                    scene_surface,
                    perception_y_indices,
                    args.min_sector_voxels,
                    args.min_directional_sectors,
                    args.min_directional_entropy,
                    args.min_scattering,
                    geometry_cache,
                )
                accepted = (
                    human["collision_ratio"] <= args.max_human_collision
                    and obj["collision_ratio"] <= args.max_object_collision
                    and human["out_of_bounds"] == 0
                    and obj["out_of_bounds"] == 0
                    and support >= args.min_support
                    and perception["coverage"] >= args.min_perception_coverage
                    and perception["directional_coverage"] >= args.min_rich_coverage
                    and perception["nonplanar_coverage"] >= args.min_rich_coverage
                    and perception["rich_coverage"] >= args.min_rich_coverage
                    and perception["out_of_bounds_frames"] == 0
                )
                anchor_scene = human.pop("anchor_scene")
                obj.pop("anchor_scene")
                yaw_value = float(yaw)
                cosine, sine = math.cos(yaw_value), math.sin(yaw_value)
                rotated_anchor = np.asarray(
                    [
                        cosine * anchor_motion[0] + sine * anchor_motion[2],
                        0.0,
                        -sine * anchor_motion[0] + cosine * anchor_motion[2],
                    ]
                )
                translation = np.asarray(anchor_scene) - rotated_anchor
                score = (
                    1000.0 * (human["collision_ratio"] + obj["collision_ratio"])
                    + 100.0 * (human["out_of_bounds_ratio"] + obj["out_of_bounds_ratio"])
                    + 10.0 * (1.0 - support)
                    + 10.0 * (1.0 - perception["coverage"])
                    + 5.0 * (1.0 - perception["rich_coverage"])
                    - 0.5 * perception["mean_directional_entropy"]
                    - 0.5 * perception["mean_scattering"]
                )
                all_candidates.append(
                    {
                        "scene_id": scene_path.stem,
                        "scene_path": str(scene_path),
                        "yaw": yaw_value,
                        "yaw_degrees": float(np.rad2deg(yaw_value)),
                        "center_index_xz": list(center),
                        "anchor_motion": anchor_motion.tolist(),
                        "anchor_scene": anchor_scene,
                        "translation": translation.tolist(),
                        "support_ratio": support,
                        "clearance_2d_m": float(clearance[center] * scene_voxel_size),
                        "perception": perception,
                        "perception_y_indices": list(perception_y_indices),
                        "coarse_collision": int(round(float(collision_map[center]))),
                        "human": human,
                        "object": obj,
                        "accepted": bool(accepted),
                        "score": float(score),
                    }
                )
        print(
            f"  [{scene_index}/{len(scene_paths)}] {scene_path.stem}: "
            f"candidates={len(all_candidates)}",
            flush=True,
        )

    all_candidates.sort(key=lambda item: (not item["accepted"], item["score"]))
    kept = all_candidates[: args.keep]
    for rank, candidate in enumerate(kept):
        candidate["rank"] = rank
    return {
        "format_version": 2,
        "motion_id": motion_name,
        "object_name": object_name,
        "motion_occ_path": str(occ_path),
        "motion_path": str(args.motion_root / motion_name),
        "motion_voxel_size": motion_voxel_size,
        "scene_voxel_size": scene_voxel_size,
        "dilation_voxels": 0,
        "height_bands": HEIGHT_BANDS,
        "parameters": {
            "yaw_step": args.yaw_step,
            "floor_layers": args.floor_layers,
            "min_support": args.min_support,
            "max_human_collision": args.max_human_collision,
            "max_object_collision": args.max_object_collision,
            "perception_size": args.perception_size,
            "perception_lower_y": args.perception_lower_y,
            "min_perception_voxels": args.min_perception_voxels,
            "min_perception_coverage": args.min_perception_coverage,
            "min_quadrant_voxels": args.min_quadrant_voxels,
            "min_sector_voxels": args.min_sector_voxels,
            "min_directional_sectors": args.min_directional_sectors,
            "min_directional_entropy": args.min_directional_entropy,
            "min_scattering": args.min_scattering,
            "min_rich_coverage": args.min_rich_coverage,
            "per_yaw": args.per_yaw,
            "keep": args.keep,
        },
        "searched_scenes": len(scene_paths),
        "raw_candidates": len(all_candidates),
        "accepted_candidates": sum(candidate["accepted"] for candidate in all_candidates),
        "candidates": kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search collision-free placements of custom motions in occupancy scenes."
    )
    parser.add_argument("--occ-root", type=Path, default=DEFAULT_OCC_ROOT)
    parser.add_argument("--motion-root", type=Path, default=DEFAULT_MOTION_ROOT)
    parser.add_argument("--object-root", type=Path, default=DEFAULT_OBJECT_ROOT)
    parser.add_argument("--scene-root", type=Path, default=DEFAULT_SCENE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--motion", action="append", default=[])
    parser.add_argument("--motion-limit", type=int, default=2)
    parser.add_argument("--scene-limit", type=int, default=0)
    parser.add_argument("--scene-voxel-size", type=float, default=0.02)
    parser.add_argument("--yaw-step", type=float, default=30.0)
    parser.add_argument("--floor-layers", type=int, default=4)
    parser.add_argument("--min-support", type=float, default=0.60)
    parser.add_argument("--max-human-collision", type=float, default=0.002)
    parser.add_argument("--max-object-collision", type=float, default=0.001)
    parser.add_argument("--perception-size", type=float, default=1.20)
    parser.add_argument("--perception-lower-y", type=float, default=0.20)
    parser.add_argument("--min-perception-voxels", type=int, default=80)
    parser.add_argument("--min-perception-coverage", type=float, default=1.0)
    parser.add_argument("--min-quadrant-voxels", type=int, default=40)
    parser.add_argument("--min-sector-voxels", type=int, default=20)
    parser.add_argument("--min-directional-sectors", type=int, default=3)
    parser.add_argument("--min-directional-entropy", type=float, default=0.35)
    parser.add_argument("--min-scattering", type=float, default=0.01)
    parser.add_argument("--min-rich-coverage", type=float, default=0.60)
    parser.add_argument("--per-yaw", type=int, default=12)
    parser.add_argument("--keep", type=int, default=30)
    parser.add_argument("--nms-radius", type=int, default=20)
    args = parser.parse_args()

    for name in ("occ_root", "motion_root", "object_root", "scene_root", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.motion:
        motions = args.motion
    else:
        motions = [path.stem for path in sorted(args.occ_root.glob("*.npz"))[: args.motion_limit]]
    scene_paths = sorted(args.scene_root.glob("*.npy"))
    if args.scene_limit > 0:
        scene_paths = scene_paths[: args.scene_limit]
    if not motions or not scene_paths:
        raise FileNotFoundError("No motion OCC or scene files found")
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    started = time.time()
    for index, motion in enumerate(motions, start=1):
        print(f"[{index}/{len(motions)}] Searching {motion} in {len(scene_paths)} scenes", flush=True)
        result = search_motion(args, motion, scene_paths)
        output = args.output_root / f"{motion}.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        summaries.append(
            {
                "motion_id": motion,
                "object_name": result["object_name"],
                "raw_candidates": result["raw_candidates"],
                "accepted_candidates": result["accepted_candidates"],
                "kept": len(result["candidates"]),
                "output": str(output),
            }
        )
        print(
            f"  saved={output}, accepted={result['accepted_candidates']}, "
            f"kept={len(result['candidates'])}",
            flush=True,
        )
    summary = {
        "elapsed_seconds": time.time() - started,
        "motions": summaries,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
