#!/usr/bin/env python3
"""Precompute shared metric SDF assets for InterWeave Stage-2.

The Unified dataset stores static scenes as boolean occupancy grids and objects
as meshes.  Stage-2 needs differentiable signed distances, but those volumes
must be stored once per scene/object rather than copied into every rollout.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import trimesh


GEOMETRY_SCHEMA = "interweave_stage2_geometry_v1"
SDF_VALUE_SPACE = "metric_meters"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def atomic_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def signed_distance_from_occupancy(
    occupancy: np.ndarray, sampling: Tuple[float, float, float]
) -> np.ndarray:
    """Return positive-free/negative-occupied signed distance in metres."""
    occupancy = np.asarray(occupancy, dtype=bool)
    outside = distance_transform_edt(~occupancy, sampling=sampling).astype(np.float32)
    inside = distance_transform_edt(occupancy, sampling=sampling).astype(np.float32)
    outside -= inside
    if not np.isfinite(outside).all():
        raise ValueError("SDF contains non-finite values")
    if not np.any(outside < 0.0) or not np.any(outside > 0.0):
        raise ValueError("SDF must contain both occupied and free voxels")
    return outside


def deterministic_subsample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    indices = np.linspace(0, len(points) - 1, maximum, dtype=np.int64)
    return points[indices]


def scene_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    name = str(job["name"])
    source = Path(job["source"])
    sdf_path = Path(job["sdf_path"])
    points_path = Path(job["points_path"])
    lower = np.asarray(job["lower"], dtype=np.float32)
    upper = np.asarray(job["upper"], dtype=np.float32)
    expected_shape = tuple(int(x) for x in job["shape"])
    occupancy = np.load(source, mmap_mode="r")
    if occupancy.shape != expected_shape or occupancy.dtype != np.bool_:
        raise ValueError(f"Unexpected scene occupancy contract for {name}: {occupancy.shape}")
    spacing = (upper - lower) / np.asarray(expected_shape, dtype=np.float32)
    sdf = signed_distance_from_occupancy(occupancy, tuple(float(x) for x in spacing))

    surface = occupancy & ~binary_erosion(occupancy)
    surface_indices = np.argwhere(surface)
    if not len(surface_indices):
        raise ValueError(f"Scene has no occupied surface voxels: {name}")
    points = lower + (surface_indices.astype(np.float32) + 0.5) * spacing
    points = deterministic_subsample(points, int(job["max_surface_points"]))
    center_lower = lower + 0.5 * spacing
    center_upper = upper - 0.5 * spacing

    atomic_save_npy(sdf_path, sdf.astype(np.float16))
    atomic_save_npy(points_path, points.astype(np.float32))
    metadata = {
        "coordinate_frame": "world",
        "sdf_path": os.path.relpath(sdf_path, Path(job["output_root"])),
        "sdf_sha256": sha256_file(sdf_path),
        "sdf_shape": list(expected_shape),
        "sdf_dtype": "float16",
        "sdf_centroid": ((center_lower + center_upper) * 0.5).tolist(),
        "sdf_extents": (center_upper - center_lower).tolist(),
        "scene_points_path": os.path.relpath(points_path, Path(job["output_root"])),
        "scene_points_sha256": sha256_file(points_path),
        "scene_points_count": int(len(points)),
        "source_path": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "source_grid_lower": lower.tolist(),
        "source_grid_upper": upper.tolist(),
        "voxel_spacing_m": spacing.tolist(),
        "negative_voxels": int(np.count_nonzero(sdf < 0.0)),
        "positive_voxels": int(np.count_nonzero(sdf > 0.0)),
    }
    return name, metadata


def object_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    name = str(job["name"])
    source = Path(job["source"])
    sdf_path = Path(job["sdf_path"])
    resolution = int(job["resolution"])
    with np.load(source) as asset:
        vertices = np.asarray(asset["vertices"], dtype=np.float64)
        faces = np.asarray(asset["faces"], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    raw_extents = vertices.max(axis=0) - vertices.min(axis=0)
    longest = float(raw_extents.max())
    padding = max(float(job["padding_m"]), longest * float(job["padding_fraction"]))
    grid_extent = longest + 2.0 * padding
    pitch = grid_extent / float(resolution - 1)
    centroid = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    extents = np.full(3, grid_extent, dtype=np.float64)
    lower = centroid - 0.5 * extents

    voxels = mesh.voxelized(pitch).fill()
    voxel_points = np.asarray(voxels.points, dtype=np.float64)
    indices = np.rint((voxel_points - lower) / pitch).astype(np.int64)
    valid = ((indices >= 0) & (indices < resolution)).all(axis=1)
    indices = indices[valid]
    occupancy = np.zeros((resolution, resolution, resolution), dtype=bool)
    occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    if not occupancy.any():
        raise ValueError(f"Object voxelization is empty: {name}")
    sdf = signed_distance_from_occupancy(
        occupancy, (float(pitch), float(pitch), float(pitch))
    )
    atomic_save_npy(sdf_path, sdf.astype(np.float16))
    metadata = {
        "coordinate_frame": "object_local",
        "sdf_path": os.path.relpath(sdf_path, Path(job["output_root"])),
        "sdf_sha256": sha256_file(sdf_path),
        "sdf_shape": [resolution, resolution, resolution],
        "sdf_dtype": "float16",
        "sdf_centroid": centroid.astype(np.float32).tolist(),
        "sdf_extents": extents.astype(np.float32).tolist(),
        "source_path": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "mesh_watertight": bool(mesh.is_watertight),
        "mesh_winding_consistent": bool(mesh.is_winding_consistent),
        "voxel_pitch_m": float(pitch),
        "occupied_voxels": int(np.count_nonzero(occupancy)),
        "negative_voxels": int(np.count_nonzero(sdf < 0.0)),
        "positive_voxels": int(np.count_nonzero(sdf > 0.0)),
    }
    return name, metadata


def required_assets(selection_root: Path) -> Tuple[list[str], list[str]]:
    scenes, objects = set(), set()
    selection_paths = sorted(selection_root.glob("selection_shard_*.json"))
    if not selection_paths:
        raise FileNotFoundError(f"No selection_shard_*.json in {selection_root}")
    for path in selection_paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        for record in value.get("records", []):
            scenes.add(str(record["scene_id"]))
            objects.add(str(record["object_name"]))
    return sorted(scenes), sorted(objects)


def run_jobs(
    function, jobs: Iterable[Dict[str, Any]], workers: int
) -> Dict[str, Dict[str, Any]]:
    jobs = list(jobs)
    results: Dict[str, Dict[str, Any]] = {}
    if workers <= 1:
        for job in jobs:
            name, metadata = function(job)
            results[name] = metadata
            print(f"complete {name}", flush=True)
        return results
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(function, job): job["name"] for job in jobs}
        for future in as_completed(futures):
            name, metadata = future.result()
            results[name] = metadata
            print(f"complete {name}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--selection-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--object-resolution", type=int, default=128)
    parser.add_argument("--object-padding-m", type=float, default=0.04)
    parser.add_argument("--object-padding-fraction", type=float, default=0.08)
    parser.add_argument("--max-scene-points", type=int, default=65536)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--max-objects", type=int, default=0)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    selection_root = Path(args.selection_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    manifest_path = output_root / "geometry_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    if args.object_resolution < 32:
        raise ValueError("object-resolution must be at least 32")
    scene_index_path = dataset_root / "scenes/index.json"
    object_index_path = dataset_root / "objects/index.json"
    scene_index = json.loads(scene_index_path.read_text(encoding="utf-8"))
    object_index = json.loads(object_index_path.read_text(encoding="utf-8"))
    scene_names, object_names = required_assets(selection_root)
    if args.max_scenes > 0:
        scene_names = scene_names[: args.max_scenes]
    if args.max_objects > 0:
        object_names = object_names[: args.max_objects]

    scene_jobs = []
    for name in scene_names:
        entry = scene_index.get(name)
        if entry is None:
            raise KeyError(f"Scene missing from Unified index: {name}")
        scene_jobs.append(
            {
                "name": name,
                "source": str(dataset_root / entry["relative_path"]),
                "sdf_path": str(output_root / "scenes" / (name.replace("/", "__") + "_sdf.npy")),
                "points_path": str(
                    output_root / "scenes" / (name.replace("/", "__") + "_points.npy")
                ),
                "lower": entry["grid_lower"],
                "upper": entry["grid_upper"],
                "shape": entry["grid_shape"],
                "max_surface_points": args.max_scene_points,
                "output_root": str(output_root),
            }
        )
    object_jobs = []
    for name in object_names:
        relative = object_index.get(name)
        if relative is None:
            raise KeyError(f"Object missing from Unified index: {name}")
        object_jobs.append(
            {
                "name": name,
                "source": str(dataset_root / relative),
                "sdf_path": str(output_root / "objects" / f"{name}_sdf.npy"),
                "resolution": args.object_resolution,
                "padding_m": args.object_padding_m,
                "padding_fraction": args.object_padding_fraction,
                "output_root": str(output_root),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    scenes = run_jobs(scene_job, scene_jobs, max(int(args.workers), 1))
    objects = run_jobs(object_job, object_jobs, max(int(args.workers), 1))
    manifest = {
        "schema": GEOMETRY_SCHEMA,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sdf_value_space": SDF_VALUE_SPACE,
        "sdf_sign": {"free": "positive", "occupied": "negative"},
        "dataset_root": str(dataset_root),
        "dataset_indices": {
            "scenes": {
                "path": str(scene_index_path),
                "sha256": sha256_file(scene_index_path),
            },
            "objects": {
                "path": str(object_index_path),
                "sha256": sha256_file(object_index_path),
            },
        },
        "selection_root": str(selection_root),
        "parameters": {
            "object_resolution": int(args.object_resolution),
            "object_padding_m": float(args.object_padding_m),
            "object_padding_fraction": float(args.object_padding_fraction),
            "max_scene_points": int(args.max_scene_points),
        },
        "scenes": dict(sorted(scenes.items())),
        "objects": dict(sorted(objects.items())),
    }
    atomic_json(manifest_path, manifest)
    print(
        f"Wrote {len(scenes)} scenes and {len(objects)} objects to {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
