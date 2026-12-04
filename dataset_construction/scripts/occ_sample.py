#!/usr/bin/env python3
"""Build swept occupancy volumes for custom human--object motions.

The script reconstructs every recorded SMPL-X frame and every rigid-object
frame.  Extra states are inserted when the maximum vertex displacement between
two recorded frames is larger than ``--max-step``.  Human, object, and union
occupancies are stored as sparse voxel indices in a common metric Y-up grid.

No dilation is performed.  Floor/support contacts therefore remain in the raw
occupancy and must be handled separately by the scene-placement stage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation


DATA_ROOT = Path(os.environ.get("INTERWEAVE_DATA_ROOT", "/path/to/InterWeave-data"))
INTERACT_ROOT = Path(os.environ.get("INTERACT_ROOT", "/path/to/InterAct"))
DEFAULT_SEQUENCE_ROOT = (
    DATA_ROOT / "motion/interact/omomo_correct_v2/sequences_canonical"
)
DEFAULT_OBJECT_ROOT = INTERACT_ROOT / "omomo_correct_v2/objects"
DEFAULT_BODY_MODELS = INTERACT_ROOT / "body_models"
DEFAULT_OUTPUT_ROOT = DATA_ROOT / "motion_occ_002/interact/omomo_correct_v2"


@dataclass(frozen=True)
class GridSpec:
    origin: np.ndarray
    shape: tuple[int, int, int]
    voxel_size: float


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def scalar_string(value: Any) -> str:
    array = np.asarray(value)
    return str(array.item() if array.ndim == 0 else array.reshape(-1)[0])


def resolve_object_mesh(object_root: Path, object_name: str) -> Path:
    object_dir = object_root / object_name
    preferred = object_dir / f"{object_name}.obj"
    if preferred.is_file():
        return preferred
    candidates = sorted(object_dir.glob("*.obj"))
    if not candidates:
        raise FileNotFoundError(f"No OBJ mesh found under {object_dir}")
    return candidates[0]


class BodyModelCache:
    def __init__(self, body_models: Path, device: str, num_betas: int = 16):
        self.body_models = body_models
        self.device = device
        self.num_betas = num_betas
        self.models: dict[str, Any] = {}

    def get(self, gender: str) -> Any:
        from human_body_prior.body_model.body_model import BodyModel

        gender = gender.lower()
        if gender not in {"male", "female", "neutral"}:
            gender = "neutral"
        if gender not in self.models:
            model_file = self.body_models / "smplx" / f"SMPLX_{gender.upper()}.npz"
            if not model_file.is_file():
                raise FileNotFoundError(f"Missing SMPL-X model: {model_file}")
            self.models[gender] = BodyModel(
                bm_fname=str(model_file),
                num_betas=self.num_betas,
                num_expressions=None,
                num_dmpls=None,
                dmpl_fname=None,
            ).to(self.device).eval()
        return self.models[gender]


_WORKER_CACHE: BodyModelCache | None = None
_WORKER_CONFIG: dict[str, Any] = {}


def init_sequence_worker(config: dict[str, Any]) -> None:
    """Create one reusable SMPL-X cache per sequence worker."""
    global _WORKER_CACHE, _WORKER_CONFIG
    _WORKER_CONFIG = config
    torch.set_num_threads(int(config["torch_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER_CACHE = BodyModelCache(
        Path(config["body_models"]), device=str(config["device"])
    )


def sample_sequence_worker(task: tuple[int, int, str, str]) -> dict[str, Any]:
    """Process one sequence; arguments and return value stay pickle-friendly."""
    index, total, sequence_dir_string, output_path_string = task
    sequence_dir = Path(sequence_dir_string)
    started = time.time()
    try:
        if _WORKER_CACHE is None:
            raise RuntimeError("Sequence worker was not initialized")
        metadata = sample_sequence(
            sequence_dir=sequence_dir,
            output_path=Path(output_path_string),
            object_root=Path(_WORKER_CONFIG["object_root"]),
            cache=_WORKER_CACHE,
            voxel_size=float(_WORKER_CONFIG["voxel_size"]),
            max_step=float(_WORKER_CONFIG["max_step"]),
            max_substeps=int(_WORKER_CONFIG["max_substeps"]),
            batch_size=int(_WORKER_CONFIG["batch_size"]),
            solid=bool(_WORKER_CONFIG["solid"]),
            max_grid_voxels=int(_WORKER_CONFIG["max_grid_voxels"]),
        )
        return {
            "ok": True,
            "index": index,
            "total": total,
            "sequence": sequence_dir.name,
            "metadata": metadata,
            "elapsed": time.time() - started,
        }
    except Exception as error:
        return {
            "ok": False,
            "index": index,
            "total": total,
            "sequence": sequence_dir.name,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed": time.time() - started,
        }


def as_tensor(array: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def reconstruct_human(
    human: dict[str, Any], cache: BodyModelCache, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    poses = np.asarray(human["poses"], dtype=np.float32)
    translations = np.asarray(human["trans"], dtype=np.float32)
    betas = np.asarray(human["betas"], dtype=np.float32).reshape(-1)
    if poses.ndim != 2 or poses.shape[1] < 156:
        raise ValueError(f"Expected poses shaped (T, >=156), got {poses.shape}")
    if translations.shape != (len(poses), 3):
        raise ValueError(
            f"Expected trans shaped ({len(poses)}, 3), got {translations.shape}"
        )
    if len(betas) != cache.num_betas:
        raise ValueError(f"Expected {cache.num_betas} betas, got {len(betas)}")

    model = cache.get(scalar_string(human["gender"]))
    chunks: list[np.ndarray] = []
    for start in range(0, len(poses), batch_size):
        stop = min(start + batch_size, len(poses))
        count = stop - start
        kwargs = dict(
            root_orient=as_tensor(poses[start:stop, :3], cache.device),
            pose_body=as_tensor(poses[start:stop, 3:66], cache.device),
            pose_hand=as_tensor(poses[start:stop, 66:156], cache.device),
            betas=as_tensor(
                np.broadcast_to(betas, (count, len(betas))).copy(), cache.device
            ),
            trans=as_tensor(translations[start:stop], cache.device),
        )
        with torch.inference_mode():
            output = model(**kwargs)
        chunks.append(output.v.detach().cpu().numpy().astype(np.float32))
        del output
    faces = (
        model.f.detach().cpu().numpy().astype(np.int32)
        if torch.is_tensor(model.f)
        else np.asarray(model.f, dtype=np.int32)
    )
    return np.concatenate(chunks, axis=0), faces


def transform_object_frames(
    base_vertices: np.ndarray, object_data: dict[str, Any], n_frames: int
) -> tuple[np.ndarray, Rotation, np.ndarray]:
    angles = np.asarray(object_data["angles"], dtype=np.float64)[:n_frames]
    translations = np.asarray(object_data["trans"], dtype=np.float64)[:n_frames]
    if angles.shape != (n_frames, 3) or translations.shape != (n_frames, 3):
        raise ValueError(
            f"Object motion must contain {n_frames} rotvecs/translations; "
            f"got {angles.shape} and {translations.shape}"
        )
    rotations = Rotation.from_rotvec(angles)
    matrices = rotations.as_matrix().astype(np.float32)
    world = np.einsum("vj,tij->tvi", base_vertices, matrices)
    world += translations[:, None, :].astype(np.float32)
    return world.astype(np.float32), rotations, translations


def make_grid(
    human_vertices: np.ndarray,
    object_vertices: np.ndarray,
    voxel_size: float,
    max_grid_voxels: int,
) -> GridSpec:
    lower = np.minimum(human_vertices.min((0, 1)), object_vertices.min((0, 1)))
    upper = np.maximum(human_vertices.max((0, 1)), object_vertices.max((0, 1)))
    origin = np.floor(lower / voxel_size) * voxel_size
    grid_upper = np.ceil(upper / voxel_size) * voxel_size
    shape_array = np.maximum(
        np.ceil((grid_upper - origin) / voxel_size).astype(np.int64) + 1, 1
    )
    count = int(np.prod(shape_array, dtype=np.int64))
    if count > max_grid_voxels:
        raise RuntimeError(
            f"Refusing grid {tuple(shape_array)} ({count:,} voxels), larger than "
            f"--max-grid-voxels={max_grid_voxels:,}. Check units/outliers."
        )
    return GridSpec(
        origin=origin.astype(np.float32),
        shape=tuple(int(value) for value in shape_array),
        voxel_size=float(voxel_size),
    )


def occupied_indices(
    vertices: np.ndarray,
    faces: np.ndarray,
    grid: GridSpec,
    solid: bool,
) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    voxels = mesh.voxelized(pitch=grid.voxel_size, method="subdivide")
    if solid:
        voxels = voxels.fill()
    points = np.asarray(voxels.points, dtype=np.float64)
    if not len(points):
        return np.empty((0, 3), dtype=np.int64)
    # trimesh voxel centers are aligned independently of our sparse-output grid.
    # Mapping by floor makes every sampled center land in exactly one output cell.
    indices = np.floor(
        (points - grid.origin.astype(np.float64)) / grid.voxel_size + 1e-7
    ).astype(np.int64)
    shape = np.asarray(grid.shape, dtype=np.int64)
    valid = np.all((indices >= 0) & (indices < shape), axis=1)
    return indices[valid]


def mark(occupancy: np.ndarray, indices: np.ndarray) -> None:
    if len(indices):
        occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True


def interval_segments(
    human_a: np.ndarray,
    human_b: np.ndarray,
    object_a: np.ndarray,
    object_b: np.ndarray,
    max_step: float,
    max_substeps: int,
) -> int:
    if max_step <= 0:
        return 1
    human_motion = float(np.linalg.norm(human_b - human_a, axis=1).max())
    object_motion = float(np.linalg.norm(object_b - object_a, axis=1).max())
    segments = max(1, int(math.ceil(max(human_motion, object_motion) / max_step)))
    if max_substeps > 0:
        segments = min(segments, max_substeps)
    return segments


def interpolate_object(
    base_vertices: np.ndarray,
    rotations: Rotation,
    translations: np.ndarray,
    frame: int,
    alpha: float,
) -> np.ndarray:
    r0 = rotations[frame]
    relative = r0.inv() * rotations[frame + 1]
    rotation = r0 * Rotation.from_rotvec(relative.as_rotvec() * alpha)
    translation = (1.0 - alpha) * translations[frame] + alpha * translations[frame + 1]
    return (base_vertices @ rotation.as_matrix().T + translation).astype(np.float32)


def sample_sequence(
    sequence_dir: Path,
    output_path: Path,
    object_root: Path,
    cache: BodyModelCache,
    voxel_size: float,
    max_step: float,
    max_substeps: int,
    batch_size: int,
    solid: bool,
    max_grid_voxels: int,
) -> dict[str, Any]:
    human = load_npz(sequence_dir / "human.npz")
    object_data = load_npz(sequence_dir / "object.npz")
    n_frames = min(
        len(np.asarray(human["poses"])),
        len(np.asarray(human["trans"])),
        len(np.asarray(object_data["angles"])),
        len(np.asarray(object_data["trans"])),
    )
    if n_frames < 1:
        raise ValueError("Sequence contains no frames")
    human = dict(human)
    human["poses"] = np.asarray(human["poses"])[:n_frames]
    human["trans"] = np.asarray(human["trans"])[:n_frames]
    human_vertices, human_faces = reconstruct_human(human, cache, batch_size)

    object_name = scalar_string(object_data["name"])
    object_mesh_path = resolve_object_mesh(object_root, object_name)
    object_mesh = trimesh.load(object_mesh_path, force="mesh", process=False)
    base_object_vertices = np.asarray(object_mesh.vertices, dtype=np.float32)
    object_faces = np.asarray(object_mesh.faces, dtype=np.int32)
    object_vertices, rotations, translations = transform_object_frames(
        base_object_vertices, object_data, n_frames
    )

    grid = make_grid(
        human_vertices, object_vertices, voxel_size, max_grid_voxels
    )
    human_occ = np.zeros(grid.shape, dtype=bool)
    object_occ = np.zeros(grid.shape, dtype=bool)
    sampled_states = 0

    for frame in range(n_frames):
        mark(
            human_occ,
            occupied_indices(human_vertices[frame], human_faces, grid, solid),
        )
        mark(
            object_occ,
            occupied_indices(object_vertices[frame], object_faces, grid, solid),
        )
        sampled_states += 1
        if frame + 1 >= n_frames:
            continue
        segments = interval_segments(
            human_vertices[frame],
            human_vertices[frame + 1],
            object_vertices[frame],
            object_vertices[frame + 1],
            max_step,
            max_substeps,
        )
        for substep in range(1, segments):
            alpha = substep / segments
            human_interpolated = (
                (1.0 - alpha) * human_vertices[frame]
                + alpha * human_vertices[frame + 1]
            )
            object_interpolated = interpolate_object(
                base_object_vertices, rotations, translations, frame, alpha
            )
            mark(
                human_occ,
                occupied_indices(human_interpolated, human_faces, grid, solid),
            )
            mark(
                object_occ,
                occupied_indices(object_interpolated, object_faces, grid, solid),
            )
            sampled_states += 1

    union_occ = human_occ | object_occ
    human_indices = np.argwhere(human_occ).astype(np.int32)
    object_indices = np.argwhere(object_occ).astype(np.int32)
    union_indices = np.argwhere(union_occ).astype(np.int32)
    metadata = {
        "format_version": 1,
        "sequence": sequence_dir.name,
        "source_sequence": str(sequence_dir),
        "object_name": object_name,
        "object_mesh": str(object_mesh_path),
        "coordinate_system": "right-handed, Y-up, metric meters",
        "index_order": "x,y,z",
        "occupancy": "solid" if solid else "surface",
        "source_frames": n_frames,
        "sampled_states": sampled_states,
        "voxel_size": voxel_size,
        "max_step": max_step,
        "max_substeps": max_substeps,
        "dilation_voxels": 0,
        "human_voxels": len(human_indices),
        "object_voxels": len(object_indices),
        "union_voxels": len(union_indices),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + f".tmp-{os.getpid()}.npz")
    np.savez_compressed(
        temporary,
        human_indices=human_indices,
        object_indices=object_indices,
        union_indices=union_indices,
        origin=grid.origin,
        shape=np.asarray(grid.shape, dtype=np.int32),
        voxel_size=np.float32(voxel_size),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    os.replace(temporary, output_path)
    return metadata


def available_sequences(root: Path, selected: Iterable[str]) -> list[Path]:
    names = list(selected)
    if names:
        paths = [root / name for name in names]
    else:
        paths = sorted(path for path in root.iterdir() if path.is_dir())
    missing = [str(path) for path in paths if not (path / "human.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Invalid sequence directories: {missing[:5]}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample human/object swept occupancy from custom motion sequences."
    )
    parser.add_argument("--sequence-root", type=Path, default=DEFAULT_SEQUENCE_ROOT)
    parser.add_argument("--object-root", type=Path, default=DEFAULT_OBJECT_ROOT)
    parser.add_argument("--body-models", type=Path, default=DEFAULT_BODY_MODELS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--sequence", action="append", default=[], help="Exact sequence name; repeatable"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--voxel-size", type=float, default=0.04)
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.02,
        help="Maximum endpoint vertex displacement per sampled state; <=0 disables interpolation",
    )
    parser.add_argument(
        "--max-substeps",
        type=int,
        default=16,
        help="Maximum segments per recorded-frame interval; <=0 means unlimited",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel sequence processes. Use --device cpu when greater than 1.",
    )
    parser.add_argument(
        "--worker-torch-threads", type=int, default=2,
        help="PyTorch CPU threads per sequence worker (voxelization itself is single-threaded).",
    )
    parser.add_argument("--surface-only", action="store_true")
    parser.add_argument("--max-grid-voxels", type=int, default=100_000_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.voxel_size <= 0:
        parser.error("--voxel-size must be positive")
    if args.workers < 1 or args.worker_torch_threads < 1:
        parser.error("--workers and --worker-torch-threads must be positive")
    device = args.device
    if device == "auto":
        device = "cpu" if args.workers > 1 else (
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA requested but unavailable: {device}")
    if args.workers > 1 and device != "cpu":
        parser.error("--workers > 1 requires --device cpu to avoid duplicating CUDA models")

    sequences = available_sequences(args.sequence_root.resolve(), args.sequence)
    if args.limit > 0:
        sequences = sequences[: args.limit]
    print(
        f"Found {len(sequences)} sequence(s); voxel={args.voxel_size:.3f} m, "
        f"max_step={args.max_step:.3f} m, dilation=0, device={device}, "
        f"workers={args.workers}",
        flush=True,
    )
    if args.dry_run:
        for path in sequences:
            print(path.name)
        return

    completed = skipped = failed = 0
    start_all = time.time()
    output_root = args.output_root.resolve()

    if args.workers > 1:
        tasks: list[tuple[int, int, str, str]] = []
        for index, sequence_dir in enumerate(sequences, start=1):
            output_path = output_root / f"{sequence_dir.name}.npz"
            if output_path.is_file() and not args.overwrite:
                skipped += 1
                print(f"[{index}/{len(sequences)}] skip {sequence_dir.name}", flush=True)
            else:
                tasks.append((index, len(sequences), str(sequence_dir), str(output_path)))

        config = {
            "body_models": str(args.body_models.resolve()),
            "object_root": str(args.object_root.resolve()),
            "device": device,
            "torch_threads": args.worker_torch_threads,
            "voxel_size": args.voxel_size,
            "max_step": args.max_step,
            "max_substeps": args.max_substeps,
            "batch_size": args.batch_size,
            "solid": not args.surface_only,
            "max_grid_voxels": args.max_grid_voxels,
        }
        context = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=context,
            initializer=init_sequence_worker,
            initargs=(config,),
        ) as executor:
            futures = [executor.submit(sample_sequence_worker, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                index, total = result["index"], result["total"]
                if result["ok"]:
                    completed += 1
                    metadata = result["metadata"]
                    print(
                        f"[{index}/{total}] {result['sequence']}: "
                        f"frames={metadata['source_frames']}, "
                        f"states={metadata['sampled_states']}, "
                        f"H/O/U={metadata['human_voxels']}/{metadata['object_voxels']}/"
                        f"{metadata['union_voxels']} voxels, {result['elapsed']:.1f}s",
                        flush=True,
                    )
                else:
                    failed += 1
                    print(
                        f"[{index}/{total}] ERROR {result['sequence']}: "
                        f"{result['error_type']}: {result['error']}",
                        file=sys.stderr,
                        flush=True,
                    )
    else:
        cache = BodyModelCache(args.body_models.resolve(), device=device)
        for index, sequence_dir in enumerate(sequences, start=1):
            output_path = output_root / f"{sequence_dir.name}.npz"
            if output_path.is_file() and not args.overwrite:
                skipped += 1
                print(f"[{index}/{len(sequences)}] skip {sequence_dir.name}", flush=True)
                continue
            started = time.time()
            try:
                metadata = sample_sequence(
                    sequence_dir=sequence_dir,
                    output_path=output_path,
                    object_root=args.object_root.resolve(),
                    cache=cache,
                    voxel_size=args.voxel_size,
                    max_step=args.max_step,
                    max_substeps=args.max_substeps,
                    batch_size=args.batch_size,
                    solid=not args.surface_only,
                    max_grid_voxels=args.max_grid_voxels,
                )
                completed += 1
                print(
                    f"[{index}/{len(sequences)}] {sequence_dir.name}: "
                    f"frames={metadata['source_frames']}, states={metadata['sampled_states']}, "
                    f"H/O/U={metadata['human_voxels']}/{metadata['object_voxels']}/"
                    f"{metadata['union_voxels']} voxels, {time.time() - started:.1f}s",
                    flush=True,
                )
            except Exception as error:
                failed += 1
                print(
                    f"[{index}/{len(sequences)}] ERROR {sequence_dir.name}: "
                    f"{type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )

    print(
        f"Done: completed={completed}, skipped={skipped}, failed={failed}, "
        f"elapsed={time.time() - start_all:.1f}s, output={output_root}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
