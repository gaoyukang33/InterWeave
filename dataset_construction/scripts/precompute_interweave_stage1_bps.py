#!/usr/bin/env python3
"""Precompute CoarseStage-compatible first-window-frame BPS for InterWeave Stage-1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree


DEFAULT_ROOT = Path(
    os.environ.get("INTERWEAVE_DATASET_ROOT", "/path/to/InterWeave-data/dataset")
)
DEFAULT_BPS_PATH = Path(
    os.environ.get("OBJECT_BPS_PATH", "/path/to/CoarseStage/code/bps.pt")
)
CHUNK_SIZE = 2048


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zup_to_yup(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).copy()
    points = points[..., [0, 2, 1]]
    points[..., 2] *= -1.0
    return points


def load_basis(path: Path) -> np.ndarray:
    value = torch.load(path, map_location="cpu")["obj"]
    basis = zup_to_yup(np.asarray(value[0], dtype=np.float32))
    if basis.shape != (1024, 3):
        raise ValueError(f"unexpected BPS basis shape: {basis.shape}")
    return basis


def stable_worker(sequence_id: str, num_workers: int) -> int:
    value = int(hashlib.sha1(sequence_id.encode("utf-8")).hexdigest()[:8], 16)
    return value % num_workers


def file_contract(root: Path, bps_path: Path) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "definition": "CoarseStage object BPS deltas at each fixed training-window first frame",
        "coordinate_system": "metric_y_up",
        "dtype": "float32",
        "sample_shape": [1, 1024, 3],
        "basis_path": str(bps_path),
        "basis_sha256": sha256(bps_path),
        "basis_transform": "zup_to_yup: [x,y,z] -> [x,z,-y]",
        "basis_motion": "translated by object_trans; never rotated with object",
        "nearest_geometry": "canonical object mesh vertices",
        "non_object_value": "all zeros",
        "window_files": {
            split: {
                "relative_path": f"windows_{split}.jsonl",
                "sha256": sha256(root / f"windows_{split}.jsonl"),
            }
            for split in ("train", "val")
        },
    }


def initialize(root: Path, bps_path: Path) -> None:
    output = root / "bps"
    output.mkdir(parents=True, exist_ok=True)
    contract = file_contract(root, bps_path)
    contract_path = output / "index.json"
    if contract_path.is_file():
        existing = json.loads(contract_path.read_text(encoding="utf-8"))
        for key in ("basis_sha256", "window_files"):
            if existing.get(key) != contract.get(key):
                raise ValueError(f"existing BPS contract mismatch for {key}")

    counts = {}
    for split in ("train", "val"):
        windows = load_jsonl(root / f"windows_{split}.jsonl")
        count = len(windows)
        bps_file = output / f"{split}.npy"
        done_file = output / f"{split}_done.npy"
        if not bps_file.is_file():
            bps = np.lib.format.open_memmap(
                bps_file, mode="w+", dtype=np.float32, shape=(count, 1024, 3)
            )
            bps[:] = 0.0
            bps.flush()
            del bps
        else:
            bps = np.load(bps_file, mmap_mode="r")
            if bps.shape != (count, 1024, 3) or bps.dtype != np.float32:
                raise ValueError(f"{bps_file}: incompatible shape/dtype {bps.shape}/{bps.dtype}")
            del bps
        if not done_file.is_file():
            done = np.lib.format.open_memmap(
                done_file, mode="w+", dtype=bool, shape=(count,)
            )
            done[:] = np.asarray([not bool(window["has_object"]) for window in windows])
            done.flush()
            del done
        else:
            done = np.load(done_file, mmap_mode="r")
            if done.shape != (count,) or done.dtype != np.bool_:
                raise ValueError(f"{done_file}: incompatible shape/dtype")
            del done
        counts[split] = {
            "windows": count,
            "object_windows": int(sum(bool(window["has_object"]) for window in windows)),
        }
    contract["splits"] = counts
    temp = contract_path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, contract_path)
    print(json.dumps(counts, indent=2), flush=True)


def compute_bps(
    basis: np.ndarray,
    rotations: np.ndarray,
    vertices: np.ndarray,
    tree: cKDTree,
) -> np.ndarray:
    """Compute deltas without translation, which cancels exactly in BPS."""
    rotations = np.asarray(rotations, dtype=np.float32)
    canonical_queries = np.einsum("ni,tij->tnj", basis, rotations, optimize=True)
    _, nearest_ids = tree.query(
        canonical_queries.reshape(-1, 3), k=1, workers=1
    )
    nearest = vertices[nearest_ids].reshape(len(rotations), 1024, 3)
    nearest_world_relative = np.einsum(
        "tni,tji->tnj", nearest, rotations, optimize=True
    )
    return (nearest_world_relative - basis[None]).astype(np.float32)


def worker(root: Path, bps_path: Path, worker_id: int, num_workers: int) -> None:
    basis = load_basis(bps_path)
    object_index = json.loads((root / "objects/index.json").read_text(encoding="utf-8"))
    object_cache: Dict[str, Tuple[np.ndarray, cKDTree]] = {}
    totals = {}

    for split in ("train", "val"):
        windows = load_jsonl(root / f"windows_{split}.jsonl")
        bps = np.load(root / f"bps/{split}.npy", mmap_mode="r+")
        done = np.load(root / f"bps/{split}_done.npy", mmap_mode="r+")
        sequences: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for index, window in enumerate(windows):
            if not window["has_object"] or done[index]:
                continue
            if stable_worker(window["sequence_id"], num_workers) != worker_id:
                continue
            sequences[window["sequence_path"]].append((index, window))

        processed_windows = 0
        for sequence_number, (relative_path, items) in enumerate(sorted(sequences.items()), 1):
            object_name = items[0][1]["object_name"]
            if object_name not in object_cache:
                with np.load(root / object_index[object_name]) as asset:
                    vertices = np.asarray(asset["vertices"], dtype=np.float32).copy()
                object_cache[object_name] = (vertices, cKDTree(vertices))
            vertices, tree = object_cache[object_name]
            starts = np.asarray([int(item[1]["start"]) for item in items], dtype=np.int64)
            with np.load(root / relative_path, allow_pickle=True) as sequence:
                rotations = np.asarray(sequence["object_rotmat"][starts], dtype=np.float32)
            values = compute_bps(basis, rotations, vertices, tree)
            indices = np.asarray([item[0] for item in items], dtype=np.int64)
            bps[indices] = values
            done[indices] = True
            processed_windows += len(items)
            if sequence_number % 100 == 0:
                bps.flush()
                done.flush()
                print(
                    f"[{split} worker {worker_id}] "
                    f"{sequence_number}/{len(sequences)} sequences, "
                    f"{processed_windows} windows",
                    flush=True,
                )
        bps.flush()
        done.flush()
        totals[split] = {
            "sequences": len(sequences),
            "windows": processed_windows,
        }
        del bps, done
    print(json.dumps({"worker": worker_id, "processed": totals}, indent=2), flush=True)


def validate_sample(
    root: Path,
    basis: np.ndarray,
    windows: List[Dict[str, Any]],
    bps: np.ndarray,
    indices: np.ndarray,
    object_index: Dict[str, str],
) -> float:
    cache: Dict[str, Tuple[np.ndarray, cKDTree]] = {}
    max_error = 0.0
    for index in indices.tolist():
        window = windows[index]
        name = window["object_name"]
        if name not in cache:
            with np.load(root / object_index[name]) as asset:
                vertices = np.asarray(asset["vertices"], dtype=np.float32).copy()
            cache[name] = (vertices, cKDTree(vertices))
        vertices, tree = cache[name]
        with np.load(root / window["sequence_path"], allow_pickle=True) as sequence:
            rotation = np.asarray(
                sequence["object_rotmat"][int(window["start"])], dtype=np.float32
            )[None]
        expected = compute_bps(basis, rotation, vertices, tree)[0]
        max_error = max(max_error, float(np.max(np.abs(expected - bps[index]))))
    return max_error


def finalize(root: Path, bps_path: Path) -> None:
    basis = load_basis(bps_path)
    object_index = json.loads((root / "objects/index.json").read_text(encoding="utf-8"))
    summary = {}
    rng = np.random.default_rng(13)
    for split in ("train", "val"):
        windows = load_jsonl(root / f"windows_{split}.jsonl")
        bps = np.load(root / f"bps/{split}.npy", mmap_mode="r")
        done = np.load(root / f"bps/{split}_done.npy", mmap_mode="r")
        if not done.all():
            missing = np.flatnonzero(~done)
            raise ValueError(f"{split}: {len(missing)} BPS rows are incomplete")
        object_mask = np.asarray([bool(window["has_object"]) for window in windows])
        finite = True
        non_object_zero = True
        maximum = 0.0
        object_norm_sum = 0.0
        object_value_count = 0
        for start in range(0, len(windows), CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, len(windows))
            value = np.asarray(bps[start:stop])
            finite = finite and bool(np.isfinite(value).all())
            local_mask = object_mask[start:stop]
            if (~local_mask).any():
                non_object_zero = non_object_zero and not bool(value[~local_mask].any())
            if local_mask.any():
                obj = value[local_mask]
                maximum = max(maximum, float(np.abs(obj).max()))
                object_norm_sum += float(np.linalg.norm(obj, axis=-1).sum())
                object_value_count += int(np.prod(obj.shape[:-1]))
        if not finite or not non_object_zero:
            raise ValueError(
                f"{split}: finite={finite}, non_object_zero={non_object_zero}"
            )
        object_indices = np.flatnonzero(object_mask)
        sample_count = min(64, len(object_indices))
        sampled = rng.choice(object_indices, size=sample_count, replace=False)
        max_recompute_error = validate_sample(
            root, basis, windows, bps, sampled, object_index
        )
        if max_recompute_error > 1e-6:
            raise ValueError(f"{split}: recompute max error {max_recompute_error}")
        summary[split] = {
            "shape": list(bps.shape),
            "bytes": int(bps.nbytes),
            "object_windows": int(object_mask.sum()),
            "non_object_windows": int((~object_mask).sum()),
            "finite": finite,
            "non_object_zero": non_object_zero,
            "max_abs_delta": maximum,
            "mean_delta_norm": object_norm_sum / max(object_value_count, 1),
            "sample_recompute_max_error": max_recompute_error,
        }
    output = {
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "basis_sha256": sha256(bps_path),
        "splits": summary,
    }
    path = root / "bps/validation.json"
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("init", "worker", "finalize"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bps-path", type=Path, default=DEFAULT_BPS_PATH)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.worker_id < args.num_workers:
        raise ValueError("worker-id must lie in [0, num-workers)")
    if args.phase == "init":
        initialize(args.root, args.bps_path)
    elif args.phase == "worker":
        worker(args.root, args.bps_path, args.worker_id, args.num_workers)
    else:
        finalize(args.root, args.bps_path)


if __name__ == "__main__":
    main()
