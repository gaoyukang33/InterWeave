#!/usr/bin/env python3
"""Precompute full-sequence CoarseStage BPS references for unified training.

The legacy training loader samples one reference frame uniformly from the
complete source motion.  Window-first BPS files cannot reproduce that policy,
so this script builds one contiguous float32 store indexed by sequence/frame.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from precompute_interweave_stage1_bps import (
    DEFAULT_BPS_PATH,
    DEFAULT_ROOT,
    compute_bps,
    load_basis,
    load_jsonl,
    sha256,
    stable_worker,
)


INDEX_RELATIVE = "bps/sequence_index.json"
DATA_RELATIVE = "bps/sequence_frames.npy"
DONE_RELATIVE = "bps/sequence_done.npy"
FRAME_CHUNK = 256
VALIDATION_CHUNK = 2048


def atomic_json(path: Path, value: Dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def object_sequences(root: Path) -> List[Dict[str, Any]]:
    manifest = load_jsonl(root / "manifest.jsonl")
    result = [item for item in manifest if bool(item["has_object"])]
    result.sort(key=lambda item: str(item["relative_path"]))
    paths = [str(item["relative_path"]) for item in result]
    if len(paths) != len(set(paths)):
        raise ValueError("manifest has duplicate object sequence paths")
    return result


def build_contract(root: Path, bps_path: Path) -> Dict[str, Any]:
    sequences: Dict[str, Dict[str, Any]] = {}
    offset = 0
    for item in object_sequences(root):
        length = int(item["num_frames"])
        if length <= 0:
            raise ValueError(f"invalid sequence length: {item}")
        relative_path = str(item["relative_path"])
        sequences[relative_path] = {
            "offset": offset,
            "length": length,
            "sequence_id": str(item["sequence_id"]),
            "object_name": str(item["object_name"]),
            "split": str(item["split"]),
        }
        offset += length
    return {
        "schema_version": 1,
        "complete": False,
        "definition": (
            "CoarseStage object BPS deltas for every frame of every object "
            "sequence; training samples a full-motion reference frame"
        ),
        "coordinate_system": "metric_y_up",
        "dtype": "float32",
        "sample_shape": [1, 1024, 3],
        "basis_path": str(bps_path),
        "basis_sha256": sha256(bps_path),
        "basis_transform": "zup_to_yup: [x,y,z] -> [x,z,-y]",
        "basis_motion": "translated by object_trans; never rotated with object",
        "nearest_geometry": "canonical object mesh vertices",
        "selection_policy": (
            "uniform full-sequence frame from deterministic "
            "blake2b(seed,epoch,dataset_index,draw_id,sequence_id)"
        ),
        "manifest_sha256": sha256(root / "manifest.jsonl"),
        "data": {
            "relative_path": DATA_RELATIVE,
            "shape": [offset, 1024, 3],
            "dtype": "float32",
            "bytes": offset * 1024 * 3 * np.dtype(np.float32).itemsize,
        },
        "done": {
            "relative_path": DONE_RELATIVE,
            "shape": [len(sequences)],
            "dtype": "bool",
        },
        "sequences": sequences,
    }


def _core_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": contract.get("schema_version"),
        "basis_sha256": contract.get("basis_sha256"),
        "manifest_sha256": contract.get("manifest_sha256"),
        "data": {
            key: contract.get("data", {}).get(key)
            for key in ("relative_path", "shape", "dtype", "bytes")
        },
        "done": {
            key: contract.get("done", {}).get(key)
            for key in ("relative_path", "shape", "dtype")
        },
        "sequences": contract.get("sequences"),
    }


def initialize(root: Path, bps_path: Path) -> None:
    root = root.resolve()
    output = root / "bps"
    output.mkdir(parents=True, exist_ok=True)
    contract = build_contract(root, bps_path)
    index_path = root / INDEX_RELATIVE
    data_path = root / DATA_RELATIVE
    done_path = root / DONE_RELATIVE

    existing = None
    if index_path.is_file():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        if _core_contract(existing) != _core_contract(contract):
            raise ValueError(
                "existing sequence BPS contract differs from the current "
                "manifest/basis; move it aside before rebuilding"
            )

    expected_shape = tuple(contract["data"]["shape"])
    if not data_path.is_file():
        data = np.lib.format.open_memmap(
            data_path, mode="w+", dtype=np.float32, shape=expected_shape
        )
        data.flush()
        del data
    else:
        data = np.load(data_path, mmap_mode="r")
        if data.shape != expected_shape or data.dtype != np.float32:
            raise ValueError(
                f"{data_path}: incompatible {data.shape}/{data.dtype}"
            )
        del data

    expected_done_shape = tuple(contract["done"]["shape"])
    if not done_path.is_file():
        done = np.lib.format.open_memmap(
            done_path, mode="w+", dtype=bool, shape=expected_done_shape
        )
        done[:] = False
        done.flush()
        del done
    else:
        done = np.load(done_path, mmap_mode="r")
        if done.shape != expected_done_shape or done.dtype != np.bool_:
            raise ValueError(
                f"{done_path}: incompatible {done.shape}/{done.dtype}"
            )
        del done

    if existing is not None:
        contract["complete"] = bool(existing.get("complete", False))
        for key in ("sha256",):
            if key in existing.get("data", {}):
                contract["data"][key] = existing["data"][key]
            if key in existing.get("done", {}):
                contract["done"][key] = existing["done"][key]
        if "validation" in existing:
            contract["validation"] = existing["validation"]
    atomic_json(index_path, contract)
    print(
        json.dumps(
            {
                "sequences": len(contract["sequences"]),
                "frames": expected_shape[0],
                "GiB": contract["data"]["bytes"] / 2**30,
                "complete": contract["complete"],
            },
            indent=2,
        ),
        flush=True,
    )


def _load_contract(root: Path) -> Dict[str, Any]:
    path = root / INDEX_RELATIVE
    if not path.is_file():
        raise FileNotFoundError(f"run init first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def worker(
    root: Path,
    bps_path: Path,
    worker_id: int,
    num_workers: int,
    frame_chunk: int,
) -> None:
    root = root.resolve()
    contract = _load_contract(root)
    if contract.get("basis_sha256") != sha256(bps_path):
        raise ValueError("BPS basis hash differs from sequence contract")
    basis = load_basis(bps_path)
    object_index = json.loads(
        (root / "objects/index.json").read_text(encoding="utf-8")
    )
    entries = list(contract["sequences"].items())
    data = np.load(root / DATA_RELATIVE, mmap_mode="r+")
    done = np.load(root / DONE_RELATIVE, mmap_mode="r+")
    object_cache: Dict[str, Tuple[np.ndarray, cKDTree]] = {}
    processed_sequences = 0
    processed_frames = 0
    started = time.time()

    for sequence_number, (relative_path, entry) in enumerate(entries):
        if bool(done[sequence_number]):
            continue
        sequence_id = str(entry["sequence_id"])
        if stable_worker(sequence_id, num_workers) != worker_id:
            continue
        object_name = str(entry["object_name"])
        if object_name not in object_cache:
            with np.load(root / object_index[object_name]) as asset:
                vertices = np.asarray(asset["vertices"], dtype=np.float32).copy()
            object_cache[object_name] = (vertices, cKDTree(vertices))
        vertices, tree = object_cache[object_name]
        with np.load(root / relative_path, mmap_mode="r") as sequence:
            rotations = np.asarray(
                sequence["object_rotmat"], dtype=np.float32
            ).copy()
        length = int(entry["length"])
        if rotations.shape != (length, 3, 3):
            raise ValueError(
                f"{relative_path}: rotations {rotations.shape} != ({length},3,3)"
            )
        offset = int(entry["offset"])
        for start in range(0, length, frame_chunk):
            stop = min(start + frame_chunk, length)
            data[offset + start : offset + stop] = compute_bps(
                basis, rotations[start:stop], vertices, tree
            )
        done[sequence_number] = True
        processed_sequences += 1
        processed_frames += length
        if processed_sequences % 25 == 0:
            data.flush()
            done.flush()
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"[worker {worker_id}] sequences={processed_sequences}, "
                f"frames={processed_frames}, fps={processed_frames / elapsed:.2f}",
                flush=True,
            )
    data.flush()
    done.flush()
    del data, done
    print(
        json.dumps(
            {
                "worker": worker_id,
                "sequences": processed_sequences,
                "frames": processed_frames,
            },
            indent=2,
        ),
        flush=True,
    )


def _validate_samples(
    root: Path,
    contract: Dict[str, Any],
    data: np.ndarray,
    basis: np.ndarray,
    sample_count: int = 64,
) -> float:
    entries = list(contract["sequences"].items())
    rng = np.random.default_rng(19)
    selected = rng.choice(len(entries), size=min(sample_count, len(entries)), replace=False)
    object_index = json.loads(
        (root / "objects/index.json").read_text(encoding="utf-8")
    )
    cache: Dict[str, Tuple[np.ndarray, cKDTree]] = {}
    max_error = 0.0
    for sequence_number in selected.tolist():
        relative_path, entry = entries[sequence_number]
        object_name = str(entry["object_name"])
        if object_name not in cache:
            with np.load(root / object_index[object_name]) as asset:
                vertices = np.asarray(asset["vertices"], dtype=np.float32).copy()
            cache[object_name] = (vertices, cKDTree(vertices))
        vertices, tree = cache[object_name]
        frame = int(rng.integers(0, int(entry["length"])))
        with np.load(root / relative_path, mmap_mode="r") as sequence:
            rotation = np.asarray(
                sequence["object_rotmat"][frame], dtype=np.float32
            )[None]
        expected = compute_bps(basis, rotation, vertices, tree)[0]
        actual = np.asarray(data[int(entry["offset"]) + frame])
        max_error = max(max_error, float(np.max(np.abs(expected - actual))))
    return max_error


def finalize(root: Path, bps_path: Path) -> None:
    root = root.resolve()
    contract = _load_contract(root)
    done_path = root / DONE_RELATIVE
    data_path = root / DATA_RELATIVE
    done = np.load(done_path, mmap_mode="r")
    missing = np.flatnonzero(~done)
    if len(missing):
        raise ValueError(f"{len(missing)} object sequences remain incomplete")
    data = np.load(data_path, mmap_mode="r")
    finite = True
    maximum = 0.0
    norm_sum = 0.0
    value_count = 0
    for start in range(0, data.shape[0], VALIDATION_CHUNK):
        value = np.asarray(data[start : start + VALIDATION_CHUNK])
        finite = finite and bool(np.isfinite(value).all())
        maximum = max(maximum, float(np.abs(value).max()))
        norm_sum += float(np.linalg.norm(value, axis=-1).sum())
        value_count += int(np.prod(value.shape[:-1]))
    if not finite:
        raise ValueError("full-sequence BPS contains non-finite values")
    max_error = _validate_samples(root, contract, data, load_basis(bps_path))
    if max_error > 1e-6:
        raise ValueError(f"sample recompute max error is {max_error}")
    validation = {
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finite": finite,
        "max_abs_delta": maximum,
        "mean_delta_norm": norm_sum / max(value_count, 1),
        "sample_recompute_max_error": max_error,
        "sequence_count": len(contract["sequences"]),
        "frame_count": int(data.shape[0]),
    }
    del data, done
    contract["data"]["sha256"] = sha256(data_path)
    contract["done"]["sha256"] = sha256(done_path)
    contract["validation"] = validation
    contract["complete"] = True
    atomic_json(root / INDEX_RELATIVE, contract)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("init", "worker", "finalize"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bps-path", type=Path, default=DEFAULT_BPS_PATH)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--frame-chunk", type=int, default=FRAME_CHUNK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.worker_id < args.num_workers:
        raise ValueError("worker-id must lie in [0,num-workers)")
    if args.frame_chunk <= 0:
        raise ValueError("frame-chunk must be positive")
    if args.phase == "init":
        initialize(args.root, args.bps_path)
    elif args.phase == "worker":
        worker(
            args.root,
            args.bps_path,
            args.worker_id,
            args.num_workers,
            args.frame_chunk,
        )
    else:
        finalize(args.root, args.bps_path)


if __name__ == "__main__":
    main()
