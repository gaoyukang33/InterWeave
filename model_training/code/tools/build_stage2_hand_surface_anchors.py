#!/usr/bin/env python3
"""Build deterministic wrist-local hand-surface anchors for Stage2."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

# The deployed builder is launched from the InterWeave code directory.
repo_root = Path.cwd().resolve()
if not (repo_root / "utils.py").is_file():
    raise RuntimeError(f"Run from the InterWeave code directory, got {repo_root}")
sys.path.insert(0, str(repo_root))

from utils import create_smplx_model


SCHEMA = "interweave_stage2_hand_surface_anchors_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _farthest_point_indices(points: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0 or count > len(points):
        raise ValueError("anchor count must be in [1, number of hand vertices]")
    selected = [int(points.square().sum(-1).argmax())]
    min_distance = torch.full((len(points),), float("inf"), dtype=points.dtype)
    for _ in range(1, count):
        current = points[selected[-1]]
        min_distance = torch.minimum(
            min_distance, (points - current).square().sum(-1)
        )
        selected.append(int(min_distance.argmax()))
    return torch.tensor(selected, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mano-map", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--anchors-per-hand", type=int, default=24)
    args = parser.parse_args()

    mano_path = Path(args.mano_map).resolve()
    output_path = Path(args.output).resolve()
    with mano_path.open("rb") as handle:
        mapping = pickle.load(handle)

    model = create_smplx_model("neutral", "cpu", batch_size=1)
    zeros = lambda width: torch.zeros(1, width, dtype=torch.float32)
    with torch.no_grad():
        result = model(
            transl=zeros(3),
            body_pose=zeros(63),
            global_orient=zeros(3),
            betas=zeros(16),
            left_hand_pose=zeros(45),
            right_hand_pose=zeros(45),
            jaw_pose=zeros(3),
            leye_pose=zeros(3),
            reye_pose=zeros(3),
            expression=zeros(model.expression.shape[1]),
            return_verts=True,
        )

    vertices = result.vertices[0].cpu()
    joints = result.joints[0].cpu()
    offsets = []
    source_indices = []
    for key, wrist_index in (("left_hand", 20), ("right_hand", 21)):
        vertex_indices = torch.as_tensor(
            np.asarray(mapping[key], dtype=np.int64), dtype=torch.long
        )
        hand_offsets = vertices.index_select(0, vertex_indices) - joints[wrist_index]
        selected = _farthest_point_indices(
            hand_offsets, int(args.anchors_per_hand)
        )
        offsets.append(hand_offsets.index_select(0, selected))
        source_indices.append(vertex_indices.index_select(0, selected))

    payload = {
        "schema": SCHEMA,
        "offsets": torch.stack(offsets).contiguous(),
        "vertex_indices": torch.stack(source_indices).contiguous(),
        "anchors_per_hand": int(args.anchors_per_hand),
        "smplx_gender": "neutral",
        "betas": "zeros_16",
        "hand_pose": "flat_mean_zero",
        "mano_map_path": str(mano_path),
        "mano_map_sha256": _sha256(mano_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    torch.save(payload, output_path)
    print(
        f"saved={output_path} shape={tuple(payload['offsets'].shape)} "
        f"sha256={_sha256(output_path)}"
    )


if __name__ == "__main__":
    main()
