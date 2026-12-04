#!/usr/bin/env python3
"""Regression and microbenchmark for vectorized persistent surface anchors."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.stage2_refiner import (
    HAND_SITES,
    RELATION_SCALE_METERS,
    SITES_PER_HAND,
    persistent_surface_anchors,
    world_to_object_sites,
)


def reference_persistent_surface_anchors(
    sites_world: torch.Tensor,
    state: torch.Tensor,
    object_points: torch.Tensor,
    hand_contact: torch.Tensor,
    valid_mask: torch.Tensor,
    topology_margin: float = 0.015,
) -> torch.Tensor:
    """Original scalar-loop implementation used as the test oracle."""
    batch, frames, sites = sites_world.shape[:3]
    local = world_to_object_sites(sites_world, state)
    distance = torch.linalg.vector_norm(
        local.unsqueeze(-2) - object_points[:, None, None], dim=-1
    )
    nearest_index = distance.argmin(dim=-1)
    points = object_points[:, None, None].expand(-1, frames, sites, -1, -1)
    nearest = torch.gather(
        points,
        -2,
        nearest_index[..., None, None].expand(-1, -1, -1, 1, 3),
    ).squeeze(-2)

    hand_active = hand_contact.to(dtype=torch.bool) & valid_mask.unsqueeze(-1)
    site_distance = distance.amin(dim=-1).reshape(
        batch, frames, 2, SITES_PER_HAND
    )
    closest = site_distance.amin(dim=-1, keepdim=True)
    topology = site_distance <= closest + float(topology_margin)
    anchor = torch.zeros_like(local)
    site_active = torch.zeros(
        batch,
        frames,
        HAND_SITES,
        dtype=torch.bool,
        device=sites_world.device,
    )
    for batch_index in range(batch):
        for hand_index in range(2):
            frame = 0
            while frame < frames:
                if not bool(hand_active[batch_index, frame, hand_index]):
                    frame += 1
                    continue
                start = frame
                while (
                    frame < frames
                    and bool(hand_active[batch_index, frame, hand_index])
                ):
                    frame += 1
                end = frame
                episode_distance = site_distance[
                    batch_index, start:end, hand_index
                ]
                reference = start + int(
                    episode_distance.amin(dim=-1).argmin().item()
                )
                site_start = hand_index * SITES_PER_HAND
                site_end = site_start + SITES_PER_HAND
                anchor[batch_index, start:end, site_start:site_end] = nearest[
                    batch_index, reference, site_start:site_end
                ]
                site_active[
                    batch_index, start:end, site_start:site_end
                ] = topology[batch_index, reference, hand_index]
    return torch.cat(
        (
            anchor / RELATION_SCALE_METERS,
            site_active.to(anchor.dtype).unsqueeze(-1),
        ),
        dim=-1,
    )


def make_inputs(device: torch.device, seed: int):
    generator = torch.Generator().manual_seed(seed)
    batch, frames, points = 8, 16, 256
    state = torch.zeros(batch, frames, 229)
    identity = transforms.matrix_to_rotation_6d(torch.eye(3))
    state[..., 12:18] = identity
    state[..., 9:12] = 0.1 * torch.randn(
        batch, frames, 3, generator=generator
    )
    sites_world = 0.2 * torch.randn(
        batch, frames, HAND_SITES, 3, generator=generator
    )
    object_points = 0.3 * torch.randn(
        batch, points, 3, generator=generator
    )
    hand_contact = torch.rand(
        batch, frames, 2, generator=generator
    ) > 0.45
    hand_contact[0] = False
    hand_contact[1] = True
    hand_contact[2, :, 0] = torch.arange(frames) % 2 == 0
    hand_contact[2, :, 1] = torch.arange(frames) % 3 != 0
    hand_contact[3, 1:4, 0] = True
    hand_contact[3, 4:7, 0] = False
    hand_contact[3, 7:13, 0] = True
    lengths = torch.tensor([16, 15, 14, 13, 12, 9, 5, 1])
    valid_mask = torch.arange(frames)[None] < lengths[:, None]
    return tuple(
        value.to(device)
        for value in (
            sites_world,
            state,
            object_points,
            hand_contact,
            valid_mask,
        )
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(function, inputs, iterations: int, device: torch.device) -> float:
    for _ in range(2):
        function(*inputs)
    synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations):
        function(*inputs)
    synchronize(device)
    return (time.perf_counter() - started) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-iters", type=int, default=5)
    parser.add_argument("--vectorized-iters", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)

    cases = []
    inputs = None
    for seed in range(5):
        inputs = make_inputs(device, 1103 + seed)
        expected = reference_persistent_surface_anchors(*inputs)
        actual = persistent_surface_anchors(*inputs)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        cases.append({"seed": seed, "equal": True})

    reference_ms = benchmark(
        reference_persistent_surface_anchors,
        inputs,
        args.reference_iters,
        device,
    )
    vectorized_ms = benchmark(
        persistent_surface_anchors,
        inputs,
        args.vectorized_iters,
        device,
    )
    print(json.dumps({
        "device": str(device),
        "cases": cases,
        "reference_ms": reference_ms,
        "vectorized_ms": vectorized_ms,
        "speedup": reference_ms / vectorized_ms,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
