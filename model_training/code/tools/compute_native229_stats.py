#!/usr/bin/env python3
"""Compute field-valid native229 normalization from unified training windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.interweave_coarse_stage_adapter import InterWeaveCoarseStageAdapter, SOURCE_IDS
from models.motion_state import HOSIStateAdapter


HUMAN_DIMS = tuple(range(0, 9)) + tuple(range(18, 225))
OBJECT_DIMS = tuple(range(9, 18))
CONTACT_DIMS = tuple(range(225, 229))


class StateOnlyDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        state = torch.cat(
            (
                torch.as_tensor(sample["joints"], dtype=torch.float32),
                torch.as_tensor(sample["global_rot_6d"], dtype=torch.float32).flatten(-2),
                torch.as_tensor(sample["object_trans"], dtype=torch.float32),
                torch.as_tensor(sample["object_rot_mat"], dtype=torch.float32).flatten(-2),
                torch.as_tensor(sample["contact_label"], dtype=torch.float32),
            ),
            dim=-1,
        )
        return {
            "state": state,
            "source_id": torch.tensor(SOURCE_IDS[str(sample["source"])], dtype=torch.long),
            "object_valid": torch.tensor(bool(sample["object_loss_mask"]), dtype=torch.bool),
            "contact_valid": torch.as_tensor(sample["contact_valid_mask"], dtype=torch.bool),
            "mat": torch.as_tensor(sample["mat"], dtype=torch.float32),
            "obj_rot_mat_ref": torch.as_tensor(sample["obj_rot_mat_ref"], dtype=torch.float32),
        }


def update_moments(store, source_id, values, valid):
    values = values.double().reshape(-1, values.shape[-1])
    valid = valid.bool().reshape(-1, values.shape[-1]) & torch.isfinite(values)
    if not valid.any():
        return
    item = store.setdefault(
        int(source_id),
        {
            "count": torch.zeros(values.shape[-1], dtype=torch.float64),
            "sum": torch.zeros(values.shape[-1], dtype=torch.float64),
            "sum_sq": torch.zeros(values.shape[-1], dtype=torch.float64),
        },
    )
    item["count"] += valid.sum(dim=0).cpu()
    safe = torch.where(valid, values, torch.zeros_like(values))
    item["sum"] += safe.sum(dim=0).cpu()
    item["sum_sq"] += safe.square().sum(dim=0).cpu()


def mix_source_moments(store, source_weights, width):
    active = {
        source_id: float(source_weights.get(source_id, 0.0))
        for source_id in store
        if float(source_weights.get(source_id, 0.0)) > 0.0
    }
    if not active:
        raise ValueError("No active source has valid observations for a field")
    total_weight = sum(active.values())
    mean = torch.zeros(width, dtype=torch.float64)
    second = torch.zeros(width, dtype=torch.float64)
    supported_weight = torch.zeros(width, dtype=torch.float64)
    for source_id, weight in active.items():
        item = store[source_id]
        valid = item["count"] > 0
        normalized_weight = weight / total_weight
        source_mean = item["sum"] / item["count"].clamp_min(1)
        source_second = item["sum_sq"] / item["count"].clamp_min(1)
        mean[valid] += normalized_weight * source_mean[valid]
        second[valid] += normalized_weight * source_second[valid]
        supported_weight[valid] += normalized_weight
    if not torch.all(supported_weight > 0):
        raise ValueError("At least one field dimension has no valid observations")
    mean /= supported_weight
    second /= supported_weight
    variance = (second - mean.square()).clamp_min(0.0)
    return mean, variance.sqrt()


def parse_weights(value):
    mapping = json.loads(value)
    result = {}
    for name, weight in mapping.items():
        normalized = "omomo_occ" if name in {"omomo", "omomo-occ"} else name
        result[SOURCE_IDS[normalized]] = float(weight)
    if sum(result.values()) <= 0:
        raise ValueError("source weights must have a positive total")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-weights", required=True)
    parser.add_argument("--secondary-output")
    parser.add_argument("--secondary-source-weights")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    source_weights = parse_weights(args.source_weights)
    base = InterWeaveCoarseStageAdapter(
        root=args.root,
        split="train",
        device="cpu",
        mesh_grid=[-0.6, 0.6, 0.1, 1.2, -0.6, 0.6],
        batch_size=args.batch_size,
        step=3,
        nb_voxels=[32, 32, 32],
        train=False,
        load_scene=False,
        load_language=False,
        load_pelvis_goal=False,
        load_scene_goal=False,
        load_object_goal=False,
        # Object rotation is defined relative to the same random full-motion
        # reference as BPS during training. The reference therefore affects
        # native object-rotation statistics even though BPS itself is unused.
        use_random_frame_bps=True,
        use_object_keypoints=False,
        max_window_size=16,
        use_pi=False,
        random_text=False,
        scene_goal_policy="legacy_world_origin",
        omomo_text_policy="unified_metadata",
    )
    loader = DataLoader(
        StateOnlyDataset(base),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    adapter = HOSIStateAdapter().to(args.device).eval()
    human_store, object_store, contact_store = {}, {}, {}
    bridge_root_store, bridge_object_store = {}, {}
    legacy_norm = torch.as_tensor(base.unified.norm, dtype=torch.float32, device=args.device)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            legacy = batch["state"].to(args.device, non_blocking=True)
            native_device = adapter.legacy_to_internal(legacy)
            bridge_device = adapter.global_to_local_bridge(
                native_device[..., :18],
                human_min=legacy_norm[0],
                human_max=legacy_norm[1],
                object_min=legacy_norm[2],
                object_max=legacy_norm[3],
                obj_rot_mat_ref=batch["obj_rot_mat_ref"].to(args.device, non_blocking=True),
                world_to_canonical=batch["mat"][:, :3, :3].transpose(-1, -2).to(
                    args.device, non_blocking=True
                ),
                is_object=batch["object_valid"].to(args.device, non_blocking=True),
                legacy_normalized_contract=False,
            )
            native = native_device.cpu()
            bridge = bridge_device.cpu()
            for source_id in torch.unique(batch["source_id"]).tolist():
                sample_mask = batch["source_id"] == source_id
                frames = sample_mask[:, None].expand(-1, native.shape[1])
                update_moments(
                    human_store, source_id,
                    native[..., HUMAN_DIMS],
                    frames[..., None].expand(-1, -1, len(HUMAN_DIMS)),
                )
                object_frames = frames & batch["object_valid"][:, None]
                update_moments(
                    object_store, source_id,
                    native[..., OBJECT_DIMS],
                    object_frames[..., None].expand(-1, -1, len(OBJECT_DIMS)),
                )
                contact_valid = batch["contact_valid"] & sample_mask[:, None, None]
                update_moments(
                    contact_store, source_id,
                    native[..., CONTACT_DIMS],
                    contact_valid,
                )
                update_moments(
                    bridge_root_store, source_id,
                    bridge[..., 0:5],
                    frames[..., None].expand(-1, -1, 5),
                )
                update_moments(
                    bridge_object_store, source_id,
                    bridge[..., 5:14],
                    object_frames[..., None].expand(-1, -1, 9),
                )
            if batch_index % 100 == 0:
                print(f"processed_batches={batch_index}/{len(loader)}", flush=True)

    def assemble_and_save(output_path, weights):
        mean = torch.zeros(229, dtype=torch.float64)
        std = torch.ones(229, dtype=torch.float64)
        human_mean, human_std = mix_source_moments(human_store, weights, len(HUMAN_DIMS))
        object_mean, object_std = mix_source_moments(object_store, weights, len(OBJECT_DIMS))
        contact_mean, contact_std = mix_source_moments(contact_store, weights, len(CONTACT_DIMS))
        bridge_root_mean, bridge_root_std = mix_source_moments(
            bridge_root_store, weights, 5
        )
        bridge_object_mean, bridge_object_std = mix_source_moments(
            bridge_object_store, weights, 9
        )
        mean[list(HUMAN_DIMS)], std[list(HUMAN_DIMS)] = human_mean, human_std
        mean[list(OBJECT_DIMS)], std[list(OBJECT_DIMS)] = object_mean, object_std
        mean[list(CONTACT_DIMS)], std[list(CONTACT_DIMS)] = contact_mean, contact_std
        std = std.clamp_min(1e-4)
        bridge_mean = torch.cat((bridge_root_mean, bridge_object_mean))
        bridge_std = torch.cat((bridge_root_std, bridge_object_std)).clamp_min(1e-4)

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mean": mean.float(),
                "std": std.float(),
                "bridge_mean": bridge_mean.float(),
                "bridge_std": bridge_std.float(),
                "metadata": {
                    "format_version": 1,
                    "state_space": "native229",
                    "split": "train",
                    "source_weights_by_id": weights,
                    "field_validity": "human_all__object_object_valid__contact_element_valid",
                    "num_windows": len(base),
                },
            },
            output,
        )
        print(json.dumps({
            "output": str(output), "num_windows": len(base),
            "min_std": float(std.min()), "max_std": float(std.max()),
            "min_bridge_std": float(bridge_std.min()),
            "max_bridge_std": float(bridge_std.max()),
        }, indent=2))

    assemble_and_save(args.output, source_weights)
    if bool(args.secondary_output) != bool(args.secondary_source_weights):
        raise ValueError(
            "secondary-output and secondary-source-weights must be provided together"
        )
    if args.secondary_output:
        assemble_and_save(
            args.secondary_output, parse_weights(args.secondary_source_weights)
        )


if __name__ == "__main__":
    main()
