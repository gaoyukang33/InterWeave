#!/usr/bin/env python3
"""Formal distributed trainer for Stage2-FULLBODY residual diffusion."""

from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Mapping

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from datasets.hand_cache import Stage2LIGHTCachedDataset
from datasets.stage2_rollout import compact_geometry_collate
from diffusion.fullbody_diffusion import FullbodyGaussianDiffusion
from models.fullbody_backbone import (
    GATED_MODALITIES, MODALITIES, WRIST_JOINTS, InterWeaveStage2Fullbody,
    neutral_hand_rot6d_like,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer
from stage2_fullbody_v2_losses import Stage2FullbodyCoreLoss
from stage2_light_geometry import Stage2LIGHTGeometryLoss


METRIC_NAMES = (
    "loss", "core_loss", "geometry_loss", "contact_gap", "hand_vertex",
    "penetration", "scene_penetration", "grasp_stability", "interaction_relation", "contact_acceleration", "root_translation",
    "root_geodesic", "lower_geodesic", "upper_geodesic", "object_translation",
    "object_geodesic", "hand_geodesic", "contact", "velocity", "acceleration",
    "gate_supervision", "correction_regularization", "contact_goal",
) + tuple(f"{name}_x0" for name in MODALITIES) + tuple(
    f"{name}_gate" for name in GATED_MODALITIES
) + tuple(
    f"{name}_gate_target" for name in GATED_MODALITIES
)


class DistributedSceneBatchSampler(Sampler[List[int]]):
    """Build rank-local batches with maximal scene geometry reuse."""

    def __init__(self, dataset, batch_size: int, num_replicas: int, rank: int, seed: int) -> None:
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size <= 0 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("invalid batch sampler configuration")
        grouped: Dict[str, List[int]] = defaultdict(list)
        for window_index, (record_index, _, _) in enumerate(dataset.windows):
            grouped[str(dataset.records[record_index]["scene_name"])].append(window_index)
        self.scene_groups = [grouped[name] for name in sorted(grouped)]
        self.num_batches = (len(dataset) // self.batch_size) // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        batches: List[List[int]] = []
        remainder: List[int] = []
        for source in self.scene_groups:
            order = torch.randperm(len(source), generator=generator).tolist()
            indices = [source[position] for position in order]
            boundary = len(indices) - len(indices) % self.batch_size
            batches.extend(indices[start:start + self.batch_size] for start in range(0, boundary, self.batch_size))
            remainder.extend(indices[boundary:])
        if remainder:
            order = torch.randperm(len(remainder), generator=generator).tolist()
            remainder = [remainder[position] for position in order]
            batches.extend(remainder[start:start + self.batch_size] for start in range(0, len(remainder) - self.batch_size + 1, self.batch_size))
        usable = self.num_batches * self.num_replicas
        order = torch.randperm(len(batches), generator=generator).tolist()[:usable]
        positions = order[self.rank:usable:self.num_replicas]
        return iter([batches[position] for position in positions])


class DistributedContiguousSampler(Sampler[int]):
    """Partition evaluation samples contiguously to preserve shard locality."""

    def __init__(self, dataset, num_replicas: int, rank: int) -> None:
        self.dataset_size = len(dataset)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("invalid distributed sampler configuration")
        self.num_samples = math.ceil(self.dataset_size / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        del epoch

    def __iter__(self) -> Iterator[int]:
        indices = list(range(self.dataset_size))
        padding_size = self.total_size - self.dataset_size
        if padding_size > 0:
            if padding_size <= len(indices):
                indices.extend(indices[:padding_size])
            else:
                repeats = math.ceil(padding_size / len(indices))
                indices.extend((indices * repeats)[:padding_size])
        start = self.rank * self.num_samples
        return iter(indices[start : start + self.num_samples])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--hand-cache-manifest", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stage1-sha256", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--geometry-cache-size", type=int, default=96)
    parser.add_argument("--hand-shard-cache-size", type=int, default=128)
    parser.add_argument("--geometry-locality-batches", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--window-stride", type=int, default=7)
    parser.add_argument("--object-points", type=int, default=256)
    parser.add_argument("--scene-points", type=int, default=2048)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument(
        "--interaction-conditioning", dest="interaction_conditioning",
        action="store_true", default=True,
        help="Enable object-frame wrist features and bidirectional interaction attention.",
    )
    parser.add_argument(
        "--no-interaction-conditioning", dest="interaction_conditioning",
        action="store_false",
    )
    parser.add_argument("--geometry-ramp-epochs", type=int, default=5)
    parser.add_argument("--velocity-weight", type=float, default=0.25)
    parser.add_argument("--acceleration-weight", type=float, default=0.1)
    parser.add_argument("--interaction-relation-weight", type=float, default=1.0)
    parser.add_argument("--contact-acceleration-weight", type=float, default=0.5)
    parser.add_argument("--contact-goal-weight", type=float, default=1.0)
    parser.add_argument("--contact-projection-strength", type=float, default=0.35)
    parser.add_argument("--contact-projection-max-distance", type=float, default=0.08)
    parser.add_argument("--contact-projection-offset", type=float, default=0.012)
    parser.add_argument("--contact-projection-threshold", type=float, default=0.30)
    parser.add_argument("--gate-supervision-weight", type=float, default=0.5)
    parser.add_argument("--gate-threshold-scale", type=float, default=2.0)
    parser.add_argument("--correction-regularization-weight", type=float, default=0.05)
    parser.add_argument("--vertex-stride", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=2)
    parser.add_argument("--validation-steps", type=int, default=128)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-consecutive-amp-skips", type=int, default=8)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def _distributed(args: argparse.Namespace):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training requested but CUDA is unavailable")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1:
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world_size, device


def _seed(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _move(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_save(value: Mapping, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _dataset(args: argparse.Namespace, split: str, rank: int):
    return Stage2LIGHTCachedDataset(
        hand_cache_manifest=args.hand_cache_manifest,
        hand_shard_cache_size=args.hand_shard_cache_size,
        verify_hand_shards=args.verify_hashes and rank == 0,
        manifest_path=args.manifest,
        split=split,
        max_frames=args.max_frames,
        window_stride=args.window_stride,
        object_points=args.object_points,
        scene_points=args.scene_points,
        preserve_prefix_frames=2,
        expected_stage1_checkpoint_sha256=args.stage1_sha256,
        expected_sampler_type="ddim",
        expected_sampler_steps=50,
        require_scene_points=True,
        require_scene_sdf=True,
        require_object_sdf=True,
        verify_record_hashes=args.verify_hashes and rank == 0,
        verify_geometry_hashes=args.verify_hashes and rank == 0,
        cache_size=2,
        geometry_cache_size=args.geometry_cache_size,
        seed=args.seed,
    )


def _loader(dataset, args, rank, world_size, train: bool):
    worker_count = args.workers if train else max(0, args.workers // 2)
    common = {
        "num_workers": worker_count,
        "pin_memory": args.device == "cuda",
        "persistent_workers": worker_count > 0,
        "collate_fn": compact_geometry_collate,
    }
    if worker_count > 0:
        common["prefetch_factor"] = args.prefetch_factor
    if train and args.geometry_locality_batches:
        batch_sampler = DistributedSceneBatchSampler(
            dataset, args.batch_size, world_size, rank, args.seed,
        )
        return DataLoader(dataset, batch_sampler=batch_sampler, **common), batch_sampler
    sampler = None
    if world_size > 1:
        if not train and getattr(args, "contiguous_validation", False):
            sampler = DistributedContiguousSampler(dataset, world_size, rank)
        else:
            sampler = DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=train,
                seed=args.seed, drop_last=train,
            )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=train,
        **common,
    ), sampler


def _lr_schedule(warmup: int, total: int):
    def scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return scale


def _load_initial_weights(model, path: str, device) -> Dict[str, object]:
    payload = torch.load(path, map_location=device)
    state = payload.get("model") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise ValueError("init checkpoint does not contain a model state")
    contract = payload.get("contract", {})
    checkpoint_interaction = bool(contract.get("interaction_conditioning", False))
    has_contact_goal = any(str(key).startswith("contact_goal_output.") for key in state)
    same_interaction = checkpoint_interaction == bool(getattr(model, "interaction_conditioning", False))
    if payload.get("schema") == "interweave_stage2_fullbody_train_v2" and same_interaction and has_contact_goal:
        model.load_state_dict(state, strict=True)
        return {"mode": "v2_strict", "path": str(Path(path).resolve())}
    interaction_mismatch = not same_interaction
    # A v2 checkpoint already contains trained quality gates and dynamics.
    # Only the optional interaction branch is absent when migrating it. The
    # older v1 checkpoint needs the historical gate/dynamics reset.
    excluded_prefixes = () if payload.get("schema") == "interweave_stage2_fullbody_train_v2" else (
        "gate_outputs.", "stage1_dynamics."
    )

    def is_interaction_key(key: str) -> bool:
        return key.startswith(("interaction_condition.", "interaction_modality_gate")) or any(
            marker in key for marker in (
                ".interaction_human_norm.", ".interaction_object_norm.",
                ".object_to_human.", ".human_to_object.", ".interaction_scale",
            )
        )

    def is_optional_key(key: str) -> bool:
        return key.startswith("contact_goal_output.")

    migrated = {
        key: value for key, value in state.items()
        if not key.startswith(excluded_prefixes)
        and not (interaction_mismatch and is_interaction_key(key))
        and not (is_optional_key(key) and not has_contact_goal)
    }
    incompatible = model.load_state_dict(migrated, strict=False)
    expected_missing = {
        key for key in model.state_dict()
        if key.startswith(excluded_prefixes)
        or (interaction_mismatch and is_interaction_key(key))
        or (is_optional_key(key) and not has_contact_goal)
    }
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError(
            "v1 migration mismatch: missing=" + repr(incompatible.missing_keys)
            + " unexpected=" + repr(incompatible.unexpected_keys)
        )
    return {
        "mode": (
            "v2_contact_goal_migration" if payload.get("schema") == "interweave_stage2_fullbody_train_v2" and same_interaction
            else "interaction_migration" if payload.get("schema") == "interweave_stage2_fullbody_train_v2"
            else "v1_migration"
        ),
        "path": str(Path(path).resolve()),
        "loaded_tensors": len(migrated),
        "reset_tensors": sorted(expected_missing),
    }


def _forward_terms(model, diffusion, normalizer, core_loss, geometry_loss, batch, geometry_scale, amp,
                   contact_goal_weight=1.0, contact_projection_strength=0.0,
                   contact_projection_max_distance=0.08, contact_projection_offset=0.012,
                   contact_projection_threshold=0.30):
    frame = torch.arange(batch["valid_mask"].shape[1], device=batch["valid_mask"].device)[None]
    train_mask = batch["valid_mask"].bool() & (frame >= 2)
    lengths = batch["valid_mask"].long().sum(dim=1)
    object_train_mask = train_mask & (frame < lengths[:, None] - 1)
    bare_model = model.module if isinstance(model, DistributedDataParallel) else model
    clean_metric = bare_model.clean_targets(
        batch["stage1_state"], batch["target_state"], batch["hand_rot6d"]
    )
    clean = normalizer.normalize_dict(clean_metric)
    noisy, levels, _ = diffusion.noise_clean_targets(clean)
    with torch.cuda.amp.autocast(enabled=amp):
        prediction = model(
            *(noisy[name] for name in MODALITIES), batch["stage1_state"], levels,
            valid_mask=batch["valid_mask"], object_points=batch["object_rest_points"],
            scene_points=batch["scene_points"], betas=batch["betas"],
        )
    prediction = {key: value.float() for key, value in prediction.items()}
    base_hand = batch.get("coarse_hand_rot6d")
    if base_hand is None:
        base_hand = neutral_hand_rot6d_like(batch["hand_rot6d"])
    elif base_hand.shape != batch["hand_rot6d"].shape:
        raise ValueError("coarse_hand_rot6d must match hand_rot6d")
    target_wrist = bare_model._joint_positions_world(batch["target_state"])[..., list(WRIST_JOINTS), :]
    stage1_wrist = bare_model._joint_positions_world(batch["stage1_state"])[..., list(WRIST_JOINTS), :]
    target_contact = batch["target_state"][..., 225:227] > 0
    contact_valid = batch["contact_valid_mask"][..., :2].bool()
    object_valid = batch["object_mask"].bool().reshape(-1, 1, 1)
    goal_mask = train_mask[:, :, None] & target_contact & contact_valid & object_valid
    goal_error = F.smooth_l1_loss(
        prediction["contact_goal_delta"], target_wrist - stage1_wrist, reduction="none"
    )
    goal_weight = batch["contact_confidence"][..., :2].float().clamp_min(0.0).unsqueeze(-1)
    goal_mask_expanded = goal_mask.unsqueeze(-1).to(goal_error.dtype)
    contact_goal = (goal_error * goal_mask_expanded * goal_weight).sum() / (goal_mask_expanded * goal_weight).sum().clamp_min(1.0)
    core = core_loss(
        prediction, clean, clean_metric, batch["target_state"][..., 225:229], train_mask,
        object_mask=batch["object_mask"], object_valid_mask=object_train_mask,
        contact_valid_mask=batch["contact_valid_mask"],
        contact_confidence=batch["contact_confidence"], base_hand=base_hand,
    )
    metric_prediction = normalizer.denormalize_predictions(prediction)
    geometry_prediction = dict(metric_prediction)
    geometry_prediction["gate_logits"] = metric_prediction["gate_logits"].detach()
    assembled = bare_model.assemble_prediction(
        batch["stage1_state"], geometry_prediction,
        valid_mask=batch["valid_mask"], base_hand=base_hand,
        object_rest_points=batch["object_rest_points"], object_mask=batch["object_mask"],
        contact_projection_strength=contact_projection_strength,
        contact_projection_max_distance=contact_projection_max_distance,
        contact_projection_offset=contact_projection_offset,
        contact_projection_threshold=contact_projection_threshold,
        contact_goal_delta=geometry_prediction.get("contact_goal_delta"),
    )
    geometry = geometry_loss(
        assembled["refined_state"].float(), assembled["hand_rot6d"].float(),
        batch["target_state"].float(), batch["hand_rot6d"].float(), batch["betas"].float(),
        batch["gender"], batch["object_rest_points"].float(),
        batch["object_rotation_reference"].float(), batch["canonical_to_world"].float(),
        train_mask, batch["object_mask"], batch["contact_valid_mask"],
        batch.get("object_sdf"), batch.get("object_sdf_centroid"),
        batch.get("object_sdf_extents"), batch.get("object_sdf_index"),
        batch.get("scene_sdf"), batch.get("scene_sdf_centroid"),
        batch.get("scene_sdf_extents"), batch.get("scene_sdf_index"),
    )
    loss = core["loss"] + float(geometry_scale) * geometry["geometry_loss"] + float(contact_goal_weight) * contact_goal
    terms: Dict[str, torch.Tensor] = {"loss": loss, "core_loss": core["loss"], "contact_goal": contact_goal}
    terms.update({name: geometry[name] for name in (
        "geometry_loss", "contact_gap", "hand_vertex", "penetration",
        "scene_penetration", "grasp_stability", "interaction_relation",
        "contact_acceleration",
    )})
    terms.update({
        name: core[name] for name in METRIC_NAMES
        if name not in ("loss", "core_loss") and name in core
    })
    return loss, terms


def _reduce_terms(terms: Mapping[str, torch.Tensor], world_size: int) -> Dict[str, float]:
    names = [name for name in METRIC_NAMES if name in terms]
    values = torch.stack([terms[name].detach().float() for name in names])
    if world_size > 1:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        values /= world_size
    return {name: float(value) for name, value in zip(names, values.cpu())}


@torch.no_grad()
def _validate(model, diffusion, normalizer, core_loss, geometry_loss, loader, args, device, world_size, epoch):
    model.eval()
    totals = torch.zeros(len(METRIC_NAMES), device=device, dtype=torch.float64)
    count = torch.zeros(1, device=device, dtype=torch.float64)
    geometry_scale = min(1.0, (epoch + 1) / max(args.geometry_ramp_epochs, 1))
    for step, raw in enumerate(loader):
        if args.validation_steps > 0 and step >= args.validation_steps:
            break
        batch = _move(raw, device)
        _, terms = _forward_terms(
            model, diffusion, normalizer, core_loss, geometry_loss, batch,
            geometry_scale, amp=args.device == "cuda" and not args.no_amp,
            contact_goal_weight=args.contact_goal_weight,
            contact_projection_strength=args.contact_projection_strength,
            contact_projection_max_distance=args.contact_projection_max_distance,
            contact_projection_offset=args.contact_projection_offset,
            contact_projection_threshold=args.contact_projection_threshold,
        )
        totals += torch.stack([
            terms.get(name, torch.zeros((), device=device)).detach().double()
            for name in METRIC_NAMES
        ])
        count += 1
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    if not count.item():
        raise RuntimeError("validation DataLoader produced no batches")
    return {name: float(value) for name, value in zip(METRIC_NAMES, (totals / count).cpu())}


def _checkpoint(model, optimizer, scheduler, scaler, epoch, global_step, best, contract):
    bare_model = model.module if isinstance(model, DistributedDataParallel) else model
    return {
        "schema": "interweave_stage2_fullbody_train_v2",
        "model": bare_model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "epoch": epoch, "global_step": global_step, "best_validation_loss": best,
        "contract": contract,
    }


def main() -> None:
    args = _parse_args()
    rank, local_rank, world_size, device = _distributed(args)
    try:
        _seed(args.seed, rank)
        output = Path(args.output_dir).resolve()
        if rank == 0:
            if output.exists() and any(output.iterdir()) and not args.resume:
                raise FileExistsError(f"formal output directory is non-empty: {output}")
            output.mkdir(parents=True, exist_ok=True)
            (output / "checkpoints").mkdir(exist_ok=True)
        if world_size > 1:
            dist.barrier()

        train_dataset = _dataset(args, "train", rank)
        val_dataset = _dataset(args, "val", rank)
        train_loader, train_sampler = _loader(train_dataset, args, rank, world_size, True)
        val_loader, val_sampler = _loader(val_dataset, args, rank, world_size, False)
        model = InterWeaveStage2Fullbody(
            dim_model=args.dim, num_heads=8, num_layers=args.layers,
            ff_dim=args.dim * 4, dropout=0.1, preserve_prefix_frames=2,
            interaction_conditioning=args.interaction_conditioning,
        ).to(device)
        diffusion = FullbodyGaussianDiffusion().to(device)
        normalizer = Stage2FullbodyNormalizer(args.stats).to(device)
        core_loss = Stage2FullbodyCoreLoss(
            normalizer, velocity_weight=args.velocity_weight,
            acceleration_weight=args.acceleration_weight,
            gate_supervision_weight=args.gate_supervision_weight,
            gate_threshold_scale=args.gate_threshold_scale,
            correction_regularization_weight=args.correction_regularization_weight,
        ).to(device)
        geometry_loss = Stage2LIGHTGeometryLoss(
            vertex_stride=args.vertex_stride, forward_chunk=128, cdist_chunk=32,
            interaction_relation_weight=args.interaction_relation_weight,
            contact_acceleration_weight=args.contact_acceleration_weight,
        ).to(device)
        init_report = None
        if args.init_checkpoint and not args.resume:
            init_report = _load_initial_weights(model, args.init_checkpoint, device)
        if world_size > 1:
            model = DistributedDataParallel(
                model, device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False, find_unused_parameters=True,
            )
        optimizer = AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )
        steps_per_epoch = len(train_loader)
        if args.max_train_steps > 0:
            steps_per_epoch = min(steps_per_epoch, args.max_train_steps)
        total_steps = steps_per_epoch * args.epochs
        scheduler = LambdaLR(
            optimizer, _lr_schedule(min(args.warmup_steps, total_steps), total_steps)
        )
        amp = device.type == "cuda" and not args.no_amp
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=1024.0)
        contract = vars(args).copy()
        contract.update({
            "schema": "interweave_stage2_fullbody_contract_v2",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "world_size": world_size,
            "global_batch_size": args.batch_size * world_size,
            "train_records": len(train_dataset), "validation_records": len(val_dataset),
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "initialization": init_report,
            "manifest_sha256": _sha256(args.manifest),
            "hand_cache_manifest_sha256": _sha256(args.hand_cache_manifest),
            "stats_sha256": _sha256(args.stats),
            "diffusion": {"steps": diffusion.steps, "log_snr_shifts": diffusion.log_snr_shifts,
                          "asymmetric_ranges": diffusion.ranges},
        })
        if rank == 0 and not args.resume:
            _atomic_json(output / "run_contract.json", contract)
            _atomic_json(output / "status.json", {"status": "running", "epoch": 0, "global_step": 0})

        start_epoch, global_step, best = 0, 0, float("inf")
        if args.resume:
            payload = torch.load(args.resume, map_location=device)
            bare_model = model.module if isinstance(model, DistributedDataParallel) else model
            bare_model.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            scaler.load_state_dict(payload["scaler"])
            start_epoch = int(payload["epoch"]) + 1
            global_step = int(payload["global_step"])
            best = float(payload["best_validation_loss"])
        metrics_path = output / "metrics.jsonl"
        consecutive_skips = 0

        for epoch in range(start_epoch, args.epochs):
            model.train()
            train_dataset.set_epoch(epoch)
            val_dataset.set_epoch(epoch)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            geometry_scale = min(1.0, (epoch + 1) / max(args.geometry_ramp_epochs, 1))
            epoch_loss = torch.zeros(2, device=device, dtype=torch.float64)
            for step, raw in enumerate(train_loader):
                if args.max_train_steps > 0 and step >= args.max_train_steps:
                    break
                batch = _move(raw, device)
                optimizer.zero_grad(set_to_none=True)
                loss, terms = _forward_terms(
                    model, diffusion, normalizer, core_loss, geometry_loss, batch,
                    geometry_scale, amp,
                    contact_goal_weight=args.contact_goal_weight,
                    contact_projection_strength=args.contact_projection_strength,
                    contact_projection_max_distance=args.contact_projection_max_distance,
                    contact_projection_offset=args.contact_projection_offset,
                    contact_projection_threshold=args.contact_projection_threshold,
                )
                finite = torch.tensor(float(torch.isfinite(loss)), device=device)
                if world_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError(f"non-finite loss at epoch={epoch} step={step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                finite = torch.tensor(float(torch.isfinite(grad_norm)), device=device)
                if world_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    consecutive_skips += 1
                    if not amp or consecutive_skips > args.max_consecutive_amp_skips:
                        raise FloatingPointError(
                            f"non-finite gradient at epoch={epoch} step={step}; "
                            f"consecutive_skips={consecutive_skips}"
                        )
                    scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
                    continue
                consecutive_skips = 0
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                epoch_loss += torch.tensor([float(loss.detach()), 1.0], device=device)
                if global_step == 1 or global_step % args.log_interval == 0:
                    values = _reduce_terms(terms, world_size)
                    if rank == 0:
                        row = {"split": "train", "epoch": epoch, "step": step,
                               "global_step": global_step, "lr": scheduler.get_last_lr()[0],
                               "geometry_scale": geometry_scale, "grad_norm": float(grad_norm), **values}
                        with metrics_path.open("a") as handle:
                            handle.write(json.dumps(row, sort_keys=True) + "\n")
                        print(json.dumps(row, sort_keys=True), flush=True)
            if world_size > 1:
                dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
            if not epoch_loss[1].item():
                raise RuntimeError("training DataLoader produced no successful updates")
            validation = _validate(
                model, diffusion, normalizer, core_loss, geometry_loss,
                val_loader, args, device, world_size, epoch,
            )
            if rank == 0:
                mean_train = float(epoch_loss[0] / epoch_loss[1])
                row = {"split": "validation", "epoch": epoch, "global_step": global_step,
                       "mean_train_loss": mean_train, **validation}
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                print(json.dumps(row, sort_keys=True), flush=True)
                improved = validation["loss"] < best
                best = min(best, validation["loss"])
                payload = _checkpoint(
                    model, optimizer, scheduler, scaler, epoch, global_step, best, contract
                )
                _atomic_save(payload, output / "checkpoints" / "latest.pt")
                if improved:
                    _atomic_save(payload, output / "checkpoints" / "best.pt")
                if (epoch + 1) % args.checkpoint_interval == 0:
                    _atomic_save(payload, output / "checkpoints" / f"epoch_{epoch + 1:04d}.pt")
                _atomic_json(output / "status.json", {
                    "status": "running", "epoch": epoch + 1, "global_step": global_step,
                    "best_validation_loss": best,
                })
            if world_size > 1:
                dist.barrier()
        if rank == 0:
            _atomic_json(output / "status.json", {
                "status": "complete", "epoch": args.epochs, "global_step": global_step,
                "best_validation_loss": best,
                "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            })
    except Exception:
        if rank == 0:
            output = Path(args.output_dir).resolve()
            if output.is_dir():
                _atomic_json(output / "status.json", {
                    "status": "failed", "failed_at": dt.datetime.now(dt.timezone.utc).isoformat()
                })
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
