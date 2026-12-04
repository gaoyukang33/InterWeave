#!/usr/bin/env python3
"""Train Stage2 v5 persistent-anchor iterative relation repair."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, Mapping

import torch
import torch.distributed as dist
import pytorch3d.transforms as transforms
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from diffusion.fullbody_diffusion import FullbodyGaussianDiffusion
from models.fullbody_backbone import (
    GATED_MODALITIES, MODALITIES, UPPER_ROTATION_CHANNELS,
    neutral_hand_rot6d_like,
)
from models.stage2_refiner import (
    RELATION_SCALE_METERS,
    SITES_PER_HAND,
    InterWeaveRefiner,
    dense_relation_field,
    persistent_surface_anchors,
    world_to_object_sites,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer
from stage2_relation_repair_losses import (
    RelationMotionClosureLoss,
    Stage2RelationRepairCoreLoss,
    select_contact_sites,
)
from stage2_light_geometry import Stage2LIGHTGeometryLoss
from stage2_train_core import (
    _atomic_json,
    _atomic_save,
    _dataset,
    _distributed,
    _loader,
    _lr_schedule,
    _move,
    _seed,
    _sha256,
)


METRIC_NAMES = (
    "loss", "core_loss", "geometry_loss", "relation_motion_loss",
    "contact_gap", "hand_vertex", "penetration", "scene_penetration",
    "grasp_stability", "interaction_relation", "contact_acceleration",
    "root_translation", "root_geodesic", "lower_geodesic",
    "upper_geodesic", "object_translation", "object_geodesic",
    "hand_geodesic", "contact", "velocity", "acceleration",
    "gate_supervision", "correction_regularization",
    "relation_x0", "relation_closure", "site_reconstruction",
    "relation_contact_gap", "tangent_slip", "contact_stick",
    "contact_topology", "contact_topology_precision",
    "contact_topology_recall", "contact_topology_f1",
    "contact_topology_positive_fraction", "contact_topology_positive_weight",
    "anchor_consistency", "object_translation_saturation",
    "object_rotation_saturation",
) + tuple(f"{name}_x0" for name in MODALITIES) + tuple(
    f"{name}_gate" for name in GATED_MODALITIES
) + tuple(f"{name}_gate_target" for name in GATED_MODALITIES)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--contiguous-validation", action="store_true")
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
    parser.add_argument("--geometry-ramp-epochs", type=int, default=5)
    parser.add_argument("--velocity-weight", type=float, default=0.25)
    parser.add_argument("--acceleration-weight", type=float, default=0.1)
    parser.add_argument("--interaction-relation-weight", type=float, default=1.0)
    parser.add_argument("--contact-acceleration-weight", type=float, default=0.5)
    parser.add_argument("--correction-regularization-weight", type=float, default=0.02)
    parser.add_argument("--relation-x0-weight", type=float, default=1.0)
    parser.add_argument("--relation-closure-weight", type=float, default=2.0)
    parser.add_argument("--site-reconstruction-weight", type=float, default=0.5)
    parser.add_argument("--relation-contact-gap-weight", type=float, default=4.0)
    parser.add_argument("--relation-slip-weight", type=float, default=4.0)
    parser.add_argument("--contact-stick-weight", type=float, default=1.0)
    parser.add_argument("--contact-topology-weight", type=float, default=0.5)
    parser.add_argument("--legacy-geometry-weight", type=float, default=0.25)
    parser.add_argument("--max-object-translation", type=float, default=0.05)
    parser.add_argument("--max-object-rotation-degrees", type=float, default=12.0)
    parser.add_argument("--iterative-state-probability", type=float, default=0.5)
    parser.add_argument("--iterative-state-max-fraction", type=float, default=0.75)
    parser.add_argument("--anchor-consistency-weight", type=float, default=4.0)
    parser.add_argument("--selection-contact-gap-weight", type=float, default=20.0)
    parser.add_argument("--selection-slip-weight", type=float, default=100.0)
    parser.add_argument("--selection-topology-weight", type=float, default=0.25)
    parser.add_argument("--selection-hand-vertex-weight", type=float, default=0.5)
    parser.add_argument("--selection-object-geodesic-weight", type=float, default=0.5)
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


def _load_initial_weights(model, path: str, device) -> Dict[str, object]:
    payload = torch.load(path, map_location=device)
    schema = payload.get("schema") if isinstance(payload, dict) else None
    supported = {
        model.checkpoint_schema,
        "interweave_stage2_relation_repair_train_v4_pair",
    }
    if schema not in supported:
        raise ValueError(
            f"Stage2 v5 cannot initialize from checkpoint schema {schema!r}"
        )
    incompatible = model.load_state_dict(
        payload["model"], strict=schema == model.checkpoint_schema
    )
    if schema != model.checkpoint_schema:
        allowed = {
            "anchor_input.0.weight", "anchor_input.0.bias",
            "anchor_input.2.weight", "anchor_input.2.bias",
            "anchor_gate.weight", "anchor_gate.bias",
        }
        if set(incompatible.missing_keys) != allowed or incompatible.unexpected_keys:
            raise RuntimeError(
                "unsafe v4 -> v5 migration: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        # Start from exactly the v4 behavior. The anchor branch is enabled by
        # fine-tuning instead of injecting random conditioning into a mature
        # v4 denoiser on the first step.
        with torch.no_grad():
            model.anchor_gate.weight.zero_()
            model.anchor_gate.bias.zero_()
    return {
        "mode": "v5_strict" if schema == model.checkpoint_schema else "v4_backbone",
        "path": str(Path(path).resolve()),
        "source_schema": schema,
    }


def _limit_vector(value: torch.Tensor, maximum: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    return value * (float(maximum) / norm.clamp_min(float(maximum))).clamp_max(1.0)


def _blend_rotation(base: torch.Tensor, target: torch.Tensor, amount: torch.Tensor) -> torch.Tensor:
    base_matrix = transforms.rotation_6d_to_matrix(base)
    target_matrix = transforms.rotation_6d_to_matrix(target)
    delta = transforms.matrix_to_axis_angle(base_matrix.transpose(-1, -2) @ target_matrix)
    while amount.ndim < delta.ndim:
        amount = amount.unsqueeze(-1)
    return transforms.matrix_to_rotation_6d(
        base_matrix @ transforms.axis_angle_to_matrix(delta * amount)
    )


def _iterative_training_base(
    model,
    stage1_state: torch.Tensor,
    target_state: torch.Tensor,
    base_hand: torch.Tensor,
    target_hand: torch.Tensor,
    probability: float,
    max_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample states along the Stage1-to-GT path for iterative repair training."""
    if not model.training or probability <= 0.0 or max_fraction <= 0.0:
        return stage1_state, base_hand
    batch = stage1_state.shape[0]
    enabled = (
        torch.rand(batch, 1, 1, device=stage1_state.device) < float(probability)
    ).to(stage1_state.dtype)
    fraction = enabled * torch.rand_like(enabled) * float(max_fraction)
    state = stage1_state.clone()
    state[..., 9:12] = stage1_state[..., 9:12] + fraction * (
        target_state[..., 9:12] - stage1_state[..., 9:12]
    )
    state[..., 12:18] = _blend_rotation(
        stage1_state[..., 12:18], target_state[..., 12:18], fraction
    )
    upper_index = torch.as_tensor(
        UPPER_ROTATION_CHANNELS, device=stage1_state.device
    )
    upper_base = stage1_state.index_select(-1, upper_index).reshape(
        *stage1_state.shape[:2], -1, 6
    )
    upper_target = target_state.index_select(-1, upper_index).reshape_as(upper_base)
    upper = _blend_rotation(upper_base, upper_target, fraction).flatten(-2)
    state = state.index_copy(-1, upper_index, upper)
    state[..., 18:99] = model._rebuild_body_positions(stage1_state, state)
    hand = _blend_rotation(
        base_hand.reshape(*base_hand.shape[:2], 30, 6),
        target_hand.reshape(*target_hand.shape[:2], 30, 6),
        fraction,
    ).flatten(-2)
    return state, hand


def _forward_terms(
    model,
    diffusion,
    normalizer,
    core_loss,
    geometry_loss,
    relation_loss,
    batch,
    geometry_scale,
    legacy_geometry_weight,
    iterative_state_probability,
    iterative_state_max_fraction,
    anchor_consistency_weight,
    amp,
):
    frame = torch.arange(
        batch["valid_mask"].shape[1], device=batch["valid_mask"].device
    )[None]
    train_mask = batch["valid_mask"].bool() & (frame >= 2)
    lengths = batch["valid_mask"].long().sum(dim=1)
    object_train_mask = train_mask & (frame < lengths[:, None] - 1)
    bare_model = model.module if isinstance(model, DistributedDataParallel) else model
    base_hand = batch.get("coarse_hand_rot6d")
    if base_hand is None:
        base_hand = neutral_hand_rot6d_like(batch["hand_rot6d"])
    elif base_hand.shape != batch["hand_rot6d"].shape:
        raise ValueError("coarse_hand_rot6d must match hand_rot6d")
    repair_state, repair_hand = _iterative_training_base(
        bare_model,
        batch["stage1_state"],
        batch["target_state"],
        base_hand,
        batch["hand_rot6d"],
        iterative_state_probability,
        iterative_state_max_fraction,
    )
    clean_metric = bare_model.clean_targets(
        repair_state, batch["target_state"], batch["hand_rot6d"]
    )
    raw_object = clean_metric["object"]
    translation_saturation = (
        torch.linalg.vector_norm(raw_object[..., :3], dim=-1)
        > bare_model.max_object_translation
    )
    rotation_saturation = (
        torch.linalg.vector_norm(raw_object[..., 3:6], dim=-1)
        > bare_model.max_object_rotation
    )
    clean_metric["object"] = torch.cat((
        _limit_vector(raw_object[..., :3], bare_model.max_object_translation),
        _limit_vector(raw_object[..., 3:6], bare_model.max_object_rotation),
    ), dim=-1)

    # A single no-grad geometry call produces both GT and Stage1-conditioned
    # sites.  The predicted geometry call below is reused by both loss groups.
    batch_size = batch["stage1_state"].shape[0]
    with torch.no_grad():
        target_and_coarse_vertices = geometry_loss.geometry(
            torch.cat((batch["target_state"], repair_state), dim=0),
            torch.cat((batch["hand_rot6d"], repair_hand), dim=0),
            torch.cat((batch["betas"], batch["betas"]), dim=0),
            list(batch["gender"]) + list(batch["gender"]),
        )
        target_vertices = target_and_coarse_vertices[:batch_size]
        coarse_vertices = target_and_coarse_vertices[batch_size:]
        target_sites = select_contact_sites(target_vertices)
        coarse_sites = select_contact_sites(coarse_vertices)
        clean_relation = dense_relation_field(
            target_sites,
            batch["target_state"],
            batch["object_rest_points"],
            batch["object_rest_normals"],
            object_rotation_reference=batch["object_rotation_reference"],
            canonical_to_world=batch["canonical_to_world"],
        )
        coarse_relation = dense_relation_field(
            coarse_sites,
            repair_state,
            batch["object_rest_points"],
            batch["object_rest_normals"],
            object_rotation_reference=batch["object_rotation_reference"],
            canonical_to_world=batch["canonical_to_world"],
        )
        anchor_contact = (
            (batch["target_state"][..., 225:227] > 0)
            & batch["contact_valid_mask"][..., :2].bool()
        )
        persistent_anchor = persistent_surface_anchors(
            coarse_sites,
            repair_state,
            batch["object_rest_points"],
            anchor_contact,
            valid_mask=batch["valid_mask"],
            object_rotation_reference=batch["object_rotation_reference"],
            canonical_to_world=batch["canonical_to_world"],
        )

    clean = normalizer.normalize_dict(clean_metric)
    noisy, levels, _ = diffusion.noise_clean_targets(clean)
    noisy_relation = diffusion.q_sample(
        "hand", clean_relation, levels["hand"]
    )
    relation_levels = dict(levels)
    relation_levels["relation"] = levels["hand"]
    with torch.cuda.amp.autocast(enabled=amp):
        prediction = model(
            *(noisy[name] for name in MODALITIES),
            noisy_relation,
            repair_state,
            relation_levels,
            valid_mask=batch["valid_mask"],
            object_points=batch["object_rest_points"],
            object_normals=batch["object_rest_normals"],
            object_mask=batch["object_mask"],
            scene_points=batch["scene_points"], betas=batch["betas"],
            coarse_hand_rot6d=repair_hand,
            coarse_relation=coarse_relation,
            persistent_anchor=persistent_anchor,
        )
    prediction = {key: value.float() for key, value in prediction.items()}
    core = core_loss(
        prediction, clean, clean_metric, batch["target_state"][..., 225:229],
        train_mask, object_mask=batch["object_mask"],
        object_valid_mask=object_train_mask,
        contact_valid_mask=batch["contact_valid_mask"],
        contact_confidence=batch["contact_confidence"], base_hand=repair_hand,
    )
    metric_prediction = normalizer.denormalize_predictions(prediction)
    assembled = bare_model.assemble_prediction(
        repair_state, metric_prediction,
        valid_mask=batch["valid_mask"], base_hand=repair_hand,
    )
    predicted_vertices = geometry_loss.geometry(
        assembled["refined_state"].float(),
        assembled["hand_rot6d"].float(),
        batch["betas"].float(),
        batch["gender"],
    )
    predicted_sites = select_contact_sites(predicted_vertices)
    predicted_local = world_to_object_sites(
        predicted_sites,
        assembled["refined_state"].float(),
        object_rotation_reference=batch["object_rotation_reference"].float(),
        canonical_to_world=batch["canonical_to_world"].float(),
    )
    anchor_goal = persistent_anchor[..., :3] * RELATION_SCALE_METERS
    anchor_mask = (
        (persistent_anchor[..., 3] > 0.5)
        & train_mask.unsqueeze(-1)
        & batch["object_mask"].bool()[:, None, None]
    )
    anchor_error = torch.linalg.vector_norm(
        predicted_local - anchor_goal, dim=-1
    )
    anchor_confidence = (
        batch["contact_confidence"][..., :2]
        .float()
        .clamp_min(0.0)
        .repeat_interleave(SITES_PER_HAND, dim=-1)
    )
    anchor_weight = anchor_mask.to(anchor_error.dtype) * anchor_confidence
    anchor_consistency = (anchor_error * anchor_weight).sum() / (
        anchor_weight.sum().clamp_min(1.0)
    )
    relation = relation_loss(
        prediction,
        clean_relation,
        assembled["refined_state"].float(),
        assembled["hand_rot6d"].float(),
        batch["target_state"].float(),
        batch["hand_rot6d"].float(),
        batch["betas"].float(),
        batch["gender"],
        batch["object_rest_points"].float(),
        batch["object_rest_normals"].float(),
        train_mask,
        batch["object_mask"],
        batch["contact_valid_mask"],
        batch["contact_confidence"],
        predicted_sites=predicted_sites,
        target_sites=target_sites,
        object_rotation_reference=batch["object_rotation_reference"].float(),
        canonical_to_world=batch["canonical_to_world"].float(),
    )
    if float(legacy_geometry_weight) > 0.0:
        geometry = geometry_loss(
            assembled["refined_state"].float(), assembled["hand_rot6d"].float(),
            batch["target_state"].float(), batch["hand_rot6d"].float(),
            batch["betas"].float(), batch["gender"],
            batch["object_rest_points"].float(),
            batch["object_rotation_reference"].float(),
            batch["canonical_to_world"].float(), train_mask,
            batch["object_mask"], batch["contact_valid_mask"],
            batch.get("object_sdf"), batch.get("object_sdf_centroid"),
            batch.get("object_sdf_extents"), batch.get("object_sdf_index"),
            batch.get("scene_sdf"), batch.get("scene_sdf_centroid"),
            batch.get("scene_sdf_extents"), batch.get("scene_sdf_index"),
            predicted_vertices_override=predicted_vertices,
            target_vertices_override=target_vertices,
        )
    else:
        zero = predicted_vertices.sum() * 0.0
        geometry = {
            name: zero for name in (
                "geometry_loss", "contact_gap", "hand_vertex", "penetration",
                "scene_penetration", "grasp_stability",
                "interaction_relation", "contact_acceleration",
            )
        }
    loss = (
        core["loss"]
        + relation["relation_motion_loss"]
        + float(anchor_consistency_weight) * anchor_consistency
        + float(geometry_scale)
        * float(legacy_geometry_weight)
        * geometry["geometry_loss"]
    )
    terms: Dict[str, torch.Tensor] = {
        "loss": loss,
        "core_loss": core["loss"],
        "anchor_consistency": anchor_consistency,
        "object_translation_saturation": (
            translation_saturation & object_train_mask
        ).sum().float() / object_train_mask.sum().clamp_min(1),
        "object_rotation_saturation": (
            rotation_saturation & object_train_mask
        ).sum().float() / object_train_mask.sum().clamp_min(1),
        **{
            ("relation_contact_gap" if name == "contact_gap" else name): value
            for name, value in relation.items()
            if torch.is_tensor(value) and value.ndim == 0
        },
    }
    terms.update({
        name: geometry[name] for name in (
            "geometry_loss", "contact_gap", "hand_vertex", "penetration",
            "scene_penetration", "grasp_stability", "interaction_relation",
            "contact_acceleration",
        )
    })
    terms.update({
        name: core[name] for name in METRIC_NAMES
        if name in core and name not in terms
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
def _validate(
    model, diffusion, normalizer, core_loss, geometry_loss, relation_loss,
    loader, args, device, world_size, epoch,
):
    model.eval()
    totals = torch.zeros(len(METRIC_NAMES), device=device, dtype=torch.float64)
    count = torch.zeros(1, device=device, dtype=torch.float64)
    geometry_scale = min(1.0, (epoch + 1) / max(args.geometry_ramp_epochs, 1))
    for step, raw in enumerate(loader):
        if args.validation_steps > 0 and step >= args.validation_steps:
            break
        batch = _move(raw, device)
        _, terms = _forward_terms(
            model, diffusion, normalizer, core_loss, geometry_loss,
            relation_loss, batch, geometry_scale, args.legacy_geometry_weight,
            args.iterative_state_probability,
            args.iterative_state_max_fraction,
            args.anchor_consistency_weight,
            amp=device.type == "cuda" and not args.no_amp,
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
    return {
        name: float(value)
        for name, value in zip(METRIC_NAMES, (totals / count).cpu())
    }


def _validation_score(validation: Mapping[str, float], args) -> float:
    """Rank checkpoints by motion loss plus contact-critical validation terms."""
    return (
        float(validation["loss"])
        + args.selection_contact_gap_weight
        * float(validation["relation_contact_gap"])
        + args.selection_slip_weight * float(validation["tangent_slip"])
        + args.selection_topology_weight
        * (1.0 - float(validation["contact_topology_f1"]))
        + args.selection_hand_vertex_weight * float(validation["hand_vertex"])
        + args.selection_object_geodesic_weight
        * float(validation["object_geodesic"])
    )


def _checkpoint(
    model, optimizer, scheduler, scaler, epoch, step,
    best_loss, best_score, score, contract,
):
    bare_model = model.module if isinstance(model, DistributedDataParallel) else model
    return {
        "schema": bare_model.checkpoint_schema,
        "model": bare_model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "epoch": epoch, "global_step": step,
        "best_validation_loss": best_loss,
        "best_validation_score": best_score,
        "validation_score": score,
        "contract": contract,
    }


def main() -> None:
    args = _parse_args()
    rank, local_rank, world_size, device = _distributed(args)
    output = Path(args.output_dir).resolve()
    try:
        _seed(args.seed, rank)
        if rank == 0:
            if output.exists() and any(output.iterdir()) and not args.resume:
                raise FileExistsError(f"formal output directory is non-empty: {output}")
            output.mkdir(parents=True, exist_ok=True)
            (output / "checkpoints").mkdir(exist_ok=True)
        if world_size > 1:
            dist.barrier()

        train_dataset = _dataset(args, "train", rank)
        val_dataset = _dataset(args, "val", rank)
        train_dataset.stable_object_sampling = True
        val_dataset.stable_object_sampling = True
        train_loader, train_sampler = _loader(
            train_dataset, args, rank, world_size, True
        )
        val_loader, val_sampler = _loader(val_dataset, args, rank, world_size, False)
        model = InterWeaveRefiner(
            dim_model=args.dim, num_heads=8, num_layers=args.layers,
            ff_dim=args.dim * 4, dropout=0.1, preserve_prefix_frames=2,
            relation_points=args.object_points,
            max_object_translation=args.max_object_translation,
            max_object_rotation_degrees=args.max_object_rotation_degrees,
        ).to(device)
        diffusion = FullbodyGaussianDiffusion().to(device)
        normalizer = Stage2FullbodyNormalizer(args.stats).to(device)
        core_loss = Stage2RelationRepairCoreLoss(
            normalizer, velocity_weight=args.velocity_weight,
            acceleration_weight=args.acceleration_weight,
            correction_regularization_weight=args.correction_regularization_weight,
        ).to(device)
        geometry_loss = Stage2LIGHTGeometryLoss(
            vertex_stride=1, forward_chunk=128, cdist_chunk=32,
            interaction_relation_weight=args.interaction_relation_weight,
            contact_acceleration_weight=args.contact_acceleration_weight,
        ).to(device)
        relation_loss = RelationMotionClosureLoss(
            relation_x0_weight=args.relation_x0_weight,
            closure_weight=args.relation_closure_weight,
            site_reconstruction_weight=args.site_reconstruction_weight,
            contact_gap_weight=args.relation_contact_gap_weight,
            tangent_slip_weight=args.relation_slip_weight,
            contact_stick_weight=args.contact_stick_weight,
            topology_weight=args.contact_topology_weight,
        ).to(device)
        initialization = None
        if args.init_checkpoint and not args.resume:
            initialization = _load_initial_weights(
                model, args.init_checkpoint, device
            )
        if world_size > 1:
            model = DistributedDataParallel(
                model, device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
                static_graph=True,
                gradient_as_bucket_view=True,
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
            "schema": "interweave_stage2_relation_repair_contract_v5_anchor_iterative",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "world_size": world_size,
            "global_batch_size": args.batch_size * world_size,
            "train_records": len(train_dataset),
            "validation_records": len(val_dataset),
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "initialization": initialization,
            "manifest_sha256": _sha256(args.manifest),
            "hand_cache_manifest_sha256": _sha256(args.hand_cache_manifest),
            "stats_sha256": _sha256(args.stats),
            "stats": str(Path(args.stats).expanduser().resolve()),
            "repair_contract": {
                "root": "hard_preserve", "lower": "hard_preserve",
                "body_positions": "fk_only",
                "surface_sampling": "deterministic_fps",
                "contact_sites": "mano_mesh_palm_plus_five_fingertips_per_hand",
                "contact": "persistent_anchor_conditioned_relation_motion_diffusion",
                "object_update": "training_bounded_iterative_trust_region",
                "long_horizon": "contact_anchor_persists_across_windows",
                "gating": "root_lower_off_upper_object_hand_on",
            },
        })
        if rank == 0 and not args.resume:
            _atomic_json(output / "run_contract.json", contract)
            _atomic_json(
                output / "status.json",
                {"status": "running", "epoch": 0, "global_step": 0},
            )

        start_epoch, global_step = 0, 0
        best_loss, best_score = float("inf"), float("inf")
        if args.resume:
            payload = torch.load(args.resume, map_location=device)
            if payload.get("schema") != InterWeaveRefiner.checkpoint_schema:
                raise ValueError("resume checkpoint is not Stage2 relation-repair v5")
            bare_model = model.module if isinstance(model, DistributedDataParallel) else model
            bare_model.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            scaler.load_state_dict(payload["scaler"])
            start_epoch = int(payload["epoch"]) + 1
            global_step = int(payload["global_step"])
            best_loss = float(payload["best_validation_loss"])
            best_score = float(payload.get("best_validation_score", best_loss))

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
            geometry_scale = min(
                1.0, (epoch + 1) / max(args.geometry_ramp_epochs, 1)
            )
            epoch_loss = torch.zeros(2, device=device, dtype=torch.float64)
            for step, raw in enumerate(train_loader):
                if args.max_train_steps > 0 and step >= args.max_train_steps:
                    break
                batch = _move(raw, device)
                optimizer.zero_grad(set_to_none=True)
                loss, terms = _forward_terms(
                    model, diffusion, normalizer, core_loss, geometry_loss,
                    relation_loss, batch, geometry_scale,
                    args.legacy_geometry_weight,
                    args.iterative_state_probability,
                    args.iterative_state_max_fraction,
                    args.anchor_consistency_weight,
                    amp,
                )
                finite = torch.tensor(float(torch.isfinite(loss)), device=device)
                if world_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError(
                        f"non-finite loss at epoch={epoch} step={step}"
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
                finite = torch.tensor(float(torch.isfinite(grad_norm)), device=device)
                if world_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    consecutive_skips += 1
                    if not amp or consecutive_skips > args.max_consecutive_amp_skips:
                        raise FloatingPointError(
                            f"non-finite gradient at epoch={epoch} step={step}"
                        )
                    scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
                    continue
                consecutive_skips = 0
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                epoch_loss += torch.tensor(
                    [float(loss.detach()), 1.0], device=device
                )
                if global_step == 1 or global_step % args.log_interval == 0:
                    values = _reduce_terms(terms, world_size)
                    if rank == 0:
                        row = {
                            "split": "train", "epoch": epoch, "step": step,
                            "global_step": global_step,
                            "lr": scheduler.get_last_lr()[0],
                            "geometry_scale": geometry_scale,
                            "grad_norm": float(grad_norm), **values,
                        }
                        with metrics_path.open("a") as handle:
                            handle.write(json.dumps(row, sort_keys=True) + "\n")
                        print(json.dumps(row, sort_keys=True), flush=True)
            if world_size > 1:
                dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
            if not epoch_loss[1].item():
                raise RuntimeError("training DataLoader produced no updates")
            validation = _validate(
                model, diffusion, normalizer, core_loss, geometry_loss,
                relation_loss, val_loader, args, device, world_size, epoch,
            )
            if rank == 0:
                selection_score = _validation_score(validation, args)
                row = {
                    "split": "validation", "epoch": epoch,
                    "global_step": global_step,
                    "mean_train_loss": float(epoch_loss[0] / epoch_loss[1]),
                    "selection_score": selection_score,
                    **validation,
                }
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                print(json.dumps(row, sort_keys=True), flush=True)
                improved_score = selection_score < best_score
                improved_loss = validation["loss"] < best_loss
                best_loss = min(best_loss, validation["loss"])
                best_score = min(best_score, selection_score)
                payload = _checkpoint(
                    model, optimizer, scheduler, scaler, epoch, global_step,
                    best_loss, best_score, selection_score, contract,
                )
                _atomic_save(payload, output / "checkpoints" / "latest.pt")
                if improved_score:
                    _atomic_save(payload, output / "checkpoints" / "best.pt")
                if improved_loss:
                    _atomic_save(
                        payload, output / "checkpoints" / "best_loss.pt"
                    )
                if (epoch + 1) % args.checkpoint_interval == 0:
                    _atomic_save(
                        payload,
                        output / "checkpoints" / f"epoch_{epoch + 1:04d}.pt",
                    )
                _atomic_json(output / "status.json", {
                    "status": "running", "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_validation_loss": best_loss,
                    "best_validation_score": best_score,
                })
            if world_size > 1:
                dist.barrier()
        if rank == 0:
            _atomic_json(output / "status.json", {
                "status": "complete", "epoch": args.epochs,
                "global_step": global_step,
                "best_validation_loss": best_loss,
                "best_validation_score": best_score,
                "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            })
    except Exception:
        if rank == 0 and output.is_dir():
            _atomic_json(output / "status.json", {
                "status": "failed",
                "failed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            })
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
