#!/usr/bin/env python3
"""Run Stage-II persistent-anchor iterative repair on Stage-I outputs."""

from __future__ import annotations

import argparse
import glob
import hashlib
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from pytorch3d import transforms
from scipy.ndimage import binary_erosion
import trimesh

from datasets.stage2_rollout import (
    Stage2RolloutDataset,
    make_metric_native229,
)
from diffusion.fullbody_diffusion import FullbodyGaussianDiffusion
from models.motion_state import HOSIStateAdapter, SMPL22_PARENTS
from models.stage2_core import load_hand_surface_offsets
from models.fullbody_backbone import (
    CORRECTION_DIMS,
    LOWER_ROTATION_JOINTS,
    GATED_MODALITIES,
    MODALITIES,
    InterWeaveStage2Fullbody,
)
from models.stage2_refiner import (
    HAND_SITES,
    RELATION_FEATURES,
    InterWeaveRefiner,
    dense_relation_field,
    persistent_surface_anchors,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer
from stage2_light_geometry import SMPLXGeneratedHandGeometry
from stage2_relation_repair_losses import select_contact_sites
from utils import SMPLX_JOINTS_28, create_smplx_model, run_smplx_model, zup_to_yup


SCHEMA = "interweave_stage2_relation_repair_long_v5_anchor_iterative"
WINDOW = 16
PREFIX = 2
STRIDE = 7
CONTACT_ENTER_DISTANCE = 0.36
CONTACT_EXIT_DISTANCE = 0.44


def _load_model(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu")
    if payload.get("schema") != InterWeaveRefiner.checkpoint_schema:
        raise ValueError(f"Unsupported Stage2 checkpoint schema: {payload.get('schema')}")
    contract = payload["contract"]
    model = InterWeaveRefiner(
        dim_model=int(contract["dim"]), num_heads=8,
        num_layers=int(contract["layers"]), ff_dim=int(contract["dim"]) * 4,
        dropout=0.1, preserve_prefix_frames=PREFIX,
        relation_points=int(contract["object_points"]),
        max_object_translation=float(contract.get("max_object_translation", 0.05)),
        max_object_rotation_degrees=float(
            contract.get("max_object_rotation_degrees", 12.0)
        ),
    )
    model.load_state_dict(payload["model"], strict=True)
    return (
        model.to(device).eval(), contract,
        int(payload.get("epoch", -1)), int(payload.get("global_step", -1)),
    )


def _world_joints(
    human: dict, device: torch.device, model_root: str, chunk: int = 128
) -> torch.Tensor:
    pose = torch.as_tensor(human["pose_pred"], dtype=torch.float32, device=device)
    root = torch.as_tensor(human["root_trans"], dtype=torch.float32, device=device)
    betas = torch.as_tensor(human["betas"], dtype=torch.float32, device=device)
    gender = str(human["gender"])
    model = create_smplx_model(
        gender, device, batch_size=1, model_root=model_root
    )
    result = []
    for start in range(0, len(pose), chunk):
        end = min(start + chunk, len(pose))
        _, joints = run_smplx_model(
            pose[start:end], root[start:end], betas[None].expand(end - start, -1),
            gender, joints_ind=SMPLX_JOINTS_28, smpl_model=model,
        )
        result.append(zup_to_yup(joints).cpu())
    del model
    return torch.cat(result)


def _legacy_global_rotations(human: dict) -> torch.Tensor:
    pose = torch.as_tensor(human["pose_pred"], dtype=torch.float32)
    frame = str(human.get("smplx_param_frame", "legacy_z_up"))
    if frame == "legacy_z_up":
        pose = zup_to_yup(pose.clone())
    elif frame != "native_y_up_pelvis_aligned":
        raise ValueError(f"Unsupported SMPL-X parameter frame: {frame}")
    local = transforms.axis_angle_to_matrix(pose)
    world = [local[:, 0]]
    for joint in range(1, 22):
        world.append(world[SMPL22_PARENTS[joint]] @ local[:, joint])
    return torch.stack(world, dim=1)


def _load_object_surface(
    root: Path, name: str, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mesh = trimesh.load_mesh(root / f"{name}.ply", process=False)
    points = zup_to_yup(torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32))
    normals = zup_to_yup(
        torch.as_tensor(
            np.asarray(mesh.vertex_normals, dtype=np.float32).copy()
        )
    )
    index = Stage2RolloutDataset._farthest_point_indices(points, count)
    return points.index_select(0, index), torch.nn.functional.normalize(
        normals.index_select(0, index), dim=-1, eps=1e-6
    )


def _load_scene_points(root: Path, name: str, count: int) -> torch.Tensor:
    occupancy = np.asarray(np.load(root / f"{name}.npy"), dtype=bool)
    surface = occupancy & ~binary_erosion(occupancy)
    index = np.argwhere(surface)
    if not len(index):
        raise ValueError(f"Scene has no surface voxels: {name}")
    lower = np.asarray([-3.0, 0.0, -4.0], dtype=np.float32)
    upper = np.asarray([3.0, 2.0, 4.0], dtype=np.float32)
    spacing = (upper - lower) / np.asarray(occupancy.shape, dtype=np.float32)
    points = lower + (index.astype(np.float32) + 0.5) * spacing
    select = np.linspace(0, len(points) - 1, count, dtype=np.int64)
    return torch.from_numpy(points[select])


def _yaw(rotation: torch.Tensor) -> torch.Tensor:
    return torch.atan2(rotation[0, 2], rotation[2, 2])


def _yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack((
        torch.stack((c, c.new_zeros(()), s)),
        torch.stack((c.new_zeros(()), c.new_ones(()), c.new_zeros(()))),
        torch.stack((-s, c.new_zeros(()), c)),
    ))


def _pack_world(
    joints: torch.Tensor, rotations: torch.Tensor, obj_t: torch.Tensor,
    obj_r: torch.Tensor, contacts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if contacts is None:
        contacts = torch.zeros(
            *joints.shape[:-2], 4, dtype=joints.dtype, device=joints.device
        )
    return make_metric_native229(
        joints, transforms.matrix_to_rotation_6d(rotations), obj_t, obj_r, contacts,
    )


def _canonicalize(
    state_world: torch.Tensor, scene_world: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    adapter = HOSIStateAdapter()
    legacy = adapter.internal_to_legacy(state_world)
    joints = legacy[:, :84].reshape(-1, 28, 3)
    rotations = transforms.rotation_6d_to_matrix(legacy[:, 84:216].reshape(-1, 22, 6))
    obj_t = legacy[:, 216:219]
    obj_r = legacy[:, 219:228].reshape(-1, 3, 3)
    contacts = legacy[:, 228:232]
    origin = joints[0, 0].clone()
    origin[1] = 0.0
    heading = _yaw_matrix(_yaw(rotations[0, 0]))
    inverse = heading.T
    joints_local = torch.einsum("ij,tkj->tki", inverse, joints - origin)
    rotations_local = torch.einsum("ij,tkjl->tkil", inverse, rotations)
    object_local = torch.einsum("ij,tj->ti", inverse, obj_t - origin)
    object_reference = obj_r[0].clone()
    object_rot_local = obj_r @ object_reference.T
    scene_local = torch.einsum("ij,nj->ni", inverse, scene_world - origin)
    return (
        _pack_world(
            joints_local, rotations_local, object_local, object_rot_local, contacts
        ),
        scene_local, origin, heading, object_reference,
    )


def _decanonicalize(
    state_local: torch.Tensor, origin: torch.Tensor, heading: torch.Tensor,
    object_reference: torch.Tensor,
) -> torch.Tensor:
    adapter = HOSIStateAdapter()
    legacy = adapter.internal_to_legacy(state_local)
    joints = legacy[:, :84].reshape(-1, 28, 3)
    rotations = transforms.rotation_6d_to_matrix(legacy[:, 84:216].reshape(-1, 22, 6))
    obj_t = legacy[:, 216:219]
    obj_r = legacy[:, 219:228].reshape(-1, 3, 3)
    contacts = legacy[:, 228:232]
    joints = torch.einsum("ij,tkj->tki", heading, joints) + origin
    rotations = torch.einsum("ij,tkjl->tkil", heading, rotations)
    obj_t = torch.einsum("ij,tj->ti", heading, obj_t) + origin
    obj_r = obj_r @ object_reference
    return _pack_world(joints, rotations, obj_t, obj_r, contacts)


def _project_rotations(value: torch.Tensor) -> torch.Tensor:
    return transforms.matrix_to_rotation_6d(
        transforms.rotation_6d_to_matrix(value)
    )


def _project_state_rotations(state: torch.Tensor) -> torch.Tensor:
    state = state.clone()
    state[..., 3:9] = _project_rotations(state[..., 3:9])
    state[..., 12:18] = _project_rotations(state[..., 12:18])
    state[..., 99:225] = _project_rotations(
        state[..., 99:225].reshape(*state.shape[:-1], 21, 6)
    ).flatten(-2)
    return state


def _relative_axis_angle(base: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    base_matrix = transforms.rotation_6d_to_matrix(base)
    target_matrix = transforms.rotation_6d_to_matrix(target)
    return transforms.matrix_to_axis_angle(
        base_matrix.transpose(-1, -2) @ target_matrix
    )


def _compose_axis_angle(base: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    base_matrix = transforms.rotation_6d_to_matrix(base)
    refined = base_matrix @ transforms.axis_angle_to_matrix(correction)
    return transforms.matrix_to_rotation_6d(refined)


def _trust_region_state_update(
    base: torch.Tensor, refined: torch.Tensor, step: float,
) -> torch.Tensor:
    """Take one linear/SO(3) trust-region step toward a repair prediction."""
    alpha = float(step)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("trust-region step must be in (0, 1]")
    output = base.clone()
    for channels in (slice(0, 3), slice(9, 12), slice(18, 99), slice(225, 229)):
        output[..., channels] = base[..., channels] + alpha * (
            refined[..., channels] - base[..., channels]
        )
    for channels in (slice(3, 9), slice(12, 18)):
        output[..., channels] = _compose_axis_angle(
            base[..., channels],
            alpha * _relative_axis_angle(
                base[..., channels], refined[..., channels]
            ),
        )
    output[..., 99:225] = _compose_axis_angle(
        base[..., 99:225].reshape(*base.shape[:-1], 21, 6),
        alpha * _relative_axis_angle(
            base[..., 99:225].reshape(*base.shape[:-1], 21, 6),
            refined[..., 99:225].reshape(*base.shape[:-1], 21, 6),
        ),
    ).flatten(-2)
    return output


def _trust_region_hand_update(
    base: torch.Tensor, refined: torch.Tensor, step: float,
) -> torch.Tensor:
    """Take one SO(3) trust-region step for all 30 hand joints."""
    alpha = float(step)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("hand trust-region step must be in [0, 1]")
    if alpha == 0.0:
        return base
    base_joint = base.reshape(*base.shape[:-1], 30, 6)
    refined_joint = refined.reshape(*refined.shape[:-1], 30, 6)
    return _compose_axis_angle(
        base_joint,
        alpha * _relative_axis_angle(base_joint, refined_joint),
    ).flatten(-2)


def _pad(value: torch.Tensor, length: int = WINDOW) -> torch.Tensor:
    if len(value) == length:
        return value
    return torch.cat((value, value[-1:].expand(length - len(value), *value.shape[1:])), dim=0)


def _noise(
    sample_id: str,
    frames: int,
    device: torch.device,
    dtype: torch.dtype,
    relation_points: int,
):
    digest = hashlib.sha256(f"{sample_id}|stage2-long-v4-pair".encode()).hexdigest()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(digest[:16], 16) % (2**63 - 1))
    result = {}
    for name in MODALITIES:
        shape = (1, frames, CORRECTION_DIMS[name])
        result[name] = (
            torch.zeros(shape, device=device, dtype=dtype)
            if name in ("root", "lower")
            else torch.randn(
                shape, generator=generator, device=device, dtype=dtype
            )
        )
    result["relation"] = torch.randn(
        (1, frames, HAND_SITES, relation_points, RELATION_FEATURES),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    return result


def _estimate_stage1_contacts(
    state: torch.Tensor,
    object_points: torch.Tensor,
    enter_distance: float = CONTACT_ENTER_DISTANCE,
    exit_distance: float = CONTACT_EXIT_DISTANCE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate left/right contact episodes when legacy Stage1 has no labels."""
    joints = InterWeaveStage2Fullbody._joint_positions_world(state[None])[0]
    wrists = joints[:, [20, 21]]
    rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
    surface_world = (
        torch.einsum("tij,pj->tpi", rotation, object_points)
        + state[..., 9:12].unsqueeze(-2)
    )
    surface_per_hand = surface_world[:, None].expand(-1, 2, -1, -1)
    distance = torch.cdist(
        wrists.reshape(-1, 1, 3),
        surface_per_hand.reshape(-1, object_points.shape[0], 3),
    ).amin(dim=(-1, -2)).reshape(len(state), 2)
    contact = torch.zeros_like(distance, dtype=torch.bool)
    active = torch.zeros(2, dtype=torch.bool, device=distance.device)
    for frame in range(len(state)):
        active = torch.where(
            active,
            distance[frame] <= float(exit_distance),
            distance[frame] <= float(enter_distance),
        )
        contact[frame] = active
    return contact.to(state.dtype), distance


def _masked_mse(value: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    mask = valid_mask.to(dtype=value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    return ((value - target).square() * mask).sum() / mask.sum().clamp_min(1.0)


def _contact_distance_loss(
    refined_state: torch.Tensor,
    stage1_state: torch.Tensor,
    object_points: torch.Tensor,
    contact_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    hand_surface_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable wrist-to-object-surface loss before any hard projection."""
    # Use the same kinematic rebuild as the final inference path.  This
    # prevents DNO from optimizing independent position residuals that Viser
    # later discards when it reconstructs the SMPL-X mesh from rotations.
    rebuilt_positions = InterWeaveStage2Fullbody._rebuild_body_positions(
        stage1_state, refined_state
    )
    kinematic_state = torch.cat(
        (refined_state[..., :18], rebuilt_positions, refined_state[..., 99:]), dim=-1
    )
    joints = InterWeaveStage2Fullbody._joint_positions_world(kinematic_state)
    wrists = joints[..., (20, 21), :]
    if object_points.ndim == 2:
        object_points = object_points.unsqueeze(0)
    object_rotation = transforms.rotation_6d_to_matrix(refined_state[..., 12:18])
    object_world = torch.einsum(
        "btij,bpj->btpi", object_rotation, object_points.to(refined_state)
    ) + refined_state[..., 9:12].unsqueeze(-2)
    batch, frames = refined_state.shape[:2]
    if hand_surface_offsets is None:
        hand_points = wrists.unsqueeze(-2)
    else:
        body_rotations = InterWeaveStage2Fullbody._joint_rotations_world(refined_state)
        offsets = hand_surface_offsets.to(device=refined_state.device, dtype=refined_state.dtype)
        hand_points = (
            torch.einsum("bthij,hpj->bthpi", body_rotations[..., (20, 21), :, :], offsets)
            + wrists.unsqueeze(-2)
        )
    point_distances = torch.cdist(
        hand_points.reshape(batch * frames, hand_points.shape[-3] * hand_points.shape[-2], 3),
        object_world.reshape(batch * frames, object_world.shape[-2], 3),
    ).min(dim=-1).values
    distances = point_distances.reshape(
        batch, frames, hand_points.shape[-3], hand_points.shape[-2]
    ).min(dim=-1).values
    # Detach the classifier so DNO cannot solve the loss by turning contact off.
    weights = torch.sigmoid(contact_logits).detach().clamp(0.05, 1.0)
    weights = weights * valid_mask.to(dtype=weights.dtype).unsqueeze(-1)
    return (distances * weights).sum() / weights.sum().clamp_min(1.0)


def _stage1_anchor_loss(
    refined_state: torch.Tensor,
    stage1_state: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Keep the stable root, lower-body positions, and lower-body rotations fixed."""
    losses = [_masked_mse(refined_state[..., :9], stage1_state[..., :9], valid_mask)]
    joint_index = torch.as_tensor(
        [joint - 1 for joint in LOWER_ROTATION_JOINTS],
        device=refined_state.device,
    )
    refined_positions = refined_state[..., 18:99].reshape(*refined_state.shape[:-1], 27, 3)
    stage1_positions = stage1_state[..., 18:99].reshape(*stage1_state.shape[:-1], 27, 3)
    losses.append(_masked_mse(
        refined_positions.index_select(-2, joint_index),
        stage1_positions.index_select(-2, joint_index),
        valid_mask,
    ))
    refined_rotations = refined_state[..., 99:225].reshape(*refined_state.shape[:-1], 21, 6)
    stage1_rotations = stage1_state[..., 99:225].reshape(*stage1_state.shape[:-1], 21, 6)
    losses.append(_masked_mse(
        refined_rotations.index_select(-2, joint_index),
        stage1_rotations.index_select(-2, joint_index),
        valid_mask,
    ))
    return sum(losses) / len(losses)


def _blend_rot6d(base: torch.Tensor, predicted: torch.Tensor, scale: float) -> torch.Tensor:
    shape = base.shape
    base_matrix = transforms.rotation_6d_to_matrix(base.reshape(*shape[:-1], 30, 6))
    predicted_matrix = transforms.rotation_6d_to_matrix(
        predicted.reshape(*shape[:-1], 30, 6)
    )
    relative = base_matrix.transpose(-1, -2) @ predicted_matrix
    blended = base_matrix @ transforms.axis_angle_to_matrix(
        transforms.matrix_to_axis_angle(relative) * float(scale)
    )
    return transforms.matrix_to_rotation_6d(blended).reshape(shape)


def _refine(
    coarse_world: torch.Tensor,
    object_points: torch.Tensor,
    object_normals: torch.Tensor,
    scene_world: torch.Tensor,
    betas: torch.Tensor,
    gender: str,
    hand_geometry,
    model,
    normalizer,
    diffusion,
    device: torch.device,
    sample_id: str, ddim_steps: int, modality_scales: dict[str, float],
    blend_mode: str, position_mode: str,
    contact_projection_strength: float,
    contact_projection_max_distance: float,
    contact_projection_offset: float,
    contact_projection_threshold: float,
    repair_passes: int = 2,
    trust_region_step: float = 0.75,
    dno_steps: int = 0, dno_lr: float = 0.05, dno_preserve_weight: float = 0.1,
    dno_ddim_steps: int = 8, dno_edit_mask: str = "upper_hand_object",
    hand_surface_offsets: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    if dno_steps > 0:
        raise ValueError(
            "v5 DNO is disabled; iterative repair already updates generated geometry"
        )
    if repair_passes < 1:
        raise ValueError("repair_passes must be positive")
    if not 0.0 < trust_region_step <= 1.0:
        raise ValueError("trust_region_step must be in (0, 1]")
    identity = transforms.matrix_to_rotation_6d(torch.eye(3)).repeat(30)
    coarse_hands = identity[None].repeat(len(coarse_world), 1)
    with torch.no_grad():
        global_vertices = hand_geometry(
            coarse_world.to(device)[None],
            coarse_hands.to(device)[None],
            betas.to(device)[None],
            [gender],
        )
        global_sites = select_contact_sites(global_vertices)
        global_anchor = persistent_surface_anchors(
            global_sites,
            coarse_world.to(device)[None],
            object_points.to(device)[None],
            coarse_world.to(device)[None, ..., 225:227] > 0,
        )[0].cpu()
    state_delta_sum = torch.zeros_like(coarse_world)
    hand_delta_sum = torch.zeros_like(coarse_hands)
    root_rotation_sum = torch.zeros(len(coarse_world), 3)
    object_rotation_sum = torch.zeros(len(coarse_world), 3)
    body_rotation_sum = torch.zeros(len(coarse_world), 21, 3)
    hand_rotation_sum = torch.zeros(len(coarse_world), 30, 3)
    weight_sum = torch.zeros(len(coarse_world), 1)
    diagnostics = []
    global_noise = _noise(
        sample_id,
        len(coarse_world),
        device,
        coarse_world.dtype,
        object_points.shape[0],
    )
    starts = list(range(0, max(len(coarse_world) - PREFIX, 1), STRIDE))
    for window_index, start in enumerate(starts):
        end = min(start + WINDOW, len(coarse_world))
        if end - start <= PREFIX:
            break
        local, scene_local, origin, heading, object_reference = _canonicalize(
            coarse_world[start:end], scene_world
        )
        valid = torch.arange(WINDOW) < (end - start)
        local_padded = _pad(local).to(device)[None]
        hand_padded = _pad(coarse_hands[start:end]).to(device)[None]
        anchor_padded = _pad(global_anchor[start:end]).to(device)[None]
        valid_device = valid.to(device)[None]
        object_points_device = object_points.to(device)[None]
        object_normals_device = object_normals.to(device)[None]
        canonical_to_world = torch.eye(
            4, device=device, dtype=local_padded.dtype
        ).unsqueeze(0)
        canonical_to_world[0, :3, :3] = heading.to(device)
        canonical_to_world[0, :3, 3] = origin.to(device)
        initial_noise = {
            name: _pad(value[0, start:end]).unsqueeze(0)
            for name, value in global_noise.items()
        }
        dno_active = {name: 1.0 for name in MODALITIES}
        if dno_edit_mask == "upper_hand_object":
            dno_active.update(root=0.0, lower=0.0)
        elif dno_edit_mask == "upper_hand":
            dno_active.update(root=0.0, lower=0.0, object=0.0)
        elif dno_edit_mask == "upper_object":
            dno_active.update(root=0.0, lower=0.0, hand=0.0)
        elif dno_edit_mask != "all":
            raise ValueError(f"Unknown DNO edit mask: {dno_edit_mask}")
        dno_sampling_steps = max(2, min(int(dno_ddim_steps), int(ddim_steps)))
        dno_loss_before = None
        dno_loss_after = None
        dno_grad_norm = 0.0
        dno_noise_delta = 0.0
        contact_mask = valid_device & (torch.arange(WINDOW, device=device)[None] >= PREFIX)
        if dno_steps > 0:
            anchor_noise = {k: v.detach().clone() for k, v in initial_noise.items()}
            noise = {k: v.detach().clone().requires_grad_(True) for k, v in anchor_noise.items()}
            for dno_index in range(int(dno_steps)):
                pred_opt = model.sample_ddim_grad(
                    diffusion, local_padded, sampling_steps=dno_sampling_steps,
                    valid_mask=valid_device, object_points=object_points.to(device)[None],
                    scene_points=scene_local.to(device)[None], betas=betas.to(device)[None],
                    initial_noise=noise,
                )
                metric_opt = normalizer.denormalize_predictions(pred_opt)
                for name in MODALITIES:
                    if dno_active[name] == 0.0:
                        metric_opt[f"pred_{name}_x0"] = torch.zeros_like(metric_opt[f"pred_{name}_x0"])
                assembled_opt = model.assemble_prediction(
                    local_padded, metric_opt, valid_mask=valid_device,
                    base_hand=hand_padded, object_rest_points=object_points.to(device)[None],
                    object_mask=torch.ones(1, device=device, dtype=torch.bool),
                    contact_projection_strength=0.0,
                    contact_goal_delta=metric_opt.get("contact_goal_delta"),
                )
                contact_loss = _contact_distance_loss(
                    assembled_opt["refined_state"], local_padded,
                    object_points.to(device)[None], pred_opt["contact_logits"],
                    contact_mask, hand_surface_offsets,
                )
                anchor_loss = _stage1_anchor_loss(
                    assembled_opt["refined_state"], local_padded, valid_device,
                )
                noise_delta_loss = sum(
                    (noise[name] - anchor_noise[name]).square().mean() for name in MODALITIES
                )
                loss = contact_loss + float(dno_preserve_weight) * anchor_loss + 1e-4 * noise_delta_loss
                if dno_loss_before is None:
                    dno_loss_before = float(loss.detach())
                grads = torch.autograd.grad(loss, tuple(noise.values()), allow_unused=True)
                grad_norm = 0.0
                updated_noise = {}
                for name, value, grad in zip(MODALITIES, noise.values(), grads):
                    if grad is None or dno_active[name] == 0.0:
                        next_value = value.detach()
                    else:
                        grad_rms = grad.square().mean().sqrt().clamp_min(1e-8)
                        grad_norm += float(grad_rms.detach())
                        # Interpret dno_lr as an RMS latent step; raw DDIM
                        # derivatives are otherwise too small to edit motion.
                        next_value = (value - float(dno_lr) * grad / grad_rms).detach()
                    updated_noise[name] = next_value.requires_grad_(True)
                dno_grad_norm += grad_norm ** 0.5
                noise = updated_noise
                dno_loss_after = float(loss.detach())
            with torch.no_grad():
                pred_check = model.sample_ddim(
                    diffusion, local_padded, sampling_steps=dno_sampling_steps,
                    valid_mask=valid_device, object_points=object_points.to(device)[None],
                    scene_points=scene_local.to(device)[None], betas=betas.to(device)[None],
                    initial_noise=noise,
                )
                metric_check = normalizer.denormalize_predictions(pred_check)
                for name in MODALITIES:
                    if dno_active[name] == 0.0:
                        metric_check[f"pred_{name}_x0"] = torch.zeros_like(metric_check[f"pred_{name}_x0"])
                assembled_check = model.assemble_prediction(
                    local_padded, metric_check, valid_mask=valid_device,
                    base_hand=hand_padded, object_rest_points=object_points.to(device)[None],
                    object_mask=torch.ones(1, device=device, dtype=torch.bool),
                    contact_projection_strength=0.0,
                    contact_goal_delta=metric_check.get("contact_goal_delta"),
                )
                dno_loss_after = float((
                    _contact_distance_loss(
                        assembled_check["refined_state"], local_padded,
                        object_points.to(device)[None], pred_check["contact_logits"],
                        contact_mask, hand_surface_offsets,
                    )
                    + float(dno_preserve_weight) * _stage1_anchor_loss(
                        assembled_check["refined_state"], local_padded, valid_device,
                    )
                ).detach())
            dno_noise_delta = float(sum(
                (noise[name] - anchor_noise[name]).square().mean().sqrt().detach()
                for name in MODALITIES
            ) / len(MODALITIES))
            initial_noise = {k: v.detach() for k, v in noise.items()}
        repair_state = local_padded
        repair_hand = hand_padded
        pass_diagnostics = []
        for repair_index in range(int(repair_passes)):
            with torch.no_grad():
                repair_vertices = hand_geometry(
                    repair_state,
                    repair_hand,
                    betas.to(device)[None],
                    [gender],
                )
                repair_sites = select_contact_sites(repair_vertices)
                repair_relation = dense_relation_field(
                    repair_sites,
                    repair_state,
                    object_points_device,
                    object_normals_device,
                    object_rotation_reference=object_reference.to(device)[None],
                    canonical_to_world=canonical_to_world,
                )
            prediction = model.sample_ddim(
                diffusion, repair_state, sampling_steps=ddim_steps,
                valid_mask=valid_device, object_points=object_points_device,
                object_normals=object_normals_device,
                object_mask=torch.ones(1, device=device, dtype=torch.bool),
                scene_points=scene_local.to(device)[None], betas=betas.to(device)[None],
                coarse_hand_rot6d=repair_hand,
                coarse_relation=repair_relation,
                persistent_anchor=anchor_padded,
                initial_noise=initial_noise,
            )
            metric = normalizer.denormalize_predictions(prediction)
            for name in GATED_MODALITIES[:-1]:
                metric[f"pred_{name}_x0"] *= modality_scales[name]
            assembled = model.assemble_prediction(
                repair_state, metric, valid_mask=valid_device, base_hand=repair_hand,
                object_rest_points=object_points_device,
                object_mask=torch.ones(1, device=device, dtype=torch.bool),
                contact_projection_strength=contact_projection_strength,
                contact_projection_max_distance=contact_projection_max_distance,
                contact_projection_offset=contact_projection_offset,
                contact_projection_threshold=contact_projection_threshold,
                contact_goal_delta=metric.get("contact_goal_delta"),
            )
            object_step = torch.linalg.vector_norm(
                assembled["refined_state"][..., 9:12] - repair_state[..., 9:12],
                dim=-1,
            )
            pass_diagnostics.append({
                "pass": repair_index,
                "mean_object_step_m": float(object_step.mean().cpu()),
                "saturated_object_step_fraction": float(
                    (object_step >= model.max_object_translation * 0.98).float().mean().cpu()
                ),
            })
            repair_state = _trust_region_state_update(
                repair_state, assembled["refined_state"], trust_region_step
            )
            repair_hand = _trust_region_hand_update(
                repair_hand,
                assembled["hand_rot6d"],
                trust_region_step * modality_scales["hand"],
            )
            repair_state[..., 18:99] = InterWeaveStage2Fullbody._rebuild_body_positions(
                local_padded, repair_state
            )
        assembled["refined_state"] = repair_state
        assembled["hand_rot6d"] = repair_hand
        refined_world = _decanonicalize(
            repair_state[0, :end-start].cpu(), origin, heading,
            object_reference,
        )
        refined_hands = repair_hand[0, :end-start].cpu()
        count = end - start
        usable = count - 1
        local_index = torch.arange(count, dtype=torch.float32)
        weight = torch.sin(
            torch.pi * (local_index - PREFIX + 1) / max(usable - PREFIX + 1, 1)
        )
        weight[:PREFIX] = 0.0
        weight[usable:] = 0.0
        weight = weight.clamp_min(0.0)
        if blend_mode == "legacy_6d":
            state_delta_sum[start:end] += (
                refined_world - coarse_world[start:end]
            ) * weight[:, None]
            hand_delta_sum[start:end] += (
                refined_hands - coarse_hands[start:end]
            ) * weight[:, None]
        else:
            coarse_window = coarse_world[start:end]
            for channels in (
                slice(0, 3), slice(9, 12), slice(18, 99), slice(225, 229),
            ):
                state_delta_sum[start:end, channels] += (
                    refined_world[:, channels] - coarse_window[:, channels]
                ) * weight[:, None]
            root_rotation_sum[start:end] += _relative_axis_angle(
                coarse_window[:, 3:9], refined_world[:, 3:9]
            ) * weight[:, None]
            object_rotation_sum[start:end] += _relative_axis_angle(
                coarse_window[:, 12:18], refined_world[:, 12:18]
            ) * weight[:, None]
            body_rotation_sum[start:end] += _relative_axis_angle(
                coarse_window[:, 99:225].reshape(count, 21, 6),
                refined_world[:, 99:225].reshape(count, 21, 6),
            ) * weight[:, None, None]
            hand_rotation_sum[start:end] += _relative_axis_angle(
                coarse_hands[start:end].reshape(count, 30, 6),
                refined_hands.reshape(count, 30, 6),
            ) * weight[:, None, None]
        weight_sum[start:end] += weight[:, None]
        correction = (
            refined_world[PREFIX:usable, :18]
            - coarse_world[start + PREFIX:start + usable, :18]
        ).abs()
        learned_gates = assembled["effective_corrections"]["gates"][0, :end-start]
        window_diagnostic = {
            "window": window_index, "start": start, "end": end,
            "repair_passes": pass_diagnostics,
            "global_mean_abs_correction": float(correction.mean()) if correction.numel() else 0.0,
            "learned_gate_mean": {
                name: float(learned_gates[..., index].mean().cpu())
                for index, name in enumerate(GATED_MODALITIES)
            },
        }
        if dno_steps > 0:
            window_diagnostic.update({
                "dno_steps": int(dno_steps),
                "dno_ddim_steps": int(dno_sampling_steps),
                "dno_edit_mask": dno_edit_mask,
                "dno_loss_before": dno_loss_before,
                "dno_loss_after": dno_loss_after,
                "dno_grad_norm": dno_grad_norm,
                "dno_noise_delta": dno_noise_delta,
            })
        diagnostics.append(window_diagnostic)
        print(f"  window {window_index + 1}/{len(starts)} frames {start}:{end}", flush=True)

    denominator = weight_sum.clamp_min(1e-8)
    untouched = weight_sum.squeeze(-1) == 0
    correction_scale = torch.ones_like(weight_sum)
    correction_scale[untouched] = 0.0
    taper_frames = min(5, len(coarse_world) - PREFIX)
    if taper_frames > 0:
        taper = torch.linspace(1.0, 0.0, taper_frames + 1)[1:, None]
        correction_scale[-taper_frames:] *= taper

    if blend_mode == "legacy_6d":
        state = coarse_world + state_delta_sum / denominator * correction_scale
        hands = coarse_hands + hand_delta_sum / denominator * correction_scale
        state = _project_state_rotations(state)
        hands = _project_rotations(hands.reshape(-1, 30, 6)).reshape_as(hands)
    else:
        state = coarse_world.clone()
        linear_delta = state_delta_sum / denominator * correction_scale
        for channels in (
            slice(0, 3), slice(9, 12), slice(18, 99), slice(225, 229),
        ):
            state[:, channels] += linear_delta[:, channels]
        state[:, 3:9] = _compose_axis_angle(
            coarse_world[:, 3:9],
            root_rotation_sum / denominator * correction_scale,
        )
        state[:, 12:18] = _compose_axis_angle(
            coarse_world[:, 12:18],
            object_rotation_sum / denominator * correction_scale,
        )
        rotation_scale = correction_scale[:, None]
        state[:, 99:225] = _compose_axis_angle(
            coarse_world[:, 99:225].reshape(-1, 21, 6),
            body_rotation_sum / denominator[:, None] * rotation_scale,
        ).flatten(-2)
        hands = _compose_axis_angle(
            coarse_hands.reshape(-1, 30, 6),
            hand_rotation_sum / denominator[:, None] * rotation_scale,
        ).flatten(-2)

    if position_mode == "kinematic" and contact_projection_strength <= 0.0:
        rebuilt = InterWeaveStage2Fullbody._rebuild_body_positions(
            coarse_world[None], state[None]
        )[0]
        state[:, 18:99] = torch.where(
            untouched[:, None], coarse_world[:, 18:99], rebuilt
        )
    return state, hands, diagnostics


def _interp_linear(value: torch.Tensor, scale: int) -> torch.Tensor:
    output = torch.empty(len(value) * scale, *value.shape[1:], dtype=value.dtype)
    for index in range(len(value) - 1):
        for offset in range(scale):
            alpha = offset / scale
            output[index * scale + offset] = (1.0 - alpha) * value[index] + alpha * value[index + 1]
    output[-scale:] = value[-1]
    return output


def _interp_rotations(matrix: torch.Tensor, scale: int) -> torch.Tensor:
    quaternion = transforms.matrix_to_quaternion(matrix)
    output = torch.empty(len(matrix) * scale, *matrix.shape[1:], dtype=matrix.dtype)
    for index in range(len(matrix) - 1):
        first = quaternion[index]
        second = quaternion[index + 1]
        sign = torch.where((first * second).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        second = second * sign
        for offset in range(scale):
            alpha = offset / scale
            mixed = (1.0 - alpha) * first + alpha * second
            mixed = mixed / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            output[index * scale + offset] = transforms.quaternion_to_matrix(mixed)
    output[-scale:] = matrix[-1]
    return output


def _interpolate_state(state: torch.Tensor, hands: torch.Tensor, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
    legacy = HOSIStateAdapter().internal_to_legacy(state)
    joints = _interp_linear(legacy[:, :84].reshape(-1, 28, 3), scale)
    body = _interp_rotations(
        transforms.rotation_6d_to_matrix(legacy[:, 84:216].reshape(-1, 22, 6)), scale,
    )
    obj_t = _interp_linear(legacy[:, 216:219], scale)
    obj_r = _interp_rotations(legacy[:, 219:228].reshape(-1, 3, 3), scale)
    contacts = _interp_linear(legacy[:, 228:232], scale)
    state_full = _pack_world(joints, body, obj_t, obj_r, contacts)
    hand_matrix = transforms.rotation_6d_to_matrix(hands.reshape(-1, 30, 6))
    hand_full = transforms.matrix_to_rotation_6d(_interp_rotations(hand_matrix, scale)).flatten(-2)
    return state_full, hand_full


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--object-root", default="/path/to/dataset/coarse_stage/object/rest_object_geo")
    parser.add_argument("--scene-root", default="/path/to/dataset/coarse_stage/test/Scene_vis")
    parser.add_argument(
        "--smplx-root", required=True,
        help="Directory containing the smplx/ model folder and MANO vertex mapping.",
    )
    parser.add_argument(
        "--hand-vertex-map", default="",
        help="Optional MANO_SMPLX_vertex_ids.pkl path; defaults to SMPL-X root.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--repair-passes", type=int, default=2)
    parser.add_argument("--trust-region-step", type=float, default=0.75)
    parser.add_argument("--temporal-scale", type=int, default=3)
    parser.add_argument("--max-sampled-frames", type=int, default=0,
                        help="Limit the model-rate sequence length for controlled window ablations.")
    parser.add_argument("--root-scale", type=float, default=1.0)
    parser.add_argument("--object-scale", type=float, default=1.0)
    parser.add_argument("--lower-scale", type=float, default=1.0)
    parser.add_argument("--upper-scale", type=float, default=1.0)
    parser.add_argument("--hand-scale", type=float, default=1.0)
    parser.add_argument("--contact-projection-strength", type=float, default=0.35)
    parser.add_argument("--contact-lock", action="store_true", help="Enable contact projection; default is raw Stage2 output.")
    parser.add_argument("--dno-steps", type=int, default=0)
    parser.add_argument("--dno-lr", type=float, default=0.05)
    parser.add_argument("--dno-preserve-weight", type=float, default=0.1)
    parser.add_argument("--dno-ddim-steps", type=int, default=8,
                        help="Short DDIM schedule used inside differentiable noise optimization.")
    parser.add_argument("--dno-edit-mask", choices=("upper_hand_object", "upper_hand", "upper_object", "all"),
                        default="upper_hand_object",
                        help="Modalities editable by DNO; root/lower remain Stage1 anchors by default.")
    parser.add_argument("--contact-projection-max-distance", type=float, default=0.08)
    parser.add_argument("--contact-projection-offset", type=float, default=0.012)
    parser.add_argument("--contact-projection-threshold", type=float, default=0.30)
    parser.add_argument(
        "--blend-mode", choices=("so3", "legacy_6d"), default="so3",
        help="Blend overlapping rotation corrections on SO(3) or reproduce legacy 6D averaging.",
    )
    parser.add_argument(
        "--position-mode", choices=("kinematic", "predicted"), default="kinematic",
        help="Rebuild body positions from refined rotations or retain predicted position residuals.",
    )
    parser.add_argument(
        "--task-filter", action="append", default=[],
        help="Only run paths containing this substring; may be specified multiple times.",
    )
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    if args.contact_lock:
        raise ValueError(
            "v5 does not use the legacy wrist nearest-point projector"
        )
    if args.dno_steps > 0:
        raise ValueError(
            "v4 DNO is disabled until it optimizes generated fingertip geometry"
        )
    args.contact_projection_strength = 0.0
    modality_scales = {
        "root": args.root_scale,
        "object": args.object_scale,
        "lower": args.lower_scale,
        "upper": args.upper_scale,
        "hand": args.hand_scale,
    }
    invalid = {
        name: value for name, value in modality_scales.items()
        if not 0.0 <= value <= 1.0
    }
    if invalid:
        raise ValueError(f"Modality scales must be in [0, 1], got {invalid}")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    checkpoint = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, contract, checkpoint_epoch, checkpoint_global_step = _load_model(
        checkpoint, device
    )
    hand_vertex_map = args.hand_vertex_map or str(
        Path(args.smplx_root) / "MANO_SMPLX_vertex_ids.pkl"
    )
    hand_geometry = SMPLXGeneratedHandGeometry(
        model_root=args.smplx_root,
        hand_vertex_map=hand_vertex_map,
        vertex_stride=1,
        forward_chunk=128,
    ).to(device)
    stats_path = Path(contract["stats"]).expanduser()
    if not stats_path.is_absolute():
        stats_path = Path(__file__).resolve().parent / stats_path
    normalizer = Stage2FullbodyNormalizer(str(stats_path.resolve())).to(device)
    hand_surface_offsets = load_hand_surface_offsets(
        str(Path(__file__).resolve().parent / "assets/stage2_hand_surface_offsets.json")
    )
    diffusion = FullbodyGaussianDiffusion().to(device)
    files = sorted(glob.glob(str(Path(args.input_dir).resolve() / "**" / "*_motion_params.pkl"), recursive=True))
    if not files:
        raise ValueError("No *_motion_params.pkl files found under input-dir")
    if args.task_filter:
        files = [
            value for value in files
            if any(pattern in value for pattern in args.task_filter)
        ]
    if args.max_tasks > 0:
        files = files[:args.max_tasks]
    if not files:
        raise ValueError("No long-task motion files matched the requested filters")

    task_count = len(files)
    for task_index, path_string in enumerate(files):
        path = Path(path_string)
        with path.open("rb") as handle:
            source = pickle.load(handle)
        condition = source["condition"]
        human = source["human_motion"]
        obj = source["object_motion"]
        name = str(obj["obj_name"])
        scene = str(condition["scene_name"])
        print(f"[{task_index + 1}/{task_count}] {name} | {scene}", flush=True)
        joints_full = _world_joints(human, device, args.smplx_root)
        rotations_full = _legacy_global_rotations(human)
        object_t_full = torch.as_tensor(obj["obj_trans"], dtype=torch.float32)
        object_r_full = torch.as_tensor(obj["obj_rot_mat"], dtype=torch.float32)
        frame_count = min(len(joints_full), len(rotations_full), len(object_t_full))
        sample_index = torch.arange(0, frame_count, args.temporal_scale)
        if args.max_sampled_frames > 0:
            sample_index = sample_index[:args.max_sampled_frames]
        coarse = _pack_world(
            joints_full[sample_index], rotations_full[sample_index],
            object_t_full[sample_index], object_r_full[sample_index],
        )
        object_points, object_normals = _load_object_surface(
            Path(args.object_root), name, int(contract["object_points"])
        )
        estimated_contact, contact_distance = _estimate_stage1_contacts(
            coarse, object_points
        )
        coarse[:, 225:227] = estimated_contact
        scene_points = _load_scene_points(Path(args.scene_root), scene, int(contract["scene_points"]))
        betas = torch.as_tensor(human["betas"], dtype=torch.float32)
        refined, hands, diagnostics = _refine(
            coarse, object_points, object_normals, scene_points, betas,
            str(human["gender"]), hand_geometry, model, normalizer, diffusion,
            device, str(source["seq_name"]), args.ddim_steps, modality_scales,
            args.blend_mode, args.position_mode,
            args.contact_projection_strength,
            args.contact_projection_max_distance,
            args.contact_projection_offset,
            args.contact_projection_threshold,
            args.repair_passes, args.trust_region_step,
            args.dno_steps, args.dno_lr, args.dno_preserve_weight,
            args.dno_ddim_steps, args.dno_edit_mask, hand_surface_offsets,
        )
        coarse_hand = transforms.matrix_to_rotation_6d(torch.eye(3)).repeat(30)[None].repeat(len(coarse), 1)
        coarse_full, coarse_hand_full = _interpolate_state(coarse, coarse_hand, args.temporal_scale)
        refined_full, refined_hand_full = _interpolate_state(refined, hands, args.temporal_scale)
        if args.position_mode == "kinematic" and args.contact_projection_strength <= 0.0:
            refined_full[:, 18:99] = InterWeaveStage2Fullbody._rebuild_body_positions(
                coarse_full[None], refined_full[None]
            )[0]
        output = {
            "schema": SCHEMA,
            "seq_name": source["seq_name"],
            "condition": condition,
            "object_name": name,
            "scene_name": scene,
            "gender": human["gender"],
            "betas": np.asarray(human["betas"], dtype=np.float32),
            "coarse_source": str(path.resolve()),
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_global_step": checkpoint_global_step,
            "modality_scales": modality_scales,
            "blend_mode": args.blend_mode,
            "position_mode": args.position_mode,
            "repair_passes": args.repair_passes,
            "trust_region_step": args.trust_region_step,
            "persistent_anchor": "global_stage1_contact_episode_surface_latch",
            "contact_contract": "preserved_through_canonicalization_v1",
            "contact_source": "stage1_wrist_surface_hysteresis_v2_calibrated",
            "contact_enter_distance": CONTACT_ENTER_DISTANCE,
            "contact_exit_distance": CONTACT_EXIT_DISTANCE,
            "stage1_wrist_surface_distance": contact_distance.numpy(),
            "temporal_scale": args.temporal_scale,
            "fps": 30,
            "coarse_state": coarse_full.numpy(),
            "coarse_hand_rot6d": coarse_hand_full.numpy(),
            "refined_state": refined_full.numpy(),
            "refined_hand_rot6d": refined_hand_full.numpy(),
            "scene_points": scene_points.numpy(),
            "diagnostics": diagnostics,
        }
        destination = output_dir / f"{scene}_{name}_stage2_long.pkl"
        with destination.open("wb") as handle:
            pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  saved {destination} ({len(refined_full)} frames)", flush=True)


if __name__ == "__main__":
    main()
