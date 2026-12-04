"""Differentiable Stage-1 geometry losses for InterWeave.

All positions are metric world-space values.  Local hand-object losses use
clean contact labels and a detached predicted object pose: they train the
local body branch without pulling the global object trajectory away from its
goal.  Object velocity remains attached to the global object branch.
"""

from typing import Dict

import torch
import torch.nn.functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid entries, returning a differentiable zero if empty."""
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _gather_object_points(points: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather one object point per hand from ``[B,T,K,3]`` tensors."""
    return torch.gather(points, 2, indices[..., None].expand(-1, -1, -1, 3))


def _object_points_in_wrist(
    object_points: torch.Tensor,
    wrist_position: torch.Tensor,
    wrist_rotation: torch.Tensor,
) -> torch.Tensor:
    """Express every object point in left/right wrist coordinates."""
    relative = object_points[:, :, None] - wrist_position[:, :, :, None]
    return torch.einsum(
        "bthij,bthkj->bthki", wrist_rotation.transpose(-1, -2), relative
    )


def compute_stage1_geometry_losses(
    pred_palm_jpos: torch.Tensor,
    gt_palm_jpos: torch.Tensor,
    pred_wrist_jpos: torch.Tensor,
    gt_wrist_jpos: torch.Tensor,
    pred_wrist_rot: torch.Tensor,
    gt_wrist_rot: torch.Tensor,
    pred_obj_keypoints: torch.Tensor,
    gt_obj_keypoints: torch.Tensor,
    pred_obj_normals: torch.Tensor,
    gt_obj_normals: torch.Tensor,
    pred_foot_jpos: torch.Tensor,
    gt_foot_jpos: torch.Tensor,
    contact_labels: torch.Tensor,
    seq_lengths: torch.Tensor = None,
    contact_valid_mask: torch.Tensor = None,
    scene_loss_mask: torch.Tensor = None,
    object_loss_mask: torch.Tensor = None,
    hoi_loss_mask: torch.Tensor = None,
    penetration_tolerance: float = 0.005,
    foot_contact_velocity_threshold: float = 0.02,
    ignore_prefix_frames: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute wrist relation, surface, penetration, velocity and foot losses.

    Shapes:
        palms/wrists: ``[B,T,2,3]``
        wrist rotations: ``[B,T,2,3,3]``
        object points/normals: ``[B,T,K,3]``
        feet: ``[B,T,4,3]``
        contact labels: ``[B,T,>=2]`` (left/right hand first)
    """
    num_frames = pred_palm_jpos.shape[1]
    if seq_lengths is None:
        valid_frames = torch.ones(
            pred_palm_jpos.shape[:2], dtype=torch.bool, device=pred_palm_jpos.device
        )
    else:
        valid_frames = (
            torch.arange(num_frames, device=pred_palm_jpos.device)[None]
            < seq_lengths.reshape(-1, 1)
        )
    if contact_valid_mask is None:
        valid_contact = torch.ones_like(contact_labels[..., :2], dtype=torch.bool)
    else:
        valid_contact = contact_valid_mask[..., :2].bool()
    if hoi_loss_mask is None:
        hoi_sample_valid = torch.ones(
            pred_palm_jpos.shape[0], dtype=torch.bool, device=pred_palm_jpos.device
        )
    else:
        hoi_sample_valid = hoi_loss_mask.reshape(-1).bool()
    contact_mask = (
        (contact_labels[..., :2] > 0.5)
        & valid_contact
        & valid_frames[:, :, None]
        & hoi_sample_valid[:, None, None]
    )
    if ignore_prefix_frames > 0:
        contact_mask = contact_mask.clone()
        contact_mask[:, :ignore_prefix_frames] = False

    # Local HOI supervision must not update the predicted global object path.
    local_obj_points = pred_obj_keypoints.detach()
    local_obj_normals = pred_obj_normals.detach()

    pred_in_wrist = _object_points_in_wrist(
        local_obj_points, pred_wrist_jpos, pred_wrist_rot
    )
    gt_in_wrist = _object_points_in_wrist(
        gt_obj_keypoints, gt_wrist_jpos, gt_wrist_rot
    )
    wrist_per_hand = F.smooth_l1_loss(
        pred_in_wrist, gt_in_wrist, reduction="none"
    ).mean(dim=(-1, -2))
    wrist = _masked_mean(wrist_per_hand, contact_mask)

    # LIGHT-style GT correspondence: use the same surface point for predicted
    # and GT signed point-to-plane distances.  The discrete ID is stop-gradient.
    gt_nearest_idx = torch.cdist(gt_palm_jpos, gt_obj_keypoints).argmin(dim=-1)
    pred_contact_points = _gather_object_points(local_obj_points, gt_nearest_idx)
    pred_contact_normals = F.normalize(
        _gather_object_points(local_obj_normals, gt_nearest_idx), dim=-1, eps=1e-8
    )
    gt_contact_points = _gather_object_points(gt_obj_keypoints, gt_nearest_idx)
    gt_contact_normals = F.normalize(
        _gather_object_points(gt_obj_normals, gt_nearest_idx), dim=-1, eps=1e-8
    )
    pred_signed = (
        (pred_palm_jpos - pred_contact_points) * pred_contact_normals
    ).sum(dim=-1)
    gt_signed = ((gt_palm_jpos - gt_contact_points) * gt_contact_normals).sum(dim=-1)
    surface_per_hand = F.smooth_l1_loss(
        pred_signed, gt_signed.detach(), reduction="none"
    )
    surface = _masked_mean(surface_per_hand, contact_mask)

    # For repulsion, use the predicted nearest surface point.  The nearest ID
    # is discrete/detached, while gradients still flow to the palm positions.
    pred_nearest_idx = torch.cdist(
        pred_palm_jpos.detach(), local_obj_points
    ).argmin(dim=-1)
    nearest_points = _gather_object_points(local_obj_points, pred_nearest_idx)
    nearest_normals = F.normalize(
        _gather_object_points(local_obj_normals, pred_nearest_idx), dim=-1, eps=1e-8
    )
    signed_distance = ((pred_palm_jpos - nearest_points) * nearest_normals).sum(dim=-1)
    if object_loss_mask is None:
        object_sample_valid = torch.ones(
            pred_palm_jpos.shape[0], dtype=torch.bool, device=pred_palm_jpos.device
        )
    else:
        object_sample_valid = object_loss_mask.reshape(-1).bool()
    object_valid = (
        local_obj_normals.norm(dim=-1).amax(dim=-1) > 0.5
    ) & valid_frames & object_sample_valid[:, None]
    penetration_per_hand = F.relu(
        -signed_distance - float(penetration_tolerance)
    ).square()
    penetration = _masked_mean(
        penetration_per_hand, object_valid[:, :, None].expand_as(penetration_per_hand)
    )

    if pred_obj_keypoints.shape[1] > 1:
        pred_obj_velocity = pred_obj_keypoints[:, 1:] - pred_obj_keypoints[:, :-1]
        gt_obj_velocity = gt_obj_keypoints[:, 1:] - gt_obj_keypoints[:, :-1]
        object_velocity_per_frame = F.smooth_l1_loss(
            pred_obj_velocity, gt_obj_velocity, reduction="none"
        ).mean(dim=(-1, -2))
        object_pair_valid = object_valid[:, 1:] & object_valid[:, :-1]
        if ignore_prefix_frames > 0:
            object_pair_valid = object_pair_valid.clone()
            object_pair_valid[:, : max(ignore_prefix_frames - 1, 0)] = False
        object_velocity = _masked_mean(
            object_velocity_per_frame, object_pair_valid
        )

        pred_foot_velocity = pred_foot_jpos[:, 1:] - pred_foot_jpos[:, :-1]
        gt_foot_velocity = gt_foot_jpos[:, 1:] - gt_foot_jpos[:, :-1]
        # This dataset's four semantic labels are not documented as four foot
        # contacts, so infer static support feet directly from clean GT motion.
        if scene_loss_mask is None:
            scene_sample_valid = torch.ones(
                pred_palm_jpos.shape[0], dtype=torch.bool, device=pred_palm_jpos.device
            )
        else:
            scene_sample_valid = scene_loss_mask.reshape(-1).bool()
        foot_static = (
            gt_foot_velocity.norm(dim=-1)
            < float(foot_contact_velocity_threshold)
        ) & (valid_frames[:, 1:] & valid_frames[:, :-1])[:, :, None] \
            & scene_sample_valid[:, None, None]
        if ignore_prefix_frames > 0:
            foot_static = foot_static.clone()
            foot_static[:, : max(ignore_prefix_frames - 1, 0)] = False
        foot_skating_per_joint = F.smooth_l1_loss(
            pred_foot_velocity,
            torch.zeros_like(pred_foot_velocity),
            reduction="none",
        ).mean(dim=-1)
        foot_skating = _masked_mean(foot_skating_per_joint, foot_static)
    else:
        zero = pred_palm_jpos.sum() * 0.0
        object_velocity = zero
        foot_skating = zero

    return {
        "loss_hoi_wrist": wrist,
        "loss_hoi_surface": surface,
        "loss_hoi_penetration": penetration,
        "loss_obj_velocity": object_velocity,
        "loss_foot_skating": foot_skating,
    }
