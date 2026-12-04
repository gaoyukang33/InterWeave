"""Losses for learning residual Stage-2 human/object contact refinement."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms

from models.stage2_core import (
    GeometrySensorBuilder,
    HAND_CONTACT_CHANNELS,
    UPPER_POSITION_CHANNELS,
    UPPER_POSITION_JOINTS,
    UPPER_ROTATION_CHANNELS,
    UPPER_ROTATION_JOINTS,
    _yaw_matrix,
    load_hand_surface_offsets,
)


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(value.dtype).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def _smooth_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _masked_mean(F.smooth_l1_loss(prediction, target, reduction="none"), mask)


def _rotation_geodesic(prediction_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
    prediction = transforms.rotation_6d_to_matrix(prediction_6d)
    target = transforms.rotation_6d_to_matrix(target_6d)
    relative = prediction.transpose(-1, -2) @ target
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(
        -1.0 + 1e-6, 1.0 - 1e-6
    )
    return torch.acos(cosine)


def _yaw_difference(
    prediction_6d: torch.Tensor, target_6d: torch.Tensor
) -> torch.Tensor:
    prediction = transforms.rotation_6d_to_matrix(prediction_6d)
    target = transforms.rotation_6d_to_matrix(target_6d)
    prediction_yaw = torch.atan2(prediction[..., 0, 2], prediction[..., 2, 2])
    target_yaw = torch.atan2(target[..., 0, 2], target[..., 2, 2])
    difference = prediction_yaw - target_yaw
    return torch.atan2(torch.sin(difference), torch.cos(difference))


def query_scene_sdf(
    points: torch.Tensor,
    sdf: torch.Tensor,
    centroid: torch.Tensor,
    extents: torch.Tensor,
    sdf_index: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query a Y-up SDF whose stored values are signed distances in metres."""
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points must be [B,T,N,3]")
    if sdf.ndim != 4:
        raise ValueError("scene_sdf must be [V,D,H,W]")
    batch_size = points.shape[0]
    if sdf_index is None:
        if sdf.shape[0] != batch_size:
            raise ValueError("scene_sdf must have B volumes when sdf_index is omitted")
        sdf_index = torch.arange(batch_size, device=points.device)
    if sdf_index.shape != (batch_size,):
        raise ValueError("sdf_index must be [B]")
    sdf_index = sdf_index.to(device=points.device, dtype=torch.long)
    if torch.any(sdf_index < 0) or torch.any(sdf_index >= sdf.shape[0]):
        raise ValueError("sdf_index contains an out-of-range volume index")
    if centroid.shape != (sdf.shape[0], 3) or extents.shape != centroid.shape:
        raise ValueError("SDF centroid/extents must be [V,3]")
    if not torch.all(extents > 0):
        raise ValueError("SDF extents must be positive")
    sample_centroid = centroid.index_select(0, sdf_index)
    sample_extents = extents.index_select(0, sdf_index)
    normalized = (points - sample_centroid[:, None, None]) * (
        2.0 / sample_extents[:, None, None]
    )
    inside = normalized.abs().amax(dim=-1) <= 1.0
    # grid_sample indexes W,H,D while the geometry code stores world x,y,z.
    grid = normalized[..., [2, 1, 0]].unsqueeze(-2)
    # grid_sample follows the SDF volume dtype under CUDA autocast.  Model
    # points may be fp16, so allocating from points would make the indexed
    # write fail (or silently lower precision if cast).  Preserve the original
    # full-batch query semantics by keeping SDF samples in the volume dtype.
    values = sdf.new_empty(points.shape[:-1])
    for volume_index in torch.unique(sdf_index, sorted=True).tolist():
        sample_mask = sdf_index == volume_index
        selected_grid = grid[sample_mask]
        selected_sdf = sdf[volume_index : volume_index + 1, None].expand(
            selected_grid.shape[0], -1, -1, -1, -1
        )
        sampled = F.grid_sample(
            selected_sdf,
            selected_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        values[sample_mask] = sampled[:, 0, :, :, 0]
    return values, inside


def canonical_points_to_world(
    points: torch.Tensor, canonical_to_world: Optional[torch.Tensor]
) -> torch.Tensor:
    """Apply a batched rigid [4,4] canonical-to-world transform."""
    if canonical_to_world is None:
        return points
    if canonical_to_world.shape != (points.shape[0], 4, 4):
        raise ValueError("canonical_to_world must be [B,4,4]")
    rotation = canonical_to_world[:, :3, :3]
    translation = canonical_to_world[:, :3, 3]
    return (
        torch.einsum("bij,btnj->btni", rotation, points)
        + translation[:, None, None]
    )


class Stage2RefinementLoss(nn.Module):
    """Supervised trajectory loss plus differentiable contact/scene constraints."""

    def __init__(
        self,
        preserve_prefix_frames: int = 2,
        upper_position_weight: float = 1.0,
        upper_rotation_weight: float = 0.35,
        object_translation_weight: float = 1.0,
        object_rotation_weight: float = 0.35,
        object_surface_weight: float = 0.5,
        contact_state_weight: float = 0.4,
        velocity_weight: float = 0.25,
        acceleration_weight: float = 0.1,
        hand_surface_contact_weight: float = 5.0,
        noncontact_separation_weight: float = 0.05,
        scene_penetration_weight: float = 2.0,
        human_object_penetration_weight: float = 2.0,
        residual_regularization_weight: float = 0.05,
        root_translation_weight: float = 0.0,
        root_rotation_weight: float = 0.0,
        root_velocity_weight: float = 0.0,
        root_acceleration_weight: float = 0.0,
        foot_sliding_weight: float = 0.0,
        lower_scene_penetration_weight: float = 0.0,
        root_residual_regularization_weight: float = 0.0,
        foot_stationary_threshold: float = 0.02,
        coarse_supervision_weight: float = 0.15,
        noncontact_margin: float = 0.03,
        contact_target_distance: float = 0.005,
        hand_surface_anchor_path: Optional[str] = None,
        require_hand_surface_anchors: bool = False,
        contact_distance_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.weights = {
            "upper_position": float(upper_position_weight),
            "upper_rotation": float(upper_rotation_weight),
            "object_translation": float(object_translation_weight),
            "object_rotation": float(object_rotation_weight),
            "object_surface": float(object_surface_weight),
            "contact_state": float(contact_state_weight),
            "velocity": float(velocity_weight),
            "acceleration": float(acceleration_weight),
            "hand_surface_contact": float(
                hand_surface_contact_weight
                if contact_distance_weight is None
                else contact_distance_weight
            ),
            "noncontact_separation": float(noncontact_separation_weight),
            "scene_penetration": float(scene_penetration_weight),
            "human_object_penetration": float(human_object_penetration_weight),
            "residual_regularization": float(residual_regularization_weight),
            "root_translation": float(root_translation_weight),
            "root_rotation": float(root_rotation_weight),
            "root_velocity": float(root_velocity_weight),
            "root_acceleration": float(root_acceleration_weight),
            "foot_sliding": float(foot_sliding_weight),
            "lower_scene_penetration": float(lower_scene_penetration_weight),
            "root_residual_regularization": float(root_residual_regularization_weight),
        }
        self.foot_stationary_threshold = float(foot_stationary_threshold)
        if self.foot_stationary_threshold < 0:
            raise ValueError("foot_stationary_threshold must be non-negative")
        self.coarse_supervision_weight = float(coarse_supervision_weight)
        self.noncontact_margin = float(noncontact_margin)
        self.contact_target_distance = float(contact_target_distance)
        if self.contact_target_distance < 0:
            raise ValueError("contact_target_distance must be non-negative")
        hand_surface_offsets = load_hand_surface_offsets(hand_surface_anchor_path)
        if require_hand_surface_anchors and hand_surface_offsets is None:
            raise ValueError("This Stage-2 loss requires hand surface anchors")
        self.geometry = GeometrySensorBuilder(
            num_points=1, radius=1.0, hand_surface_offsets=hand_surface_offsets
        )
        self.register_buffer(
            "upper_position_channels",
            torch.tensor(UPPER_POSITION_CHANNELS, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "upper_rotation_channels",
            torch.tensor(UPPER_ROTATION_CHANNELS, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "upper_joint_ids", torch.tensor(UPPER_POSITION_JOINTS, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "lower_joint_ids",
            torch.tensor((1, 2, 4, 5, 7, 8, 10, 11), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "foot_joint_ids", torch.tensor((10, 11), dtype=torch.long), persistent=False
        )

    def _masks(
        self, state: torch.Tensor, seq_lengths: torch.Tensor, object_mask: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frame = torch.arange(state.shape[1], device=state.device)[None]
        valid = frame < seq_lengths[:, None]
        human = valid & (frame >= self.preserve_prefix_frames)
        obj = human & (frame < seq_lengths[:, None] - 1)
        if object_mask is not None:
            present = object_mask.to(torch.bool).reshape(-1, 1)
            obj = obj & present
        return human, obj

    def _hand_object_distance(
        self,
        joints: torch.Tensor,
        rotations: torch.Tensor,
        object_points: torch.Tensor,
    ) -> torch.Tensor:
        """Minimum distance from each wrist-attached hand surface to the object."""
        hand_points = self.geometry.hand_surface_points(joints, rotations)
        batch, frames, hands, proxies = hand_points.shape[:4]
        distance = torch.cdist(
            hand_points.reshape(-1, hands * proxies, 3),
            object_points.reshape(-1, object_points.shape[-2], 3),
        )
        return distance.reshape(
            batch, frames, hands, proxies, object_points.shape[-2]
        ).amin(dim=-1).amin(dim=-1)

    @staticmethod
    def _temporal_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        pred_delta, target_delta, temporal_mask = prediction, target, mask
        for _ in range(order):
            pred_delta = pred_delta[:, 1:] - pred_delta[:, :-1]
            target_delta = target_delta[:, 1:] - target_delta[:, :-1]
            temporal_mask = temporal_mask[:, 1:] & temporal_mask[:, :-1]
        return _smooth_l1(pred_delta, target_delta, temporal_mask)

    def _state_terms(
        self,
        prediction: torch.Tensor,
        stage1_state: torch.Tensor,
        target: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        seq_lengths = batch["seq_length"]
        object_mask = batch.get("object_mask")
        human_mask, object_frame_mask = self._masks(prediction, seq_lengths, object_mask)

        root_translation = _smooth_l1(
            prediction[..., (0, 2)], target[..., (0, 2)], human_mask
        )
        root_yaw_error = _yaw_difference(
            prediction[..., 3:9], target[..., 3:9]
        )
        root_rotation = _smooth_l1(
            root_yaw_error, torch.zeros_like(root_yaw_error), human_mask
        )
        root_velocity = self._temporal_loss(
            prediction[..., (0, 2)], target[..., (0, 2)], human_mask, order=1
        )
        root_acceleration = self._temporal_loss(
            prediction[..., (0, 2)], target[..., (0, 2)], human_mask, order=2
        )

        pred_upper = prediction.index_select(-1, self.upper_position_channels)
        target_upper = target.index_select(-1, self.upper_position_channels)
        upper_position = _smooth_l1(pred_upper, target_upper, human_mask)

        pred_rot = prediction.index_select(-1, self.upper_rotation_channels).reshape(
            *prediction.shape[:2], len(UPPER_ROTATION_JOINTS), 6
        )
        target_rot = target.index_select(-1, self.upper_rotation_channels).reshape_as(pred_rot)
        upper_rotation = _masked_mean(_rotation_geodesic(pred_rot, target_rot), human_mask)

        object_translation = _smooth_l1(
            prediction[..., 9:12], target[..., 9:12], object_frame_mask
        )
        object_rotation = _masked_mean(
            _rotation_geodesic(prediction[..., 12:18], target[..., 12:18]),
            object_frame_mask,
        )

        pred_object_points, _ = self.geometry._object_geometry(
            prediction,
            batch["object_rest_points"],
            batch.get("object_rest_normals"),
            batch.get("object_rotation_reference"),
        )
        target_object_points, _ = self.geometry._object_geometry(
            target,
            batch["object_rest_points"],
            batch.get("object_rest_normals"),
            batch.get("object_rotation_reference"),
        )
        object_surface = _smooth_l1(
            pred_object_points, target_object_points, object_frame_mask
        )

        contact_probability = ((prediction[..., list(HAND_CONTACT_CHANNELS)] + 1.0) * 0.5).clamp(
            1e-5, 1.0 - 1e-5
        )
        target_contact = (
            target[..., list(HAND_CONTACT_CHANNELS)] > 0.0
        ).to(contact_probability.dtype)
        # PyTorch deliberately rejects probability-space BCE under CUDA
        # autocast because the sigmoid/BCE backward path is not fp16-safe.
        # Keep the existing [-1, 1] state semantics, but evaluate this small
        # loss term in fp32 rather than changing it to a logits objective.
        with torch.cuda.amp.autocast(enabled=False):
            contact_elementwise = F.binary_cross_entropy(
                contact_probability.float(), target_contact.float(), reduction="none"
            )
        contact_state = _masked_mean(
            contact_elementwise,
            human_mask & object_frame_mask,
        )

        human_velocity = self._temporal_loss(pred_upper, target_upper, human_mask, order=1)
        object_velocity = self._temporal_loss(
            prediction[..., 9:12], target[..., 9:12], object_frame_mask, order=1
        )
        human_acceleration = self._temporal_loss(pred_upper, target_upper, human_mask, order=2)
        object_acceleration = self._temporal_loss(
            prediction[..., 9:12], target[..., 9:12], object_frame_mask, order=2
        )
        velocity = human_velocity + object_velocity
        acceleration = human_acceleration + object_acceleration

        joints = self.geometry.joint_positions_world(prediction)
        target_joints = self.geometry.joint_positions_world(target)
        rotations = self.geometry.joint_rotations_world(prediction)
        pred_feet = joints.index_select(-2, self.foot_joint_ids)
        target_feet = target_joints.index_select(-2, self.foot_joint_ids)
        pred_foot_velocity = pred_feet[:, 1:] - pred_feet[:, :-1]
        target_foot_velocity = target_feet[:, 1:] - target_feet[:, :-1]
        foot_mask = human_mask[:, 1:] & human_mask[:, :-1]
        stationary = target_foot_velocity.norm(dim=-1) <= self.foot_stationary_threshold
        foot_sliding = _smooth_l1(
            pred_foot_velocity, target_foot_velocity, foot_mask.unsqueeze(-1) & stationary
        )
        hand_surface = self.geometry.hand_surface_points(joints, rotations)
        # Do not let contact supervision cheat by dragging the object away
        # from its supervised GT trajectory.
        hand_distance = self._hand_object_distance(
            joints, rotations, pred_object_points.detach()
        )
        present = object_frame_mask.unsqueeze(-1)
        contact_gate = (target_contact > 0.5) & present
        noncontact_gate = (~(target_contact > 0.5)) & present
        hand_surface_contact = _masked_mean(
            F.relu(hand_distance - self.contact_target_distance), contact_gate
        )
        noncontact_separation = _masked_mean(
            F.relu(self.noncontact_margin - hand_distance), noncontact_gate
        )

        scene_penetration = prediction.new_zeros(())
        lower_scene_penetration = prediction.new_zeros(())
        if "scene_sdf" in batch:
            upper_joints = joints.index_select(-2, self.upper_joint_ids)
            lower_joints = joints.index_select(-2, self.lower_joint_ids)
            flat_hand_surface = hand_surface.flatten(-3, -2)
            query_points = torch.cat(
                (upper_joints, flat_hand_surface, pred_object_points, lower_joints), dim=-2
            )
            query_points = canonical_points_to_world(
                query_points, batch.get("canonical_to_world")
            )
            sdf_values, inside = query_scene_sdf(
                query_points,
                batch["scene_sdf"],
                batch["scene_sdf_centroid"],
                batch["scene_sdf_extents"],
                batch.get("scene_sdf_index"),
            )
            upper_count = upper_joints.shape[-2]
            hand_surface_count = flat_hand_surface.shape[-2]
            query_mask = torch.cat(
                (
                    human_mask.unsqueeze(-1).expand(-1, -1, upper_count),
                    human_mask.unsqueeze(-1).expand(-1, -1, hand_surface_count),
                    object_frame_mask.unsqueeze(-1).expand(-1, -1, pred_object_points.shape[-2]),
                ),
                dim=-1,
            )
            original_count = query_mask.shape[-1]
            scene_penetration = _masked_mean(
                F.relu(-sdf_values[..., :original_count]),
                query_mask & inside[..., :original_count],
            )
            lower_values = sdf_values[..., original_count:]
            lower_inside = inside[..., original_count:]
            lower_mask = human_mask.unsqueeze(-1).expand_as(lower_inside)
            lower_scene_penetration = _masked_mean(
                F.relu(-lower_values), lower_mask & lower_inside
            )

        human_object_penetration = prediction.new_zeros(())
        if "object_sdf" in batch:
            object_world_rotation = transforms.rotation_6d_to_matrix(prediction[..., 12:18])
            reference = batch.get("object_rotation_reference")
            if reference is not None:
                object_world_rotation = object_world_rotation @ reference[:, None]
            upper_joints = joints.index_select(-2, self.upper_joint_ids)
            human_query_points = torch.cat(
                (upper_joints, hand_surface.flatten(-3, -2)), dim=-2
            )
            object_local_joints = torch.einsum(
                "btij,btnj->btni",
                object_world_rotation.transpose(-1, -2),
                human_query_points - prediction[..., 9:12].unsqueeze(-2),
            )
            object_sdf_values, object_inside = query_scene_sdf(
                object_local_joints,
                batch["object_sdf"],
                batch["object_sdf_centroid"],
                batch["object_sdf_extents"],
                batch.get("object_sdf_index"),
            )
            penetration_mask = object_frame_mask.unsqueeze(-1).expand_as(object_inside)
            human_object_penetration = _masked_mean(
                F.relu(-object_sdf_values), penetration_mask & object_inside
            )

        residual_channels = torch.tensor(
            sorted(
                set(UPPER_POSITION_CHANNELS)
                | set(UPPER_ROTATION_CHANNELS)
                | set(range(9, 18))
                | set(HAND_CONTACT_CHANNELS)
            ),
            dtype=torch.long,
            device=prediction.device,
        )
        residual_regularization = _masked_mean(
            (prediction.index_select(-1, residual_channels) - stage1_state.index_select(-1, residual_channels)).square(),
            human_mask,
        )
        root_translation_residual = _smooth_l1(
            prediction[..., (0, 2)], stage1_state[..., (0, 2)], human_mask
        )
        root_yaw_residual_value = _yaw_difference(
            prediction[..., 3:9], stage1_state[..., 3:9]
        )
        root_yaw_residual = _smooth_l1(
            root_yaw_residual_value,
            torch.zeros_like(root_yaw_residual_value),
            human_mask,
        )
        root_residual_regularization = root_translation_residual + root_yaw_residual
        return {
            "root_translation": root_translation,
            "root_rotation": root_rotation,
            "root_velocity": root_velocity,
            "root_acceleration": root_acceleration,
            "foot_sliding": foot_sliding,
            "upper_position": upper_position,
            "upper_rotation": upper_rotation,
            "object_translation": object_translation,
            "object_rotation": object_rotation,
            "object_surface": object_surface,
            "contact_state": contact_state,
            "velocity": velocity,
            "acceleration": acceleration,
            "hand_surface_contact": hand_surface_contact,
            "noncontact_separation": noncontact_separation,
            "scene_penetration": scene_penetration,
            "lower_scene_penetration": lower_scene_penetration,
            "human_object_penetration": human_object_penetration,
            "residual_regularization": residual_regularization,
            "root_residual_regularization": root_residual_regularization,
        }

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if "refined_state" not in outputs or "coarse_state" not in outputs:
            raise ValueError("Stage2 training requires return_intermediates=True")
        stage1_state = batch["stage1_state"]
        target_state = batch["target_state"]
        refined = self._state_terms(outputs["refined_state"], stage1_state, target_state, batch)
        coarse = self._state_terms(outputs["coarse_state"], stage1_state, target_state, batch)
        refined_total = sum(self.weights[name] * value for name, value in refined.items())
        coarse_total = sum(self.weights[name] * value for name, value in coarse.items())
        total = refined_total + self.coarse_supervision_weight * coarse_total
        result = {"loss": total, "refined_total": refined_total, "coarse_total": coarse_total}
        result.update({"refined/" + name: value for name, value in refined.items()})
        result.update({"coarse/" + name: value for name, value in coarse.items()})
        return result
