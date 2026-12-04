"""Losses for the persistent-contact Stage2 v3 model."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms

from models.contact_backbone import (
    InterWeaveStage2ContactRepair,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer
from stage2_fullbody_v2_losses import Stage2FullbodyCoreLoss


def _masked_mean(
    value: torch.Tensor,
    mask: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(value.dtype).expand_as(value)
    if weight is not None:
        while weight.ndim < value.ndim:
            weight = weight.unsqueeze(-1)
        weights = weights * weight.to(value.dtype).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def _world_to_object(points: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
    return torch.einsum(
        "btij,bthj->bthi", rotation.transpose(-1, -2),
        points - state[..., 9:12].unsqueeze(-2),
    )


def persistent_anchor_targets(
    target_local_wrists: torch.Tensor,
    object_points: torch.Tensor,
    contact_mask: torch.Tensor,
) -> torch.Tensor:
    """Choose one sampled surface point for every contiguous contact episode."""
    batch, frames, hands, _ = target_local_wrists.shape
    target = torch.zeros(
        batch, frames, hands, dtype=torch.long, device=target_local_wrists.device
    )
    detached_mask = contact_mask.detach()
    for batch_index in range(batch):
        for hand_index in range(hands):
            active = torch.nonzero(
                detached_mask[batch_index, :, hand_index], as_tuple=False
            ).flatten()
            if not active.numel():
                continue
            boundaries = torch.nonzero(active[1:] != active[:-1] + 1, as_tuple=False).flatten()
            starts = torch.cat((active.new_zeros(1), boundaries + 1))
            ends = torch.cat((boundaries + 1, active.new_tensor([active.numel()])))
            for start, end in zip(starts.tolist(), ends.tolist()):
                frame_index = active[start:end]
                wrist = target_local_wrists[batch_index, frame_index, hand_index]
                distance = (
                    wrist[:, None] - object_points[batch_index, None]
                ).square().sum(dim=-1).mean(dim=0)
                target[batch_index, frame_index, hand_index] = distance.argmin()
    return target


class Stage2ContactRepairCoreLoss(Stage2FullbodyCoreLoss):
    """v2 diffusion objectives restricted to the v3 repair subspace."""

    def __init__(
        self,
        normalizer: Stage2FullbodyNormalizer,
        velocity_weight: float = 0.25,
        acceleration_weight: float = 0.1,
        gate_supervision_weight: float = 0.5,
        gate_threshold_scale: float = 2.0,
        correction_regularization_weight: float = 0.02,
    ) -> None:
        super().__init__(
            normalizer,
            root_x0_weight=0.0,
            lower_x0_weight=0.0,
            upper_x0_weight=1.0,
            object_x0_weight=0.5,
            hand_x0_weight=2.0,
            root_translation_weight=0.0,
            root_geodesic_weight=0.0,
            lower_geodesic_weight=0.0,
            upper_geodesic_weight=0.5,
            object_translation_weight=0.5,
            object_geodesic_weight=0.25,
            hand_geodesic_weight=0.75,
            contact_weight=0.5,
            velocity_weight=velocity_weight,
            acceleration_weight=acceleration_weight,
            gate_supervision_weight=gate_supervision_weight,
            gate_threshold_scale=gate_threshold_scale,
            correction_regularization_weight=correction_regularization_weight,
        )


class PersistentContactLoss(nn.Module):
    """Supervise contact topology, FK relation, and non-sliding dynamics."""

    def __init__(
        self,
        anchor_nll_weight: float = 1.0,
        anchor_offset_weight: float = 2.0,
        fk_relation_weight: float = 3.0,
        tangent_slip_weight: float = 2.0,
        anchor_consistency_weight: float = 1.0,
        stick_weight: float = 0.5,
        stick_speed_threshold: float = 0.015,
    ) -> None:
        super().__init__()
        self.weights = {
            "anchor_nll": float(anchor_nll_weight),
            "anchor_offset": float(anchor_offset_weight),
            "fk_relation": float(fk_relation_weight),
            "tangent_slip": float(tangent_slip_weight),
            "anchor_consistency": float(anchor_consistency_weight),
            "stick": float(stick_weight),
        }
        self.stick_speed_threshold = float(stick_speed_threshold)

    def forward(
        self,
        prediction: Dict[str, torch.Tensor],
        refined_state: torch.Tensor,
        target_state: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        valid_mask: torch.Tensor,
        object_mask: torch.Tensor,
        contact_valid_mask: torch.Tensor,
        contact_confidence: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        target_wrists = InterWeaveStage2ContactRepair._joint_positions_world(
            target_state
        )[..., [20, 21], :]
        refined_wrists = InterWeaveStage2ContactRepair._joint_positions_world(
            refined_state
        )[..., [20, 21], :]
        target_local = _world_to_object(target_wrists, target_state)
        refined_local = _world_to_object(refined_wrists, refined_state)

        contact = target_state[..., 225:227] > 0
        contact_mask = (
            valid_mask.bool().unsqueeze(-1)
            & contact
            & contact_valid_mask[..., :2].bool()
            & object_mask.bool().reshape(-1, 1, 1)
        )
        confidence = contact_confidence[..., :2].float().clamp_min(0.0)
        anchor_index = persistent_anchor_targets(
            target_local, object_points, contact_mask
        )

        log_probability = prediction["contact_anchor_logits"].float().log_softmax(dim=-1)
        anchor_nll = -log_probability.gather(
            -1, anchor_index.unsqueeze(-1)
        ).squeeze(-1)

        batch, frames, hands = anchor_index.shape
        points = object_points[:, None, None].expand(-1, frames, hands, -1, -1)
        normals = object_normals[:, None, None].expand(-1, frames, hands, -1, -1)
        gather_index = anchor_index[..., None, None].expand(-1, -1, -1, 1, 3)
        target_anchor = points.gather(3, gather_index).squeeze(3)
        target_normal = F.normalize(
            normals.gather(3, gather_index).squeeze(3), dim=-1, eps=1e-6
        )
        target_offset = target_local - target_anchor

        terms: Dict[str, torch.Tensor] = {}
        terms["anchor_nll"] = _masked_mean(
            anchor_nll, contact_mask, confidence
        )
        terms["anchor_offset"] = _masked_mean(
            F.smooth_l1_loss(
                prediction["contact_anchor_offset"], target_offset,
                reduction="none",
            ), contact_mask, confidence,
        )
        terms["fk_relation"] = _masked_mean(
            F.smooth_l1_loss(refined_local, target_local, reduction="none"),
            contact_mask, confidence,
        )

        consecutive = contact_mask[:, 1:] & contact_mask[:, :-1]
        target_velocity = target_local[:, 1:] - target_local[:, :-1]
        refined_velocity = refined_local[:, 1:] - refined_local[:, :-1]
        stick_target = consecutive & (
            torch.linalg.vector_norm(target_velocity, dim=-1)
            < self.stick_speed_threshold
        )
        stick_label = torch.zeros_like(contact_mask, dtype=target_local.dtype)
        stick_label[:, 1:] = stick_target.to(target_local.dtype)
        terms["stick"] = _masked_mean(
            F.binary_cross_entropy_with_logits(
                prediction["stick_logits"], stick_label, reduction="none"
            ), contact_mask, confidence,
        )

        velocity_error = refined_velocity - target_velocity
        normal = target_normal[:, 1:]
        tangent_error = velocity_error - (
            velocity_error * normal
        ).sum(dim=-1, keepdim=True) * normal
        transition_confidence = torch.minimum(confidence[:, 1:], confidence[:, :-1])
        terms["tangent_slip"] = _masked_mean(
            F.smooth_l1_loss(
                tangent_error, torch.zeros_like(tangent_error), reduction="none"
            ), stick_target, transition_confidence,
        )

        predicted_anchor = prediction["contact_anchor_local"]
        anchor_velocity = predicted_anchor[:, 1:] - predicted_anchor[:, :-1]
        terms["anchor_consistency"] = _masked_mean(
            anchor_velocity.square(), stick_target, transition_confidence,
        )
        total = sum(terms[name] * self.weights[name] for name in self.weights)
        return {"persistent_contact_loss": total, **terms}

