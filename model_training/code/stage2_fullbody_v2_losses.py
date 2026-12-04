"""Core objectives for Stage2-FULLBODY residual diffusion."""

from __future__ import annotations

from typing import Mapping, Optional

import torch
from torch import nn
import torch.nn.functional as F
from pytorch3d import transforms

from models.fullbody_backbone import (
    GATED_MODALITIES,
    LOWER_ROTATION_JOINTS,
    MODALITIES,
    UPPER_ROTATION_JOINTS,
    InterWeaveStage2Fullbody,
    blend_rotation_6d,
    neutral_hand_rot6d_like,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer


def _masked_mean(value: torch.Tensor, mask: torch.Tensor, weight: Optional[torch.Tensor] = None):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(value.dtype).expand_as(value)
    if weight is not None:
        while weight.ndim < value.ndim:
            weight = weight.unsqueeze(-1)
        weights = weights * weight.to(value.dtype).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def _axis_angle_geodesic(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_matrix = transforms.axis_angle_to_matrix(prediction)
    target_matrix = transforms.axis_angle_to_matrix(target)
    relative = pred_matrix.transpose(-1, -2) @ target_matrix
    return torch.linalg.vector_norm(transforms.matrix_to_axis_angle(relative), dim=-1)


def _rotation_6d_geodesic(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_matrix = transforms.rotation_6d_to_matrix(prediction)
    target_matrix = transforms.rotation_6d_to_matrix(target)
    relative = pred_matrix.transpose(-1, -2) @ target_matrix
    return torch.linalg.vector_norm(transforms.matrix_to_axis_angle(relative), dim=-1)


def _axis_angle_velocity(value: torch.Tensor, joints: int) -> torch.Tensor:
    rotation = transforms.axis_angle_to_matrix(
        value.reshape(*value.shape[:2], joints, 3)
    )
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return transforms.matrix_to_axis_angle(relative)


def _rotation_6d_velocity(value: torch.Tensor, joints: int) -> torch.Tensor:
    rotation = transforms.rotation_6d_to_matrix(
        value.reshape(*value.shape[:2], joints, 6)
    )
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    return transforms.matrix_to_axis_angle(relative)


def _soft_threshold(score: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
    return torch.sigmoid((score - 1.0) / temperature)


def quality_gate_targets(
    clean_metric: Mapping[str, torch.Tensor], base_hand: torch.Tensor,
    threshold_scale: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Build soft oracle gates from physically interpretable coarse-motion errors."""
    if threshold_scale <= 0:
        raise ValueError("threshold_scale must be positive")
    lower_rot = len(LOWER_ROTATION_JOINTS) * 3
    upper_rot = len(UPPER_ROTATION_JOINTS) * 3

    def correction_score(value, rotation_dim, translation_threshold, angle_threshold):
        rotation = value[..., :rotation_dim].reshape(*value.shape[:2], -1, 3)
        angle = torch.linalg.vector_norm(rotation, dim=-1).mean(dim=-1) / angle_threshold
        position = value[..., rotation_dim:].reshape(*value.shape[:2], -1, 3)
        distance = torch.linalg.vector_norm(position, dim=-1).mean(dim=-1) / translation_threshold
        return torch.maximum(angle, distance)

    root_score = torch.maximum(
        torch.linalg.vector_norm(clean_metric["root"][..., :3], dim=-1) / (0.03 * threshold_scale),
        torch.linalg.vector_norm(clean_metric["root"][..., 3:6], dim=-1) / torch.deg2rad(
            clean_metric["root"].new_tensor(8.0 * threshold_scale)
        ),
    )
    object_score = torch.maximum(
        torch.linalg.vector_norm(clean_metric["object"][..., :3], dim=-1) / (0.03 * threshold_scale),
        torch.linalg.vector_norm(clean_metric["object"][..., 3:6], dim=-1) / torch.deg2rad(
            clean_metric["object"].new_tensor(8.0 * threshold_scale)
        ),
    )
    hand_error = _rotation_6d_geodesic(
        base_hand.reshape(*base_hand.shape[:2], 30, 6),
        clean_metric["hand"].reshape(*base_hand.shape[:2], 30, 6),
    ).mean(dim=-1)
    return {
        "root": _soft_threshold(root_score),
        "lower": _soft_threshold(correction_score(
            clean_metric["lower"], lower_rot, 0.04 * threshold_scale, torch.deg2rad(clean_metric["lower"].new_tensor(10.0 * threshold_scale))
        )),
        "upper": _soft_threshold(correction_score(
            clean_metric["upper"], upper_rot, 0.04 * threshold_scale, torch.deg2rad(clean_metric["upper"].new_tensor(10.0 * threshold_scale))
        )),
        "object": _soft_threshold(object_score),
        "hand": _soft_threshold(hand_error / torch.deg2rad(hand_error.new_tensor(12.0 * threshold_scale))),
    }


def _temporal_errors(
    prediction: torch.Tensor, target: torch.Tensor, name: str, valid: torch.Tensor,
):
    velocity_mask = valid[:, 1:] & valid[:, :-1]
    acceleration_mask = velocity_mask[:, 1:] & velocity_mask[:, :-1]
    velocity_parts = []
    acceleration_parts = []

    if name == "hand":
        pred_velocity = _rotation_6d_velocity(prediction, 30)
        target_velocity = _rotation_6d_velocity(target, 30)
    else:
        rotation_dims = {
            "root": 3, "lower": len(LOWER_ROTATION_JOINTS) * 3,
            "upper": len(UPPER_ROTATION_JOINTS) * 3, "object": 3,
        }
        rotation_dim = rotation_dims[name]
        joints = rotation_dim // 3
        pred_velocity = _axis_angle_velocity(prediction[..., -rotation_dim:] if name in ("root", "object") else prediction[..., :rotation_dim], joints)
        target_velocity = _axis_angle_velocity(target[..., -rotation_dim:] if name in ("root", "object") else target[..., :rotation_dim], joints)
        position = prediction[..., :3] if name in ("root", "object") else prediction[..., rotation_dim:]
        position_target = target[..., :3] if name in ("root", "object") else target[..., rotation_dim:]
        pred_linear_velocity = position[:, 1:] - position[:, :-1]
        target_linear_velocity = position_target[:, 1:] - position_target[:, :-1]
        velocity_parts.append(_masked_mean(
            F.smooth_l1_loss(pred_linear_velocity, target_linear_velocity, reduction="none"),
            velocity_mask,
        ))
        acceleration_parts.append(_masked_mean(
            F.smooth_l1_loss(
                pred_linear_velocity[:, 1:] - pred_linear_velocity[:, :-1],
                target_linear_velocity[:, 1:] - target_linear_velocity[:, :-1],
                reduction="none",
            ), acceleration_mask,
        ))

    velocity_parts.append(_masked_mean(
        F.smooth_l1_loss(pred_velocity, target_velocity, reduction="none"), velocity_mask
    ))
    acceleration_parts.append(_masked_mean(
        F.smooth_l1_loss(
            pred_velocity[:, 1:] - pred_velocity[:, :-1],
            target_velocity[:, 1:] - target_velocity[:, :-1],
            reduction="none",
        ), acceleration_mask,
    ))
    return torch.stack(velocity_parts).mean(), torch.stack(acceleration_parts).mean()


class Stage2FullbodyCoreLoss(nn.Module):
    def __init__(
        self,
        normalizer: Stage2FullbodyNormalizer,
        root_x0_weight: float = 1.0,
        lower_x0_weight: float = 1.0,
        upper_x0_weight: float = 1.0,
        object_x0_weight: float = 1.0,
        hand_x0_weight: float = 2.0,
        root_translation_weight: float = 1.0,
        root_geodesic_weight: float = 0.5,
        lower_geodesic_weight: float = 0.35,
        upper_geodesic_weight: float = 0.35,
        object_translation_weight: float = 1.0,
        object_geodesic_weight: float = 0.5,
        hand_geodesic_weight: float = 0.5,
        contact_weight: float = 0.4,
        velocity_weight: float = 0.25,
        acceleration_weight: float = 0.1,
        gate_supervision_weight: float = 0.5,
        gate_threshold_scale: float = 2.0,
        correction_regularization_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        if gate_threshold_scale <= 0:
            raise ValueError("gate_threshold_scale must be positive")
        self.gate_threshold_scale = float(gate_threshold_scale)
        self.weights = {
            "root_x0": root_x0_weight, "lower_x0": lower_x0_weight,
            "upper_x0": upper_x0_weight, "object_x0": object_x0_weight,
            "hand_x0": hand_x0_weight, "root_translation": root_translation_weight,
            "root_geodesic": root_geodesic_weight, "lower_geodesic": lower_geodesic_weight,
            "upper_geodesic": upper_geodesic_weight,
            "object_translation": object_translation_weight,
            "object_geodesic": object_geodesic_weight,
            "hand_geodesic": hand_geodesic_weight, "contact": contact_weight,
            "velocity": velocity_weight, "acceleration": acceleration_weight,
            "gate_supervision": gate_supervision_weight,
            "correction_regularization": correction_regularization_weight,
        }

    def forward(
        self,
        prediction_normalized: Mapping[str, torch.Tensor],
        clean_normalized: Mapping[str, torch.Tensor],
        clean_metric: Mapping[str, torch.Tensor],
        contact_target: torch.Tensor,
        valid_mask: torch.Tensor,
        object_mask: Optional[torch.Tensor] = None,
        object_valid_mask: Optional[torch.Tensor] = None,
        contact_valid_mask: Optional[torch.Tensor] = None,
        contact_confidence: Optional[torch.Tensor] = None,
        base_hand: Optional[torch.Tensor] = None,
    ):
        valid = valid_mask.bool()
        obj_valid = valid if object_mask is None else valid & object_mask.bool().reshape(-1, 1)
        if object_valid_mask is not None:
            if object_valid_mask.shape != valid.shape:
                raise ValueError("object_valid_mask must be [B,T]")
            obj_valid = obj_valid & object_valid_mask.bool()
        if base_hand is None:
            base_hand = neutral_hand_rot6d_like(clean_metric["hand"])
        if base_hand.shape != clean_metric["hand"].shape:
            raise ValueError("base_hand must match clean hand shape")

        terms = {}
        for name in MODALITIES:
            mask = obj_valid if name == "object" else valid
            terms[f"{name}_x0"] = _masked_mean(
                (prediction_normalized[f"pred_{name}_x0"] - clean_normalized[name]).square(), mask
            )

        quality = quality_gate_targets(
            clean_metric, base_hand, threshold_scale=self.gate_threshold_scale
        )
        metric_prediction = self.normalizer.denormalize_predictions(prediction_normalized)
        raw_metric = {name: metric_prediction[f"pred_{name}_x0"] for name in MODALITIES}
        effective = InterWeaveStage2Fullbody.effective_corrections(
            raw_metric, prediction_normalized["gate_logits"], base_hand=base_hand
        )

        def mixed_term(refine_error, preserve_error, name, mask):
            weight = quality[name]
            return _masked_mean(
                refine_error * weight.unsqueeze(-1)
                + preserve_error * (1.0 - weight).unsqueeze(-1),
                mask,
            )

        root_refine = F.smooth_l1_loss(
            effective["root"][..., :3], clean_metric["root"][..., :3], reduction="none"
        )
        root_preserve = F.smooth_l1_loss(
            effective["root"][..., :3], torch.zeros_like(effective["root"][..., :3]),
            reduction="none",
        )
        terms["root_translation"] = mixed_term(root_refine, root_preserve, "root", valid)
        terms["root_geodesic"] = _masked_mean(
            _axis_angle_geodesic(
                effective["root"][..., 3:6], clean_metric["root"][..., 3:6]
            ) * quality["root"]
            + torch.linalg.vector_norm(effective["root"][..., 3:6], dim=-1)
            * (1.0 - quality["root"]),
            valid,
        )
        for name, joints in (("lower", LOWER_ROTATION_JOINTS), ("upper", UPPER_ROTATION_JOINTS)):
            predicted_rotation = effective[name][..., :len(joints) * 3].reshape(
                *valid.shape, len(joints), 3
            )
            target_rotation = clean_metric[name][..., :len(joints) * 3].reshape(
                *valid.shape, len(joints), 3
            )
            terms[f"{name}_geodesic"] = _masked_mean(
                _axis_angle_geodesic(predicted_rotation, target_rotation)
                * quality[name].unsqueeze(-1)
                + torch.linalg.vector_norm(predicted_rotation, dim=-1)
                * (1.0 - quality[name]).unsqueeze(-1),
                valid,
            )

        object_refine = F.smooth_l1_loss(
            effective["object"][..., :3], clean_metric["object"][..., :3], reduction="none"
        )
        object_preserve = F.smooth_l1_loss(
            effective["object"][..., :3], torch.zeros_like(effective["object"][..., :3]),
            reduction="none",
        )
        terms["object_translation"] = mixed_term(
            object_refine, object_preserve, "object", obj_valid
        )
        terms["object_geodesic"] = _masked_mean(
            _axis_angle_geodesic(
                effective["object"][..., 3:6], clean_metric["object"][..., 3:6]
            ) * quality["object"]
            + torch.linalg.vector_norm(effective["object"][..., 3:6], dim=-1)
            * (1.0 - quality["object"]),
            obj_valid,
        )
        effective_hand = effective["hand"].reshape(*valid.shape, 30, 6)
        target_hand = clean_metric["hand"].reshape(*valid.shape, 30, 6)
        base_hand_joints = base_hand.reshape(*valid.shape, 30, 6)
        terms["hand_geodesic"] = _masked_mean(
            _rotation_6d_geodesic(effective_hand, target_hand)
            * quality["hand"].unsqueeze(-1)
            + _rotation_6d_geodesic(effective_hand, base_hand_joints)
            * (1.0 - quality["hand"]).unsqueeze(-1),
            valid,
        )

        gate_losses = []
        for index, name in enumerate(GATED_MODALITIES):
            mask = obj_valid if name == "object" else valid
            gate_losses.append(_masked_mean(
                F.binary_cross_entropy_with_logits(
                    prediction_normalized["gate_logits"][..., index],
                    quality[name],
                    reduction="none",
                ), mask,
            ))
            terms[f"{name}_gate"] = _masked_mean(effective["gates"][..., index], mask)
            terms[f"{name}_gate_target"] = _masked_mean(quality[name], mask)
        terms["gate_supervision"] = torch.stack(gate_losses).mean()

        if prediction_normalized["contact_logits"].shape[-1] != 2:
            raise ValueError("Fullbody predicts exactly left/right hand contact")
        contact_target = contact_target[..., :2]
        contact_mask = valid.unsqueeze(-1).expand_as(contact_target)
        if contact_valid_mask is not None:
            contact_mask = contact_mask & contact_valid_mask[..., :2].bool()
        contact_weight_values = None if contact_confidence is None else contact_confidence[..., :2]
        terms["contact"] = _masked_mean(
            F.binary_cross_entropy_with_logits(
                prediction_normalized["contact_logits"],
                (contact_target > 0).to(contact_target.dtype),
                reduction="none",
            ),
            contact_mask,
            contact_weight_values,
        )

        temporal_velocity = []
        temporal_acceleration = []
        for name in MODALITIES:
            mask = obj_valid if name == "object" else valid
            if name == "hand":
                desired = blend_rotation_6d(
                    base_hand_joints, target_hand, quality[name]
                ).flatten(-2)
            else:
                desired = clean_metric[name] * quality[name].unsqueeze(-1)
            velocity, acceleration = _temporal_errors(effective[name], desired, name, mask)
            temporal_velocity.append(velocity)
            temporal_acceleration.append(acceleration)
        terms["velocity"] = torch.stack(temporal_velocity).mean()
        terms["acceleration"] = torch.stack(temporal_acceleration).mean()

        correction_penalties = []
        for name in GATED_MODALITIES:
            mask = obj_valid if name == "object" else valid
            if name == "hand":
                penalty = _rotation_6d_geodesic(
                    effective_hand, base_hand_joints
                ).square()
            else:
                penalty = effective[name].square()
            scale = 2.0 if name in ("root", "lower") else 1.0
            correction_penalties.append(scale * _masked_mean(penalty, mask))
        terms["correction_regularization"] = torch.stack(correction_penalties).mean()

        total = sum(terms[name] * float(weight) for name, weight in self.weights.items())
        return {
            "loss": total,
            "effective_corrections": effective,
            "quality_gate_targets": quality,
            **terms,
        }
