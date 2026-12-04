"""Core (pre-geometry) objectives for Stage2-LIGHT E0/E1 validation.

Formal contact training additionally requires the SMPL-X hand-mesh geometry
loss described in STAGE2_LIGHT_MODEL.md; this module deliberately does not
substitute neutral-hand anchors for generated fingers.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms

from models.hand_decoder import UPPER_ROTATION_JOINTS
from models.stage2_light_normalizer import Stage2LIGHTNormalizer


def _masked_mean(value: torch.Tensor, mask: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(value.dtype).expand_as(value)
    if weight is not None:
        while weight.ndim < value.ndim:
            weight = weight.unsqueeze(-1)
        weights = weights * weight.to(value.dtype).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def _rotation_geodesic(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_matrix = transforms.rotation_6d_to_matrix(prediction)
    target_matrix = transforms.rotation_6d_to_matrix(target)
    relative = pred_matrix.transpose(-1, -2) @ target_matrix
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.acos(cosine)


class Stage2LIGHTCoreLoss(nn.Module):
    """Diffusion x0, rotation, object, contact, and temporal losses."""

    def __init__(
        self,
        normalizer: Stage2LIGHTNormalizer,
        upper_x0_weight: float = 1.0,
        object_x0_weight: float = 1.0,
        hand_x0_weight: float = 2.0,
        upper_geodesic_weight: float = 0.35,
        object_translation_weight: float = 1.0,
        object_geodesic_weight: float = 0.35,
        hand_geodesic_weight: float = 0.5,
        contact_weight: float = 0.4,
        velocity_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.weights = {
            "upper_x0": float(upper_x0_weight), "object_x0": float(object_x0_weight),
            "hand_x0": float(hand_x0_weight), "upper_geodesic": float(upper_geodesic_weight),
            "object_translation": float(object_translation_weight),
            "object_geodesic": float(object_geodesic_weight), "hand_geodesic": float(hand_geodesic_weight),
            "contact": float(contact_weight), "velocity": float(velocity_weight),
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
    ) -> Dict[str, torch.Tensor]:
        valid = valid_mask.bool()
        obj_valid = valid if object_mask is None else valid & object_mask.bool().reshape(-1, 1)
        if object_valid_mask is not None:
            if object_valid_mask.shape != valid.shape:
                raise ValueError("object_valid_mask must be [B,T]")
            obj_valid = obj_valid & object_valid_mask.bool()
        terms = {}
        for name in ("upper", "object", "hand"):
            pred = prediction_normalized[f"pred_{name}_x0"]
            mask = obj_valid if name == "object" else valid
            terms[f"{name}_x0"] = _masked_mean((pred - clean_normalized[name]).square(), mask)

        metric = self.normalizer.denormalize_predictions(prediction_normalized)
        pred_upper = metric["pred_upper_x0"].reshape(*valid.shape, len(UPPER_ROTATION_JOINTS), 6)
        gt_upper = clean_metric["upper"].reshape_as(pred_upper)
        pred_hand = metric["pred_hand_x0"].reshape(*valid.shape, 30, 6)
        gt_hand = clean_metric["hand"].reshape_as(pred_hand)
        terms["upper_geodesic"] = _masked_mean(_rotation_geodesic(pred_upper, gt_upper), valid)
        terms["hand_geodesic"] = _masked_mean(_rotation_geodesic(pred_hand, gt_hand), valid)
        terms["object_translation"] = _masked_mean(
            F.smooth_l1_loss(metric["pred_object_x0"][..., :3], clean_metric["object"][..., :3], reduction="none"), obj_valid
        )
        terms["object_geodesic"] = _masked_mean(
            _rotation_geodesic(metric["pred_object_x0"][..., 3:9], clean_metric["object"][..., 3:9]), obj_valid
        )
        contact_channels = prediction_normalized["contact_logits"].shape[-1]
        if contact_channels != 2:
            raise ValueError("Stage2-LIGHT predicts exactly left/right hand contact")
        if contact_target.shape[-1] < contact_channels:
            raise ValueError("contact_target must include left/right hand contact")
        contact_target = contact_target[..., :contact_channels]
        if contact_valid_mask is not None:
            contact_valid_mask = contact_valid_mask[..., :contact_channels]
        if contact_confidence is not None:
            contact_confidence = contact_confidence[..., :contact_channels]
        contact_mask = valid.unsqueeze(-1).expand_as(contact_target)
        if contact_valid_mask is not None:
            contact_mask = contact_mask & contact_valid_mask.bool()
        contact_binary = (contact_target > 0).to(prediction_normalized["contact_logits"].dtype)
        terms["contact"] = _masked_mean(
            F.binary_cross_entropy_with_logits(prediction_normalized["contact_logits"], contact_binary, reduction="none"),
            contact_mask, contact_confidence,
        )
        velocity_terms = []
        velocity_mask = valid[:, 1:] & valid[:, :-1]
        for name in ("upper", "object", "hand"):
            pred = metric[f"pred_{name}_x0"]
            target = clean_metric[name]
            mask = velocity_mask
            if name == "object":
                mask = obj_valid[:, 1:] & obj_valid[:, :-1]
            velocity_terms.append(_masked_mean(((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs(), mask))
        terms["velocity"] = torch.stack(velocity_terms).mean()
        total = sum(terms[name] * self.weights[name] for name in self.weights)
        return {"loss": total, **terms}
