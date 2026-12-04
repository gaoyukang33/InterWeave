"""Losses that close Stage2 v4 relation tokens onto generated SMPL-X hands."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from models.relation_backbone import (
    HAND_SITES,
    RELATION_FEATURES,
    SITES_PER_HAND,
    dense_relation_field,
    world_to_object_sites,
)
from models.stage2_fullbody_normalizer import Stage2FullbodyNormalizer
from stage2_contact_repair_losses import Stage2ContactRepairCoreLoss
from stage2_light_geometry import SMPLXGeneratedHandGeometry


# MANO topology indices.  Index 268 is the neutral-mesh point nearest the
# metacarpal center; the remaining entries follow the SMPL-X hand-pose order:
# index, middle, pinky, ring, thumb.
MANO_CONTACT_SITE_INDICES = (268, 317, 444, 673, 556, 745)


def _masked_mean(
    value: torch.Tensor,
    mask: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    total_weight = mask.to(value.dtype).expand_as(value)
    if weight is not None:
        while weight.ndim < value.ndim:
            weight = weight.unsqueeze(-1)
        total_weight = total_weight * weight.to(value.dtype).expand_as(value)
    return (value * total_weight).sum() / total_weight.sum().clamp_min(1.0)


def select_contact_sites(hand_vertices: torch.Tensor) -> torch.Tensor:
    """Select palm/fingertip mesh vertices and flatten hand/site axes."""
    if hand_vertices.ndim != 5 or hand_vertices.shape[2] != 2:
        raise ValueError("hand_vertices must be [B,T,2,P,3]")
    indices = torch.as_tensor(
        MANO_CONTACT_SITE_INDICES,
        dtype=torch.long,
        device=hand_vertices.device,
    )
    if int(indices.max()) >= hand_vertices.shape[-2]:
        raise ValueError("hand vertex set does not preserve MANO indexing")
    selected = hand_vertices.index_select(-2, indices)
    return selected.flatten(2, 3)


class SMPLXHandSiteGeometry(nn.Module):
    """Differentiable palm/fingertip surface sites backed by SMPL-X mesh."""

    def __init__(
        self,
        model_root: str = "assets",
        hand_vertex_map: str = "assets/MANO_SMPLX_vertex_ids.pkl",
        forward_chunk: int = 128,
    ) -> None:
        super().__init__()
        self.geometry = SMPLXGeneratedHandGeometry(
            model_root=model_root,
            hand_vertex_map=hand_vertex_map,
            vertex_stride=1,
            forward_chunk=forward_chunk,
        )

    def forward(
        self,
        state: torch.Tensor,
        hand_rot6d: torch.Tensor,
        betas: torch.Tensor,
        genders: Sequence[str],
    ) -> torch.Tensor:
        return select_contact_sites(
            self.geometry(state, hand_rot6d, betas, genders)
        )


class Stage2RelationRepairCoreLoss(Stage2ContactRepairCoreLoss):
    """Motion objective without a learned preservation gate."""

    def __init__(
        self,
        normalizer: Stage2FullbodyNormalizer,
        velocity_weight: float = 0.25,
        acceleration_weight: float = 0.1,
        correction_regularization_weight: float = 0.02,
    ) -> None:
        super().__init__(
            normalizer,
            velocity_weight=velocity_weight,
            acceleration_weight=acceleration_weight,
            gate_supervision_weight=0.0,
            correction_regularization_weight=correction_regularization_weight,
        )


class RelationMotionClosureLoss(nn.Module):
    """Make the denoised relation field and final hand geometry agree."""

    def __init__(
        self,
        relation_x0_weight: float = 1.0,
        closure_weight: float = 2.0,
        site_reconstruction_weight: float = 0.5,
        contact_gap_weight: float = 4.0,
        tangent_slip_weight: float = 4.0,
        contact_stick_weight: float = 1.0,
        topology_weight: float = 0.5,
        contact_site_margin: float = 0.015,
        contact_site_cap: float = 0.05,
        stable_speed_threshold: float = 0.015,
        forward_chunk: int = 128,
    ) -> None:
        super().__init__()
        self.site_geometry = SMPLXHandSiteGeometry(forward_chunk=forward_chunk)
        self.weights = {
            "relation_x0": float(relation_x0_weight),
            "relation_closure": float(closure_weight),
            "site_reconstruction": float(site_reconstruction_weight),
            "contact_gap": float(contact_gap_weight),
            "tangent_slip": float(tangent_slip_weight),
            "contact_stick": float(contact_stick_weight),
            "contact_topology": float(topology_weight),
        }
        self.contact_site_margin = float(contact_site_margin)
        self.contact_site_cap = float(contact_site_cap)
        self.stable_speed_threshold = float(stable_speed_threshold)

    @staticmethod
    def _site_distance(
        sites_local: torch.Tensor, object_points: torch.Tensor
    ) -> torch.Tensor:
        return torch.linalg.vector_norm(
            sites_local.unsqueeze(-2) - object_points[:, None, None],
            dim=-1,
        ).amin(dim=-1)

    def site_contact_targets(
        self,
        target_sites: torch.Tensor,
        target_state: torch.Tensor,
        object_points: torch.Tensor,
        valid_mask: torch.Tensor,
        object_mask: torch.Tensor,
        contact_valid_mask: torch.Tensor,
        object_rotation_reference: Optional[torch.Tensor] = None,
        canonical_to_world: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_local = world_to_object_sites(
            target_sites,
            target_state,
            object_rotation_reference=object_rotation_reference,
            canonical_to_world=canonical_to_world,
        )
        distance = self._site_distance(target_local, object_points)
        shaped = distance.reshape(
            distance.shape[0], distance.shape[1], 2, SITES_PER_HAND
        )
        closest = shaped.amin(dim=-1, keepdim=True)
        threshold = closest + (
            self.contact_site_cap - closest
        ).clamp(
            min=0.0,
            max=self.contact_site_margin,
        )
        hand_contact = target_state[..., 225:227] > 0
        hand_valid = (
            valid_mask.bool().unsqueeze(-1)
            & object_mask.bool().reshape(-1, 1, 1)
            & contact_valid_mask[..., :2].bool()
        )
        contact = (
            hand_contact.unsqueeze(-1)
            & hand_valid.unsqueeze(-1)
            & (shaped <= threshold)
        )
        return contact.reshape_as(distance), distance

    def forward(
        self,
        prediction: Dict[str, torch.Tensor],
        clean_relation: torch.Tensor,
        refined_state: torch.Tensor,
        predicted_hand: torch.Tensor,
        target_state: torch.Tensor,
        target_hand: torch.Tensor,
        betas: torch.Tensor,
        genders: Sequence[str],
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        valid_mask: torch.Tensor,
        object_mask: torch.Tensor,
        contact_valid_mask: torch.Tensor,
        contact_confidence: torch.Tensor,
        predicted_sites: Optional[torch.Tensor] = None,
        target_sites: Optional[torch.Tensor] = None,
        object_rotation_reference: Optional[torch.Tensor] = None,
        canonical_to_world: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        expected = (
            refined_state.shape[0],
            refined_state.shape[1],
            HAND_SITES,
            object_points.shape[1],
            RELATION_FEATURES,
        )
        if clean_relation.shape != expected:
            raise ValueError(
                f"clean_relation must have shape {expected}, got {tuple(clean_relation.shape)}"
            )
        if predicted_sites is None:
            predicted_sites = self.site_geometry(
                refined_state, predicted_hand, betas, genders
            )
        if target_sites is None:
            with torch.no_grad():
                target_sites = self.site_geometry(
                    target_state, target_hand, betas, genders
                )
        target_sites = target_sites.detach()

        valid = valid_mask.bool() & object_mask.bool().reshape(-1, 1)
        site_valid = valid.unsqueeze(-1).expand(-1, -1, HAND_SITES)
        hand_annotation_valid = (
            valid.unsqueeze(-1) & contact_valid_mask[..., :2].bool()
        )
        site_annotation_valid = hand_annotation_valid.unsqueeze(-1).expand(
            -1, -1, -1, SITES_PER_HAND
        ).reshape_as(site_valid)
        site_contact, target_distance = self.site_contact_targets(
            target_sites,
            target_state,
            object_points,
            valid_mask,
            object_mask,
            contact_valid_mask,
            object_rotation_reference=object_rotation_reference,
            canonical_to_world=canonical_to_world,
        )
        # contact_valid_mask decides whether supervision exists. Confidence
        # modulates it, but a zero-valued sidecar score must not erase every
        # positive/negative topology and slip target in a valid episode.
        confidence = contact_confidence[..., :2].float().clamp(0.05, 1.0)
        site_confidence = confidence.unsqueeze(-1).expand(
            -1, -1, -1, SITES_PER_HAND
        ).reshape_as(site_contact)

        predicted_relation = dense_relation_field(
            predicted_sites,
            refined_state,
            object_points,
            object_normals,
            object_rotation_reference=object_rotation_reference,
            canonical_to_world=canonical_to_world,
        )
        predicted_local = world_to_object_sites(
            predicted_sites,
            refined_state,
            object_rotation_reference=object_rotation_reference,
            canonical_to_world=canonical_to_world,
        )
        target_local = world_to_object_sites(
            target_sites,
            target_state,
            object_rotation_reference=object_rotation_reference,
            canonical_to_world=canonical_to_world,
        )
        predicted_distance = self._site_distance(predicted_local, object_points)

        relation_mask = valid[:, :, None, None]
        terms: Dict[str, torch.Tensor] = {}
        terms["relation_x0"] = _masked_mean(
            (prediction["pred_relation_x0"] - clean_relation).square(),
            relation_mask,
        )
        terms["relation_closure"] = _masked_mean(
            F.smooth_l1_loss(
                prediction["pred_relation_x0"],
                predicted_relation,
                reduction="none",
            ),
            relation_mask,
        )
        position_error = F.smooth_l1_loss(
            predicted_local, target_local, reduction="none"
        )
        position_weight = 1.0 + 2.0 * site_contact.to(position_error.dtype)
        terms["site_reconstruction"] = _masked_mean(
            position_error, site_valid, position_weight
        )
        terms["contact_gap"] = _masked_mean(
            F.smooth_l1_loss(
                predicted_distance,
                target_distance.detach(),
                reduction="none",
            ),
            site_contact,
            site_confidence,
        )

        target_velocity = target_local[:, 1:] - target_local[:, :-1]
        predicted_velocity = predicted_local[:, 1:] - predicted_local[:, :-1]
        consecutive = site_contact[:, 1:] & site_contact[:, :-1]
        stable = consecutive & (
            torch.linalg.vector_norm(target_velocity, dim=-1)
            < self.stable_speed_threshold
        )
        transition_confidence = torch.minimum(
            site_confidence[:, 1:], site_confidence[:, :-1]
        )
        terms["tangent_slip"] = _masked_mean(
            F.smooth_l1_loss(
                predicted_velocity,
                target_velocity,
                reduction="none",
            ),
            consecutive,
            transition_confidence,
        )
        terms["contact_stick"] = _masked_mean(
            predicted_velocity.square(),
            stable,
            transition_confidence,
        )
        annotated_positive = (site_contact & site_annotation_valid).sum().float()
        annotated_negative = (
            ~site_contact & site_annotation_valid
        ).sum().float()
        positive_weight = torch.where(
            annotated_positive > 0,
            (annotated_negative / annotated_positive.clamp_min(1.0)).clamp(
                min=1.0, max=8.0
            ),
            annotated_positive.new_ones(()),
        )
        topology_class_weight = torch.where(
            site_contact,
            positive_weight.to(site_confidence.dtype),
            torch.ones_like(site_confidence),
        )
        terms["contact_topology"] = _masked_mean(
            F.binary_cross_entropy_with_logits(
                prediction["site_contact_logits"],
                site_contact.to(prediction["site_contact_logits"].dtype),
                reduction="none",
            ),
            site_annotation_valid,
            site_confidence * topology_class_weight,
        )
        predicted_contact = prediction["site_contact_logits"] > 0
        true_positive = (
            predicted_contact & site_contact & site_annotation_valid
        ).sum().float()
        false_positive = (
            predicted_contact & ~site_contact & site_annotation_valid
        ).sum().float()
        false_negative = (
            ~predicted_contact & site_contact & site_annotation_valid
        ).sum().float()
        precision = true_positive / (true_positive + false_positive).clamp_min(1.0)
        recall = true_positive / (true_positive + false_negative).clamp_min(1.0)
        terms["contact_topology_precision"] = precision
        terms["contact_topology_recall"] = recall
        terms["contact_topology_f1"] = (
            2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
        )
        terms["contact_topology_positive_fraction"] = (
            annotated_positive
            / (annotated_positive + annotated_negative).clamp_min(1.0)
        )
        terms["contact_topology_positive_weight"] = positive_weight
        total = sum(terms[name] * self.weights[name] for name in self.weights)
        return {
            "relation_motion_loss": total,
            "predicted_sites": predicted_sites,
            "target_sites": target_sites,
            "site_contact_target": site_contact,
            **terms,
        }
