"""Differentiable generated-hand geometry objectives for Stage2-LIGHT.

Unlike the legacy Stage2 loss, this module never uses a neutral-hand proxy.
SMPL-X is driven by the predicted upper-body and 30 predicted hand rotations;
contact and penetration therefore backpropagate into the actual fingers.
"""

from __future__ import annotations

import math
import os
import pickle
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms
import smplx

from models.hand_decoder import InterWeaveStage2LIGHT, SMPL22_PARENTS
from stage2_losses import canonical_points_to_world, query_scene_sdf


STAGE1_COMPAT_ROTATION_FRAME = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)


class SMPLXGeneratedHandGeometry(nn.Module):
    """Gender-aware frozen SMPL-X forward with gradients to pose inputs."""

    def __init__(
        self,
        model_root: str = "assets",
        hand_vertex_map: str = "assets/MANO_SMPLX_vertex_ids.pkl",
        vertex_stride: int = 1,
        forward_chunk: int = 128,
    ) -> None:
        super().__init__()
        self.model_root = os.path.realpath(os.path.join(os.path.dirname(__file__), os.path.expanduser(model_root))) if not os.path.isabs(os.path.expanduser(model_root)) else os.path.realpath(os.path.expanduser(model_root))
        self.hand_vertex_map = os.path.realpath(os.path.join(os.path.dirname(__file__), os.path.expanduser(hand_vertex_map))) if not os.path.isabs(os.path.expanduser(hand_vertex_map)) else os.path.realpath(os.path.expanduser(hand_vertex_map))
        self.forward_chunk = int(forward_chunk)
        if self.forward_chunk < 1 or vertex_stride < 1:
            raise ValueError("forward_chunk and vertex_stride must be positive")
        if not os.path.isdir(self.model_root):
            raise FileNotFoundError(self.model_root)
        with open(self.hand_vertex_map, "rb") as handle:
            mapping = pickle.load(handle)
        left = torch.as_tensor(mapping["left_hand"], dtype=torch.long)[::vertex_stride]
        right = torch.as_tensor(mapping["right_hand"], dtype=torch.long)[::vertex_stride]
        if left.numel() < 16 or right.numel() != left.numel():
            raise ValueError("invalid MANO-to-SMPL-X hand vertex mapping")
        self.register_buffer("hand_vertex_ids", torch.stack((left, right)), persistent=False)
        self.register_buffer(
            "legacy_basis",
            torch.as_tensor(STAGE1_COMPAT_ROTATION_FRAME, dtype=torch.float32),
            persistent=False,
        )
        # These models are immutable external geometry assets. Keeping them out
        # of the module state avoids duplicating fixed SMPL-X parameters in
        # checkpoints and DDP broadcasts.
        self._models: Dict[Tuple[str, str], nn.Module] = {}

    def _model(self, gender: str, device: torch.device) -> nn.Module:
        gender = str(gender).lower()
        if gender not in {"male", "female"}:
            raise ValueError("OMOMO Stage2 requires male/female gender, got " + gender)
        key = (gender, str(device))
        if key not in self._models:
            model = smplx.create(
                self.model_root,
                model_type="smplx",
                gender=gender,
                ext="npz",
                num_betas=16,
                use_pca=False,
                flat_hand_mean=True,
                batch_size=1,
            ).to(device)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self._models[key] = model
        return self._models[key]

    def _native_body_axis_angle(self, state: torch.Tensor) -> torch.Tensor:
        root = transforms.rotation_6d_to_matrix(state[..., 3:9])
        local_nonroot = transforms.rotation_6d_to_matrix(
            state[..., 99:225].reshape(*state.shape[:-1], 21, 6)
        )
        global_legacy = [root]
        for joint in range(1, 22):
            global_legacy.append(global_legacy[SMPL22_PARENTS[joint]] @ local_nonroot[..., joint - 1, :, :])
        global_legacy = torch.stack(global_legacy, dim=-3)
        basis = self.legacy_basis.to(device=state.device, dtype=state.dtype)
        global_native = global_legacy @ basis.transpose(-1, -2)
        local_native = [global_native[..., 0, :, :]]
        for joint in range(1, 22):
            parent = SMPL22_PARENTS[joint]
            local_native.append(global_native[..., parent, :, :].transpose(-1, -2) @ global_native[..., joint, :, :])
        return transforms.matrix_to_axis_angle(torch.stack(local_native, dim=-3))

    @staticmethod
    def _target_pelvis(state: torch.Tensor) -> torch.Tensor:
        return state[..., 0:3]

    def forward(
        self,
        state: torch.Tensor,
        hand_rot6d: torch.Tensor,
        betas: torch.Tensor,
        genders: Sequence[str],
    ) -> torch.Tensor:
        """Return sparse generated hand vertices as [B,T,2,P,3]."""
        if state.ndim != 3 or state.shape[-1] != 229:
            raise ValueError("state must be [B,T,229]")
        batch, frames = state.shape[:2]
        if hand_rot6d.shape != (batch, frames, 180):
            raise ValueError("hand_rot6d must be [B,T,180]")
        if betas.shape != (batch, 16) or len(genders) != batch:
            raise ValueError("betas/genders must be [B,16]/length B")
        body = self._native_body_axis_angle(state)
        hands = transforms.matrix_to_axis_angle(
            transforms.rotation_6d_to_matrix(hand_rot6d.reshape(batch, frames, 30, 6))
        ).reshape(batch, frames, 90)
        pelvis = self._target_pelvis(state)
        result = state.new_zeros(batch, frames, 2, self.hand_vertex_ids.shape[1], 3)
        zeros_cache = {}
        for gender in sorted(set(str(value).lower() for value in genders)):
            batch_ids = torch.tensor(
                [i for i, value in enumerate(genders) if str(value).lower() == gender],
                device=state.device,
                dtype=torch.long,
            )
            group_body = body.index_select(0, batch_ids).reshape(-1, 22, 3).float()
            group_hands = hands.index_select(0, batch_ids).reshape(-1, 90).float()
            group_betas = betas.index_select(0, batch_ids)[:, None].expand(-1, frames, -1).reshape(-1, 16).float()
            group_pelvis = pelvis.index_select(0, batch_ids).reshape(-1, 3).float()
            model = self._model(gender, state.device)
            chunks = []
            for start in range(0, group_body.shape[0], self.forward_chunk):
                end = min(start + self.forward_chunk, group_body.shape[0])
                size = end - start
                if size not in zeros_cache:
                    zeros_cache[size] = lambda width, n=size: torch.zeros(n, width, device=state.device)
                zeros = zeros_cache[size]
                with torch.cuda.amp.autocast(enabled=False):
                    output = model(
                        global_orient=group_body[start:end, :1],
                        body_pose=group_body[start:end, 1:],
                        betas=group_betas[start:end],
                        left_hand_pose=group_hands[start:end, :45],
                        right_hand_pose=group_hands[start:end, 45:],
                        jaw_pose=zeros(3), leye_pose=zeros(3), reye_pose=zeros(3),
                        expression=zeros(model.expression.shape[1]), transl=zeros(3),
                        return_verts=True,
                    )
                    delta = group_pelvis[start:end] - output.joints[:, 0]
                    vertices = output.vertices + delta[:, None]
                    selected = vertices[:, self.hand_vertex_ids.reshape(-1)].reshape(
                        size, 2, self.hand_vertex_ids.shape[1], 3
                    )
                chunks.append(selected.to(state.dtype))
            group_result = torch.cat(chunks, dim=0).reshape(batch_ids.numel(), frames, 2, self.hand_vertex_ids.shape[1], 3)
            result = result.index_copy(0, batch_ids, group_result)
        return result


class Stage2LIGHTGeometryLoss(nn.Module):
    """Hand vertex, contact gap, object penetration, and grasp stability."""

    def __init__(
        self,
        model_root: str = "assets",
        hand_vertex_map: str = "assets/MANO_SMPLX_vertex_ids.pkl",
        vertex_stride: int = 1,
        forward_chunk: int = 128,
        hand_vertex_weight: float = 1.0,
        contact_gap_weight: float = 5.0,
        penetration_weight: float = 2.0,
        scene_penetration_weight: float = 2.0,
        grasp_stability_weight: float = 0.5,
        interaction_relation_weight: float = 1.0,
        contact_acceleration_weight: float = 0.5,
        contact_target_distance: float = 0.005,
        contact_topk_fraction: float = 0.05,
        cdist_chunk: int = 128,
    ) -> None:
        super().__init__()
        self.geometry = SMPLXGeneratedHandGeometry(model_root, hand_vertex_map, vertex_stride, forward_chunk)
        self.weights = {
            "hand_vertex": float(hand_vertex_weight), "contact_gap": float(contact_gap_weight),
            "penetration": float(penetration_weight), "grasp_stability": float(grasp_stability_weight),
            "interaction_relation": float(interaction_relation_weight),
            "contact_acceleration": float(contact_acceleration_weight),
            "scene_penetration": float(scene_penetration_weight),
        }
        self.contact_target_distance = float(contact_target_distance)
        self.contact_topk_fraction = float(contact_topk_fraction)
        self.cdist_chunk = int(cdist_chunk)
        if not 0 < self.contact_topk_fraction <= 1:
            raise ValueError("contact_topk_fraction must be in (0,1]")

    @staticmethod
    def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        while mask.ndim < value.ndim:
            mask = mask.unsqueeze(-1)
        weight = mask.to(value.dtype).expand_as(value)
        return (value * weight).sum() / weight.sum().clamp_min(1.0)

    def _nearest_distance(
        self,
        hands: torch.Tensor,
        objects: torch.Tensor,
        return_vertex_indices: bool = False,
    ):
        batch, frames, hand_count, points = hands.shape[:4]
        flat_hands = hands.reshape(batch * frames * hand_count, points, 3)
        flat_objects = objects[:, :, None].expand(-1, -1, hand_count, -1, -1).reshape(
            batch * frames * hand_count, objects.shape[-2], 3
        )
        chunks = []
        index_chunks = []
        for start in range(0, flat_hands.shape[0], self.cdist_chunk):
            end = min(start + self.cdist_chunk, flat_hands.shape[0])
            per_vertex = torch.cdist(
                flat_hands[start:end], flat_objects[start:end]
            ).amin(dim=-1)
            count = max(1, int(math.ceil(points * self.contact_topk_fraction)))
            nearest = per_vertex.topk(count, dim=-1, largest=False)
            chunks.append(nearest.values.mean(dim=-1))
            index_chunks.append(nearest.indices)
        distance = torch.cat(chunks).reshape(batch, frames, hand_count)
        if not return_vertex_indices:
            return distance
        indices = torch.cat(index_chunks).reshape(batch, frames, hand_count, -1)
        return distance, indices


    @staticmethod
    def _gather_contact_vertices(
        vertices: torch.Tensor, indices: torch.Tensor,
    ) -> torch.Tensor:
        return torch.gather(
            vertices, dim=-2,
            index=indices.unsqueeze(-1).expand(*indices.shape, 3),
        )

    @staticmethod
    def _object_rotation(
        state: torch.Tensor,
        object_rotation_reference: Optional[torch.Tensor],
        canonical_to_world: torch.Tensor,
    ) -> torch.Tensor:
        rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
        if object_rotation_reference is not None:
            world_to_canonical = canonical_to_world[:, :3, :3].transpose(-1, -2)
            rotation = (
                world_to_canonical[:, None]
                @ rotation
                @ object_rotation_reference[:, None]
            )
        return rotation

    @staticmethod
    def _object_surface(
        state: torch.Tensor,
        rotation: torch.Tensor,
        object_rest_points: torch.Tensor,
    ) -> torch.Tensor:
        return (
            torch.einsum("btij,bpj->btpi", rotation, object_rest_points)
            + state[..., 9:12].unsqueeze(-2)
        )

    def forward(
        self,
        predicted_state: torch.Tensor,
        predicted_hand: torch.Tensor,
        target_state: torch.Tensor,
        target_hand: torch.Tensor,
        betas: torch.Tensor,
        genders: Sequence[str],
        object_rest_points: torch.Tensor,
        object_rotation_reference: Optional[torch.Tensor],
        canonical_to_world: torch.Tensor,
        valid_mask: torch.Tensor,
        object_mask: torch.Tensor,
        contact_valid_mask: Optional[torch.Tensor] = None,
        object_sdf: Optional[torch.Tensor] = None,
        object_sdf_centroid: Optional[torch.Tensor] = None,
        object_sdf_extents: Optional[torch.Tensor] = None,
        object_sdf_index: Optional[torch.Tensor] = None,
        scene_sdf: Optional[torch.Tensor] = None,
        scene_sdf_centroid: Optional[torch.Tensor] = None,
        scene_sdf_extents: Optional[torch.Tensor] = None,
        scene_sdf_index: Optional[torch.Tensor] = None,
        predicted_vertices_override: Optional[torch.Tensor] = None,
        target_vertices_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        predicted_vertices = predicted_vertices_override
        if predicted_vertices is None:
            predicted_vertices = self.geometry(
                predicted_state, predicted_hand, betas, genders
            )
        target_vertices = target_vertices_override
        if target_vertices is None:
            with torch.no_grad():
                target_vertices = self.geometry(
                    target_state, target_hand, betas, genders
                )
        else:
            target_vertices = target_vertices.detach()
        expected_prefix = (
            predicted_state.shape[0], predicted_state.shape[1], 2
        )
        if (
            predicted_vertices.shape[:3] != expected_prefix
            or target_vertices.shape != predicted_vertices.shape
            or predicted_vertices.shape[-1] != 3
        ):
            raise ValueError(
                "precomputed hand vertices must have shape [B,T,2,P,3]"
            )
        hand_mask = valid_mask.bool() & object_mask.bool().reshape(-1, 1)
        hand_mask = hand_mask[:, :, None].expand(-1, -1, 2)
        hand_vertex = self._masked_mean((predicted_vertices - target_vertices).abs(), hand_mask)
        if canonical_to_world.shape != (predicted_state.shape[0], 4, 4):
            raise ValueError("canonical_to_world must be [B,4,4]")
        rotation = self._object_rotation(
            predicted_state, object_rotation_reference, canonical_to_world
        )
        target_rotation = self._object_rotation(
            target_state, object_rotation_reference, canonical_to_world
        )
        object_points = self._object_surface(
            predicted_state, rotation, object_rest_points
        )
        target_object_points = self._object_surface(
            target_state, target_rotation, object_rest_points
        )
        distance = self._nearest_distance(predicted_vertices, object_points)
        with torch.no_grad():
            target_distance, contact_vertex_indices = self._nearest_distance(
                target_vertices, target_object_points, return_vertex_indices=True
            )
        contact = target_state[..., 225:227] > 0
        if contact_valid_mask is not None:
            contact = contact & contact_valid_mask[..., :2].bool()
        contact = contact & hand_mask
        allowed_distance = target_distance.detach().clamp_min(
            self.contact_target_distance
        )
        contact_gap = self._masked_mean(
            F.relu(distance - allowed_distance), contact
        )
        relative_vertices = torch.einsum(
            "btij,bthpj->bthpi",
            rotation.transpose(-1, -2),
            predicted_vertices - predicted_state[..., None, None, 9:12],
        )
        with torch.no_grad():
            target_relative_vertices = torch.einsum(
                "btij,bthpj->bthpi",
                target_rotation.transpose(-1, -2),
                target_vertices - target_state[..., None, None, 9:12],
            )
        relative_anchors = self._gather_contact_vertices(
            relative_vertices, contact_vertex_indices
        )
        target_relative_anchors = self._gather_contact_vertices(
            target_relative_vertices, contact_vertex_indices
        )
        interaction_relation = self._masked_mean(
            (relative_anchors - target_relative_anchors).abs(), contact
        )
        relative_center = relative_anchors.mean(dim=-2)
        target_relative_center = target_relative_anchors.mean(dim=-2)
        stable_mask = contact[:, 1:] & contact[:, :-1]
        relative_velocity = relative_center[:, 1:] - relative_center[:, :-1]
        target_relative_velocity = (
            target_relative_center[:, 1:] - target_relative_center[:, :-1]
        )
        grasp_stability = self._masked_mean(
            (relative_velocity - target_relative_velocity).norm(dim=-1),
            stable_mask,
        )
        stable_acc_mask = contact[:, 2:] & contact[:, 1:-1] & contact[:, :-2]
        relative_acceleration = relative_velocity[:, 1:] - relative_velocity[:, :-1]
        target_relative_acceleration = target_relative_velocity[:, 1:] - target_relative_velocity[:, :-1]
        contact_acceleration = self._masked_mean(
            (relative_acceleration - target_relative_acceleration).norm(dim=-1),
            stable_acc_mask,
        )

        penetration = predicted_vertices.sum() * 0.0
        if object_sdf is not None:
            centered = predicted_vertices - predicted_state[..., 9:12].unsqueeze(-2).unsqueeze(-2)
            local = torch.einsum("btij,bthpj->bthpi", rotation.transpose(-1, -2), centered)
            sdf_value, inside = query_scene_sdf(
                local.flatten(2, 3).float(), object_sdf.float(),
                object_sdf_centroid.float(), object_sdf_extents.float(),
                object_sdf_index,
            )
            with torch.no_grad():
                target_centered = (
                    target_vertices
                    - target_state[..., 9:12].unsqueeze(-2).unsqueeze(-2)
                )
                target_local = torch.einsum(
                    "btij,bthpj->bthpi",
                    target_rotation.transpose(-1, -2),
                    target_centered,
                )
                target_sdf, target_inside = query_scene_sdf(
                    target_local.flatten(2, 3).float(),
                    object_sdf.float(),
                    object_sdf_centroid.float(),
                    object_sdf_extents.float(),
                    object_sdf_index,
                )
                allowed_penetration = (
                    F.relu(-target_sdf) * target_inside.to(target_sdf.dtype)
                )
            point_mask = hand_mask.repeat_interleave(local.shape[-2], dim=-1)
            penetration = self._masked_mean(
                F.relu(-sdf_value - allowed_penetration),
                inside & point_mask,
            )

        scene_penetration = predicted_vertices.sum() * 0.0
        if scene_sdf is not None:
            predicted_hand_world = canonical_points_to_world(
                predicted_vertices.flatten(2, 3), canonical_to_world
            )
            predicted_object_world = canonical_points_to_world(
                object_points, canonical_to_world
            )
            with torch.no_grad():
                target_hand_world = canonical_points_to_world(
                    target_vertices.flatten(2, 3), canonical_to_world
                )
                target_object_world = canonical_points_to_world(
                    target_object_points, canonical_to_world
                )
            scene_terms = []
            for predicted_points, target_points, point_mask in (
                (
                    predicted_hand_world,
                    target_hand_world,
                    hand_mask.repeat_interleave(predicted_vertices.shape[-2], dim=-1),
                ),
                (
                    predicted_object_world,
                    target_object_world,
                    hand_mask[:, :, 0, None].expand(
                        -1, -1, predicted_object_world.shape[-2]
                    ),
                ),
            ):
                sdf_value, inside = query_scene_sdf(
                    predicted_points.float(),
                    scene_sdf.float(),
                    scene_sdf_centroid.float(),
                    scene_sdf_extents.float(),
                    scene_sdf_index,
                )
                with torch.no_grad():
                    target_sdf, target_inside = query_scene_sdf(
                        target_points.float(),
                        scene_sdf.float(),
                        scene_sdf_centroid.float(),
                        scene_sdf_extents.float(),
                        scene_sdf_index,
                    )
                    allowed_penetration = (
                        F.relu(-target_sdf)
                        * target_inside.to(target_sdf.dtype)
                    )
                scene_terms.append(
                    self._masked_mean(
                        F.relu(-sdf_value - allowed_penetration),
                        inside & point_mask,
                    )
                )
            scene_penetration = torch.stack(scene_terms).mean()
        terms = {
            "hand_vertex": hand_vertex, "contact_gap": contact_gap,
            "interaction_relation": interaction_relation,
            "contact_acceleration": contact_acceleration,
            "penetration": penetration, "grasp_stability": grasp_stability,
            "scene_penetration": scene_penetration,
        }
        return {"geometry_loss": sum(terms[k] * self.weights[k] for k in self.weights), **terms,
                "predicted_hand_vertices": predicted_vertices, "hand_object_distance": distance}
