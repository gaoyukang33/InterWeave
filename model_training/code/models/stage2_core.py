"""Learning-based Stage-2 upper-body/object contact refinement.

The refiner consumes a *metric* native-229 motion produced by Stage-1 and
performs two feed-forward passes:

1. an ambient pass that sees a broad hand/object and object/human field;
2. a proximity pass that rebuilds the fields from the coarse prediction.

By default the model does not refine the root or lower body.  An optional,
strictly bounded sequence-level root SE(2) head can correct horizontal
translation and yaw while leaving root height, root tilt, and every lower-body
local channel untouched.  Prefix frames used by autoregressive Stage-1 and the
final valid object pose are hard-kept.

Native-229 layout (metric translations/positions):

    0:18    root SE(3), object SE(3)
    18:99   yaw-local positions for joints 1..27
    99:225  parent-local 6D rotations for joints 1..21
    225:229 signed contact states

Object points must be centered in the same local object frame as channels
12:18.  Scene points and the reconstructed human/object motion must share one
metric coordinate frame (canonical or world is fine, as long as it is shared).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms


INTERNAL_DIM = 229
ROOT_CHANNELS = tuple(range(0, 9))
OBJECT_CHANNELS = tuple(range(9, 18))
HAND_CONTACT_CHANNELS = (225, 226)
HAND_SURFACE_ANCHOR_SCHEMA = "interweave_stage2_hand_surface_anchors_v1"

# Native joints 24/25 and 26/27 map to the left/right index-1 and middle-1
# SMPL-X joints.  Native joints 22/23 are the eyes and must never be used as
# hand contact proxies.
LEFT_HAND_PROXY_JOINTS = (24, 25)
RIGHT_HAND_PROXY_JOINTS = (26, 27)
HAND_PROXY_JOINTS = (LEFT_HAND_PROXY_JOINTS, RIGHT_HAND_PROXY_JOINTS)
HAND_PROXY_PARENTS = {24: 20, 25: 20, 26: 21, 27: 21}

# Spine, neck/head, clavicles, shoulders, elbows, wrists and the four hand-base
# proxies.  Positions are rebuilt kinematically from the predicted rotations;
# they are not an independent residual head.
UPPER_POSITION_JOINTS = (
    3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27
)
UPPER_ROTATION_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
SMPL22_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def _channels_for_position_joints(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        if not 1 <= joint <= 27:
            raise ValueError("Position joints must be in [1, 27]")
        start = 18 + (joint - 1) * 3
        channels.extend(range(start, start + 3))
    return tuple(channels)


def _channels_for_rotation_joints(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        if not 1 <= joint <= 21:
            raise ValueError("Rotation joints must be in [1, 21]")
        start = 99 + (joint - 1) * 6
        channels.extend(range(start, start + 6))
    return tuple(channels)


UPPER_POSITION_CHANNELS = _channels_for_position_joints(UPPER_POSITION_JOINTS)
UPPER_ROTATION_CHANNELS = _channels_for_rotation_joints(UPPER_ROTATION_JOINTS)
REFINED_CHANNELS = set(
    UPPER_POSITION_CHANNELS
    + UPPER_ROTATION_CHANNELS
    + OBJECT_CHANNELS
    + HAND_CONTACT_CHANNELS
)
ANCHOR_CHANNELS = tuple(index for index in range(INTERNAL_DIM) if index not in REFINED_CHANNELS)


def load_hand_surface_offsets(path: Optional[str]) -> Optional[torch.Tensor]:
    """Load deterministic wrist-local SMPL-X surface anchors."""
    if path is None or not str(path):
        return None
    resolved = Path(str(path)).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if resolved.suffix.lower() == ".json":
        with resolved.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = torch.load(resolved, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("schema") != HAND_SURFACE_ANCHOR_SCHEMA:
        raise ValueError(f"Unsupported hand surface anchor asset: {resolved}")
    offsets = torch.as_tensor(payload.get("offsets"), dtype=torch.float32)
    if offsets.ndim != 3 or offsets.shape[0] != 2 or offsets.shape[-1] != 3:
        raise ValueError("Hand surface offsets must be [2,P,3]")
    if offsets.shape[1] < 4 or not torch.isfinite(offsets).all():
        raise ValueError("Hand surface offsets are invalid")
    return offsets.contiguous()


def _yaw_matrix(rotation: torch.Tensor) -> torch.Tensor:
    """Return the Y-up yaw matrix of ``rotation``."""
    yaw = torch.atan2(rotation[..., 0, 2], rotation[..., 2, 2])
    c, s = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        (
            torch.stack((c, zero, s), dim=-1),
            torch.stack((zero, one, zero), dim=-1),
            torch.stack((-s, zero, c), dim=-1),
        ),
        dim=-2,
    )


def _bounded_axis_angle(raw: torch.Tensor, max_angle: float) -> torch.Tensor:
    """Map an unconstrained vector to an axis-angle with bounded norm."""
    norm = raw.norm(dim=-1, keepdim=True)
    # tanh(r) / r has limit 1 at r=0.  Using the analytic small-angle branch
    # preserves a non-zero derivative for zero-initialized residual heads.
    ratio = torch.tanh(norm) / norm.clamp_min(1e-6)
    ratio = torch.where(norm > 1e-6, ratio, 1.0 - norm.square() / 3.0)
    return raw * ratio * float(max_angle)


def _compose_rotation_6d(base_6d: torch.Tensor, delta_axis_angle: torch.Tensor) -> torch.Tensor:
    base_matrix = transforms.rotation_6d_to_matrix(base_6d)
    delta_matrix = transforms.axis_angle_to_matrix(delta_axis_angle)
    return transforms.matrix_to_rotation_6d(delta_matrix @ base_matrix)


class PointSetSensorEncoder(nn.Module):
    """Permutation-invariant masked point-field encoder."""

    def __init__(self, feature_dim: int, dim_model: int) -> None:
        super().__init__()
        hidden = max(dim_model // 2, 32)
        self.point_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim_model),
            nn.GELU(),
        )
        self.out = nn.Sequential(
            nn.Linear(dim_model * 2, dim_model),
            nn.GELU(),
            nn.LayerNorm(dim_model),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode ``[B,T,G,P,F]`` to ``[B,T,G,D]``."""
        if features.ndim != 5 or mask.shape != features.shape[:-1]:
            raise ValueError("Sensor features/mask must be [B,T,G,P,F]/[B,T,G,P]")
        encoded = self.point_mlp(features)
        valid = mask.unsqueeze(-1)
        weights = valid.to(encoded.dtype)
        mean = (encoded * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1.0)

        neg_large = torch.finfo(encoded.dtype).min
        maximum = encoded.masked_fill(~valid, neg_large).amax(dim=-2)
        any_valid = mask.any(dim=-1, keepdim=True)
        maximum = torch.where(any_valid, maximum, torch.zeros_like(maximum))
        return self.out(torch.cat((mean, maximum), dim=-1))


class GeometrySensorBuilder(nn.Module):
    """Build GRIP-like bidirectional fields from the current metric state."""

    feature_dim = 10

    def __init__(
        self,
        num_points: int,
        radius: float,
        hand_surface_offsets: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_points = int(num_points)
        self.radius = float(radius)
        self.register_buffer(
            "parents", torch.tensor(SMPL22_PARENTS, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "upper_joint_ids", torch.tensor(UPPER_POSITION_JOINTS, dtype=torch.long), persistent=False
        )
        if hand_surface_offsets is None:
            hand_surface_offsets = torch.empty(2, 0, 3, dtype=torch.float32)
        hand_surface_offsets = torch.as_tensor(
            hand_surface_offsets, dtype=torch.float32
        )
        if (
            hand_surface_offsets.ndim != 3
            or hand_surface_offsets.shape[0] != 2
            or hand_surface_offsets.shape[-1] != 3
        ):
            raise ValueError("hand_surface_offsets must be [2,P,3]")
        # This asset is configuration-owned and explicitly moved to the
        # query device in hand_surface_points().  It must not be a Module
        # buffer: DDP initial synchronization cannot safely coalesce the
        # populated sensor asset with the empty kinematics fallbacks.
        self.hand_surface_offsets = hand_surface_offsets.contiguous()

    @staticmethod
    def _validate_state(state: torch.Tensor) -> None:
        if state.ndim != 3 or state.shape[-1] != INTERNAL_DIM:
            raise ValueError(f"Expected metric native229 [B,T,{INTERNAL_DIM}], got {tuple(state.shape)}")

    def joint_positions_world(self, state: torch.Tensor) -> torch.Tensor:
        self._validate_state(state)
        root_position = state[..., 0:3]
        root_rotation = transforms.rotation_6d_to_matrix(state[..., 3:9])
        yaw = _yaw_matrix(root_rotation)
        local_nonroot = state[..., 18:99].reshape(*state.shape[:-1], 27, 3)
        world_nonroot = torch.einsum("...ij,...kj->...ki", yaw, local_nonroot)
        world_nonroot = world_nonroot + root_position.unsqueeze(-2)
        return torch.cat((root_position.unsqueeze(-2), world_nonroot), dim=-2)

    def joint_rotations_world(self, state: torch.Tensor) -> torch.Tensor:
        self._validate_state(state)
        root_rotation = transforms.rotation_6d_to_matrix(state[..., 3:9])
        local_nonroot = transforms.rotation_6d_to_matrix(
            state[..., 99:225].reshape(*state.shape[:-1], 21, 6)
        )
        world = [root_rotation]
        for joint in range(1, 22):
            parent = int(self.parents[joint])
            world.append(world[parent] @ local_nonroot[..., joint - 1, :, :])
        return torch.stack(world, dim=-3)

    @staticmethod
    def hand_proxy_points(joints: torch.Tensor) -> torch.Tensor:
        """Return left/right hand-base proxy points as [...,2,2,3]."""
        left = joints[..., list(LEFT_HAND_PROXY_JOINTS), :]
        right = joints[..., list(RIGHT_HAND_PROXY_JOINTS), :]
        return torch.stack((left, right), dim=-3)

    def hand_surface_points(
        self,
        joints: torch.Tensor,
        rotations: torch.Tensor,
    ) -> torch.Tensor:
        """Transform fixed wrist-local hand surface anchors to world space."""
        if self.hand_surface_offsets.shape[1] == 0:
            return self.hand_proxy_points(joints)
        wrists = joints[..., [20, 21], :]
        wrist_rotation = rotations[..., [20, 21], :, :]
        offsets = self.hand_surface_offsets.to(
            device=joints.device, dtype=joints.dtype
        )
        return (
            torch.einsum("...hij,hpj->...hpi", wrist_rotation, offsets)
            + wrists.unsqueeze(-2)
        )

    @staticmethod
    def _object_geometry(
        state: torch.Tensor,
        rest_points: torch.Tensor,
        rest_normals: Optional[torch.Tensor],
        rotation_reference: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if rest_points.ndim != 3 or rest_points.shape[-1] != 3:
            raise ValueError("object_rest_points must be [B,K,3]")
        if rest_points.shape[0] != state.shape[0]:
            raise ValueError("Object geometry batch size does not match state")
        rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
        if rotation_reference is not None:
            if rotation_reference.shape != (state.shape[0], 3, 3):
                raise ValueError("object_rotation_reference must be [B,3,3]")
            rotation = rotation @ rotation_reference[:, None]
        translation = state[..., 9:12]
        points = torch.einsum("btij,bkj->btki", rotation, rest_points)
        points = points + translation.unsqueeze(-2)
        if rest_normals is None:
            normals = torch.zeros_like(points)
        else:
            if rest_normals.shape != rest_points.shape:
                raise ValueError("object_rest_normals must match object_rest_points")
            normals = torch.einsum("btij,bkj->btki", rotation, rest_normals)
            normals = F.normalize(normals, dim=-1, eps=1e-8)
        return points, normals

    @staticmethod
    def _velocity(points: torch.Tensor) -> torch.Tensor:
        velocity = torch.zeros_like(points)
        if points.shape[1] > 1:
            velocity[:, 1:] = points[:, 1:] - points[:, :-1]
            velocity[:, 0] = velocity[:, 1]
        return velocity

    def _hand_object_field(
        self,
        joints: torch.Tensor,
        rotations: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hand_points = self.hand_surface_points(joints, rotations)
        wrists = joints[..., [20, 21], :]
        wrist_rotation = rotations[..., [20, 21], :, :]
        centers = hand_points.mean(dim=-2)

        distances = torch.cdist(centers.reshape(-1, 2, 3), object_points.reshape(-1, object_points.shape[-2], 3))
        count = min(self.num_points, object_points.shape[-2])
        nearest_distance, nearest_index = distances.topk(count, dim=-1, largest=False)
        batch, frames = joints.shape[:2]
        expanded_points = object_points[:, :, None].expand(-1, -1, 2, -1, -1)
        expanded_normals = object_normals[:, :, None].expand_as(expanded_points)
        gather_index = nearest_index.reshape(batch, frames, 2, count, 1).expand(-1, -1, -1, -1, 3)
        selected_points = torch.gather(expanded_points, 3, gather_index)
        selected_normals = torch.gather(expanded_normals, 3, gather_index)

        relative = selected_points - centers.unsqueeze(-2)
        relative_local = torch.einsum(
            "bthij,bthpj->bthpi", wrist_rotation.transpose(-1, -2), relative
        )
        normal_local = torch.einsum(
            "bthij,bthpj->bthpi", wrist_rotation.transpose(-1, -2), selected_normals
        )
        object_velocity = self._velocity(selected_points)
        hand_velocity = self._velocity(centers).unsqueeze(-2)
        relative_velocity = object_velocity - hand_velocity
        velocity_local = torch.einsum(
            "bthij,bthpj->bthpi", wrist_rotation.transpose(-1, -2), relative_velocity
        )
        features = torch.cat(
            (relative_local, normal_local, velocity_local, nearest_distance.reshape(batch, frames, 2, count, 1)),
            dim=-1,
        )
        mask = nearest_distance.reshape(batch, frames, 2, count) <= self.radius
        return features, mask

    def _object_human_field(
        self,
        state: torch.Tensor,
        joints: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        object_rotation_reference: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        count = min(self.num_points, object_points.shape[-2])
        sample_index = torch.linspace(
            0, object_points.shape[-2] - 1, count, device=state.device
        ).round().long()
        sampled_points = object_points.index_select(-2, sample_index)
        sampled_normals = object_normals.index_select(-2, sample_index)
        upper_points = joints.index_select(-2, self.upper_joint_ids)
        distance = torch.cdist(sampled_points.reshape(-1, count, 3), upper_points.reshape(-1, upper_points.shape[-2], 3))
        nearest_distance, nearest_index = distance.min(dim=-1)
        batch, frames = state.shape[:2]
        nearest_human = torch.gather(
            upper_points,
            2,
            nearest_index.reshape(batch, frames, count, 1).expand(-1, -1, -1, 3),
        )

        object_rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
        if object_rotation_reference is not None:
            object_rotation = object_rotation @ object_rotation_reference[:, None]
        relative_human = nearest_human - sampled_points
        relative_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), relative_human
        )
        center_relative = sampled_points - state[..., 9:12].unsqueeze(-2)
        point_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), center_relative
        )
        normal_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), sampled_normals
        )
        features = torch.cat(
            (point_local, relative_local, normal_local, nearest_distance.reshape(batch, frames, count, 1)),
            dim=-1,
        ).unsqueeze(2)
        mask = (nearest_distance.reshape(batch, frames, count) <= self.radius).unsqueeze(2)
        return features, mask

    def _object_scene_field(
        self,
        state: torch.Tensor,
        object_points: torch.Tensor,
        object_normals: torch.Tensor,
        scene_points: Optional[torch.Tensor],
        object_rotation_reference: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, frames = state.shape[:2]
        count = min(self.num_points, object_points.shape[-2])
        sample_index = torch.linspace(
            0, object_points.shape[-2] - 1, count, device=state.device
        ).round().long()
        sampled_points = object_points.index_select(-2, sample_index)
        sampled_normals = object_normals.index_select(-2, sample_index)
        if scene_points is None:
            features = state.new_zeros(batch, frames, 1, count, self.feature_dim)
            mask = torch.zeros(batch, frames, 1, count, dtype=torch.bool, device=state.device)
            return features, mask
        if scene_points.ndim != 3 or scene_points.shape[0] != batch or scene_points.shape[-1] != 3:
            raise ValueError("scene_points must be [B,S,3]")

        distance = torch.cdist(sampled_points.reshape(-1, count, 3), scene_points[:, None].expand(-1, frames, -1, -1).reshape(-1, scene_points.shape[-2], 3))
        nearest_distance, nearest_index = distance.min(dim=-1)
        expanded_scene = scene_points[:, None].expand(-1, frames, -1, -1)
        nearest_scene = torch.gather(
            expanded_scene,
            2,
            nearest_index.reshape(batch, frames, count, 1).expand(-1, -1, -1, 3),
        )
        object_rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
        if object_rotation_reference is not None:
            object_rotation = object_rotation @ object_rotation_reference[:, None]
        relative_scene = nearest_scene - sampled_points
        relative_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), relative_scene
        )
        center_relative = sampled_points - state[..., 9:12].unsqueeze(-2)
        point_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), center_relative
        )
        normal_local = torch.einsum(
            "btij,btkj->btki", object_rotation.transpose(-1, -2), sampled_normals
        )
        features = torch.cat(
            (point_local, relative_local, normal_local, nearest_distance.reshape(batch, frames, count, 1)),
            dim=-1,
        ).unsqueeze(2)
        mask = (nearest_distance.reshape(batch, frames, count) <= self.radius).unsqueeze(2)
        return features, mask

    def forward(
        self,
        state: torch.Tensor,
        object_rest_points: torch.Tensor,
        object_rest_normals: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        object_rotation_reference: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        joints = self.joint_positions_world(state)
        rotations = self.joint_rotations_world(state)
        object_points, object_normals = self._object_geometry(
            state, object_rest_points, object_rest_normals, object_rotation_reference
        )
        hand_features, hand_mask = self._hand_object_field(
            joints, rotations, object_points, object_normals
        )
        human_features, human_mask = self._object_human_field(
            state, joints, object_points, object_normals, object_rotation_reference
        )
        scene_features, scene_mask = self._object_scene_field(
            state, object_points, object_normals, scene_points, object_rotation_reference
        )
        return {
            "hand_features": hand_features,
            "hand_mask": hand_mask,
            "human_features": human_features,
            "human_mask": human_mask,
            "scene_features": scene_features,
            "scene_mask": scene_mask,
        }


class RefinementPass(nn.Module):
    """One modality-separated temporal refinement pass."""

    num_modalities = 4  # anchor, upper body, object, contact

    def __init__(
        self,
        dim_model: int,
        num_heads: int,
        num_layers: int,
        dropout_p: float,
        max_frames: int,
        max_upper_rotation_delta: float,
        max_object_translation_delta: float,
        max_object_rotation_delta: float,
        contact_logit_delta: float,
        enable_root_se2: bool = False,
        max_root_translation_delta: float = 0.10,
        max_root_yaw_delta: float = 10.0,
        root_ramp_frames: int = 6,
    ) -> None:
        super().__init__()
        self.max_frames = int(max_frames)
        self.max_upper_rotation_delta = math.radians(float(max_upper_rotation_delta))
        self.max_object_translation_delta = float(max_object_translation_delta)
        self.max_object_rotation_delta = math.radians(float(max_object_rotation_delta))
        self.contact_logit_delta = float(contact_logit_delta)
        self.enable_root_se2 = bool(enable_root_se2)
        self.max_root_translation_delta = float(max_root_translation_delta)
        self.max_root_yaw_delta = math.radians(float(max_root_yaw_delta))
        self.root_ramp_frames = int(root_ramp_frames)
        if self.max_root_translation_delta < 0 or self.max_root_yaw_delta < 0:
            raise ValueError("Root SE(2) bounds must be non-negative")
        if self.root_ramp_frames < 1:
            raise ValueError("root_ramp_frames must be positive")

        self.register_buffer("anchor_channels", torch.tensor(ANCHOR_CHANNELS, dtype=torch.long), persistent=False)
        self.register_buffer("upper_position_channels", torch.tensor(UPPER_POSITION_CHANNELS, dtype=torch.long), persistent=False)
        self.register_buffer("upper_rotation_channels", torch.tensor(UPPER_ROTATION_CHANNELS, dtype=torch.long), persistent=False)
        self.register_buffer("object_translation_channels", torch.arange(9, 12), persistent=False)
        self.register_buffer("object_rotation_channels", torch.arange(12, 18), persistent=False)
        self.register_buffer(
            "hand_contact_channels", torch.tensor(HAND_CONTACT_CHANNELS, dtype=torch.long), persistent=False
        )
        self.kinematics = GeometrySensorBuilder(num_points=1, radius=1.0)

        upper_input_dim = len(UPPER_POSITION_CHANNELS) + len(UPPER_ROTATION_CHANNELS)
        upper_output_dim = len(UPPER_ROTATION_JOINTS) * 3
        self.anchor_input = nn.Linear(len(ANCHOR_CHANNELS), dim_model)
        self.upper_input = nn.Linear(upper_input_dim, dim_model)
        self.object_input = nn.Linear(len(OBJECT_CHANNELS), dim_model)
        self.contact_input = nn.Linear(len(HAND_CONTACT_CHANNELS), dim_model)

        self.hand_sensor = PointSetSensorEncoder(GeometrySensorBuilder.feature_dim, dim_model)
        self.human_sensor = PointSetSensorEncoder(GeometrySensorBuilder.feature_dim, dim_model)
        self.scene_sensor = PointSetSensorEncoder(GeometrySensorBuilder.feature_dim, dim_model)
        self.hand_to_upper = nn.Linear(dim_model * 2, dim_model)

        self.frame_embedding = nn.Embedding(max_frames, dim_model)
        self.modality_embedding = nn.Embedding(self.num_modalities, dim_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=num_heads,
            dim_feedforward=dim_model * 4,
            dropout=dropout_p,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(dim_model)

        self.upper_head = nn.Linear(dim_model, upper_output_dim)
        self.object_head = nn.Linear(dim_model, 6)
        self.contact_head = nn.Linear(dim_model, 2)
        self.root_head = nn.Linear(dim_model, 4) if self.enable_root_se2 else None
        self._identity_initialize_heads()

    def _identity_initialize_heads(self) -> None:
        heads = [self.upper_head, self.object_head, self.contact_head]
        if self.root_head is not None:
            heads.append(self.root_head)
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _apply_root_se2(
        self,
        state: torch.Tensor,
        token_output: torch.Tensor,
        seq_lengths: Optional[torch.Tensor],
        preserve_prefix_frames: int,
        object_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply one bounded, low-frequency SE(2) correction per sequence.

        The correction is pooled from all valid post-prefix tokens and is
        smoothly introduced after the immutable Stage-1 prefix. A yaw-local
        factorisation preserves root tilt exactly. All non-root native
        channels, including the complete lower-body local pose, are unchanged.
        """
        if self.root_head is None:
            zero = state.new_zeros(state.shape[0], 3)
            return state, {
                "root_se2_delta": zero,
                "root_se2_gate": state.new_zeros(state.shape[0], 1),
                "root_ramp": state.new_zeros(*state.shape[:2]),
            }

        valid, _ = self._frame_masks(state, seq_lengths, preserve_prefix_frames)
        frame = torch.arange(state.shape[1], device=state.device)[None]
        pool_mask = valid & (frame >= int(preserve_prefix_frames))
        if object_mask is not None:
            present = object_mask.to(device=state.device, dtype=torch.bool).reshape(-1, 1)
            pool_mask = pool_mask & present
        frame_features = token_output.mean(dim=2)
        pool_weights = pool_mask.to(frame_features.dtype).unsqueeze(-1)
        pooled = (frame_features * pool_weights).sum(dim=1)
        pooled = pooled / pool_weights.sum(dim=1).clamp_min(1.0)
        # Keep the tiny trainable head and its downstream SE(2) path in fp32.
        # A default AMP scale of 65536 can overflow fp16 yaw gradients on the
        # first step even when the unscaled gradient is finite.
        with torch.cuda.amp.autocast(enabled=False):
            raw = self.root_head(pooled.float())
        gate = torch.sigmoid(raw[..., 3:4])
        translation_xz = (
            torch.tanh(raw[..., :2]) * self.max_root_translation_delta * gate
        )
        yaw_delta = torch.tanh(raw[..., 2:3]) * self.max_root_yaw_delta * gate
        has_context = pool_mask.any(dim=1, keepdim=True).to(state.dtype)
        translation_xz = translation_xz * has_context
        yaw_delta = yaw_delta * has_context

        ramp = (
            (frame - int(preserve_prefix_frames) + 1).to(state.dtype)
            / self.root_ramp_frames
        )
        ramp = ramp.clamp(0.0, 1.0) * valid.to(state.dtype)
        if object_mask is not None:
            ramp = ramp * object_mask.to(
                device=state.device, dtype=state.dtype
            ).reshape(-1, 1)
        frame_translation = translation_xz[:, None] * ramp.unsqueeze(-1)
        frame_yaw = yaw_delta[:, None, 0] * ramp

        root_translation = state[..., 0:3].clone()
        root_translation[..., 0] = (
            root_translation[..., 0] + frame_translation[..., 0]
        )
        root_translation[..., 2] = (
            root_translation[..., 2] + frame_translation[..., 1]
        )
        root_writable = ramp > 0
        root_translation = torch.where(
            root_writable.unsqueeze(-1), root_translation, state[..., 0:3]
        )

        root_rotation = transforms.rotation_6d_to_matrix(state[..., 3:9])
        base_yaw = _yaw_matrix(root_rotation)
        root_tilt = base_yaw.transpose(-1, -2) @ root_rotation
        c, s = torch.cos(frame_yaw), torch.sin(frame_yaw)
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        delta_yaw_matrix = torch.stack(
            (
                torch.stack((c, zero, s), dim=-1),
                torch.stack((zero, one, zero), dim=-1),
                torch.stack((-s, zero, c), dim=-1),
            ),
            dim=-2,
        )
        refined_rotation = delta_yaw_matrix @ base_yaw @ root_tilt
        refined_rotation_6d = transforms.matrix_to_rotation_6d(refined_rotation).to(state.dtype)
        refined_rotation_6d = torch.where(
            root_writable.unsqueeze(-1), refined_rotation_6d, state[..., 3:9]
        )

        output = state.index_copy(
            -1, torch.arange(0, 3, device=state.device), root_translation
        )
        output = output.index_copy(
            -1, torch.arange(3, 9, device=state.device), refined_rotation_6d
        )
        return output, {
            "root_se2_delta": torch.cat((translation_xz, yaw_delta), dim=-1),
            "root_se2_gate": gate * has_context,
            "root_ramp": ramp,
        }

    @staticmethod
    def _frame_masks(
        state: torch.Tensor,
        seq_lengths: Optional[torch.Tensor],
        preserve_prefix_frames: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, frames = state.shape[:2]
        if seq_lengths is None:
            seq_lengths = torch.full((batch,), frames, dtype=torch.long, device=state.device)
        else:
            seq_lengths = seq_lengths.to(device=state.device, dtype=torch.long).clamp(0, frames)
        frame = torch.arange(frames, device=state.device)[None]
        valid = frame < seq_lengths[:, None]
        writable = valid & (frame >= int(preserve_prefix_frames))
        object_writable = writable & (frame < (seq_lengths[:, None] - 1))
        return valid, object_writable

    def _tokens(
        self,
        state: torch.Tensor,
        sensors: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        batch, frames = state.shape[:2]
        if frames > self.max_frames:
            raise ValueError(f"Sequence has {frames} frames, max_frames={self.max_frames}")

        anchor = self.anchor_input(state.index_select(-1, self.anchor_channels))
        upper_values = torch.cat(
            (
                state.index_select(-1, self.upper_position_channels),
                state.index_select(-1, self.upper_rotation_channels),
            ),
            dim=-1,
        )
        upper = self.upper_input(upper_values)
        object_token = self.object_input(state[..., 9:18])
        contact = self.contact_input(state[..., 225:227])

        hand = self.hand_sensor(sensors["hand_features"], sensors["hand_mask"])
        if hand.shape[2] != 2:
            raise ValueError("Hand sensor must contain left/right groups")
        upper = upper + self.hand_to_upper(hand.flatten(2))
        human = self.human_sensor(sensors["human_features"], sensors["human_mask"]).squeeze(2)
        scene = self.scene_sensor(sensors["scene_features"], sensors["scene_mask"]).squeeze(2)
        object_token = object_token + human + scene
        contact = contact + self.hand_to_upper(hand.flatten(2))

        tokens = torch.stack((anchor, upper, object_token, contact), dim=2)
        frame_ids = torch.arange(frames, device=state.device)
        modality_ids = torch.arange(self.num_modalities, device=state.device)
        tokens = tokens + self.frame_embedding(frame_ids)[None, :, None]
        tokens = tokens + self.modality_embedding(modality_ids)[None, None]
        return tokens

    def _rebuild_upper_positions(
        self,
        base_state: torch.Tensor,
        refined_state: torch.Tensor,
    ) -> torch.Tensor:
        """Rebuild upper-body endpoints from rotations and Stage-1 bone offsets.

        Native positions and rotations used to be refined independently.  The
        inferred parent-frame offsets below keep the Stage-1 subject geometry
        while making the refined joint positions follow the same rotations that
        drive SMPL-X rendering.
        """
        base_world = self.kinematics.joint_positions_world(base_state)
        base_rotation = self.kinematics.joint_rotations_world(base_state)
        refined_rotation = self.kinematics.joint_rotations_world(refined_state)
        refined_world = [base_world[..., joint, :] for joint in range(28)]

        for joint in UPPER_POSITION_JOINTS:
            parent = (
                HAND_PROXY_PARENTS[joint]
                if joint in HAND_PROXY_PARENTS
                else SMPL22_PARENTS[joint]
            )
            offset_world = base_world[..., joint, :] - base_world[..., parent, :]
            offset_parent = torch.einsum(
                "...ij,...j->...i",
                base_rotation[..., parent, :, :].transpose(-1, -2),
                offset_world,
            )
            refined_offset = torch.einsum(
                "...ij,...j->...i", refined_rotation[..., parent, :, :], offset_parent
            )
            refined_world[joint] = refined_world[parent] + refined_offset

        selected_world = torch.stack(
            [refined_world[joint] for joint in UPPER_POSITION_JOINTS], dim=-2
        )
        root_position = base_state[..., 0:3]
        root_rotation = transforms.rotation_6d_to_matrix(base_state[..., 3:9])
        yaw_inverse = _yaw_matrix(root_rotation).transpose(-1, -2)
        selected_local = torch.einsum(
            "...ij,...kj->...ki", yaw_inverse, selected_world - root_position.unsqueeze(-2)
        )
        return selected_local.flatten(-2)

    def _apply_residual(
        self,
        state: torch.Tensor,
        token_output: torch.Tensor,
        seq_lengths: Optional[torch.Tensor],
        preserve_prefix_frames: int,
        object_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        valid, object_writable = self._frame_masks(state, seq_lengths, preserve_prefix_frames)
        frame = torch.arange(state.shape[1], device=state.device)[None]
        upper_writable = valid & (frame >= int(preserve_prefix_frames))
        if object_mask is not None:
            present = object_mask.to(device=state.device, dtype=torch.bool).reshape(-1, 1)
            object_writable = object_writable & present
            contact_writable = upper_writable & present
        else:
            contact_writable = upper_writable

        rotation_raw = self.upper_head(token_output[:, :, 1]).reshape(
            *state.shape[:2], len(UPPER_ROTATION_JOINTS), 3
        )
        rotation_axis_angle = _bounded_axis_angle(rotation_raw, self.max_upper_rotation_delta)

        base_rotation = state.index_select(-1, self.upper_rotation_channels).reshape(
            *state.shape[:2], len(UPPER_ROTATION_JOINTS), 6
        )
        refined_rotation = _compose_rotation_6d(base_rotation, rotation_axis_angle).flatten(-2)
        base_rotation_flat = base_rotation.flatten(-2)
        selected_rotation = torch.where(
            upper_writable.unsqueeze(-1), refined_rotation, base_rotation_flat
        )
        output = state.index_copy(-1, self.upper_rotation_channels, selected_rotation)

        base_position = state.index_select(-1, self.upper_position_channels)
        kinematic_position = self._rebuild_upper_positions(state, output)
        selected_position = torch.where(
            upper_writable.unsqueeze(-1), kinematic_position, base_position
        )
        output = output.index_copy(-1, self.upper_position_channels, selected_position)
        position_delta = kinematic_position - base_position

        object_raw = self.object_head(token_output[:, :, 2])
        object_translation_delta = torch.tanh(object_raw[..., :3]) * self.max_object_translation_delta
        object_axis_angle = _bounded_axis_angle(
            object_raw[..., 3:6], self.max_object_rotation_delta
        )
        refined_object_translation = state[..., 9:12] + object_translation_delta
        refined_object_rotation = _compose_rotation_6d(state[..., 12:18], object_axis_angle)
        selected_object_translation = torch.where(
            object_writable.unsqueeze(-1), refined_object_translation, state[..., 9:12]
        )
        selected_object_rotation = torch.where(
            object_writable.unsqueeze(-1), refined_object_rotation, state[..., 12:18]
        )
        output = output.index_copy(
            -1, self.object_translation_channels, selected_object_translation
        )
        output = output.index_copy(
            -1, self.object_rotation_channels, selected_object_rotation
        )

        contact_delta = torch.tanh(self.contact_head(token_output[:, :, 3])) * self.contact_logit_delta
        base_contact = state[..., 225:227].clamp(-0.999, 0.999)
        refined_contact = torch.tanh(torch.atanh(base_contact) + contact_delta)
        selected_contact = torch.where(
            contact_writable.unsqueeze(-1), refined_contact, state[..., 225:227]
        )
        output = output.index_copy(-1, self.hand_contact_channels, selected_contact)

        return output, {
            "upper_position_delta": position_delta,
            "upper_rotation_axis_angle": rotation_axis_angle,
            "object_translation_delta": object_translation_delta,
            "object_rotation_axis_angle": object_axis_angle,
            "contact_logit_delta": contact_delta,
            "upper_writable": upper_writable,
            "object_writable": object_writable,
        }

    def forward(
        self,
        state: torch.Tensor,
        sensors: Dict[str, torch.Tensor],
        seq_lengths: Optional[torch.Tensor] = None,
        preserve_prefix_frames: int = 2,
        object_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tokens = self._tokens(state, sensors)
        batch, frames = state.shape[:2]
        valid, _ = self._frame_masks(state, seq_lengths, preserve_prefix_frames)
        padding = (~valid).unsqueeze(-1).expand(-1, -1, self.num_modalities).reshape(batch, -1)
        sequence = tokens.reshape(batch, frames * self.num_modalities, -1).transpose(0, 1)
        encoded = self.transformer(sequence, src_key_padding_mask=padding)
        encoded = self.norm(encoded.transpose(0, 1).reshape(batch, frames, self.num_modalities, -1))
        rooted_state, root_residuals = self._apply_root_se2(
            state, encoded, seq_lengths, preserve_prefix_frames, object_mask
        )
        output, residuals = self._apply_residual(
            rooted_state, encoded, seq_lengths, preserve_prefix_frames, object_mask
        )
        residuals.update(root_residuals)
        return output, residuals


class UpperBodyObjectContactRefiner(nn.Module):
    """Two-pass LIGHT/GRIP/HOIFHLI-inspired Stage-2 refiner."""

    state_space = "metric_native229"

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 8,
        coarse_layers: int = 6,
        proximity_layers: int = 3,
        dropout_p: float = 0.1,
        max_frames: int = 64,
        ambient_points: int = 256,
        proximity_points: int = 128,
        ambient_radius: float = 0.60,
        proximity_radius: float = 0.15,
        preserve_prefix_frames: int = 2,
        max_upper_rotation_delta: float = 20.0,
        max_object_translation_delta: float = 0.05,
        max_object_rotation_delta: float = 10.0,
        proximity_max_upper_rotation_delta: float = 10.0,
        proximity_max_object_translation_delta: float = 0.02,
        proximity_max_object_rotation_delta: float = 5.0,
        contact_logit_delta: float = 2.0,
        hand_surface_anchor_path: Optional[str] = None,
        require_hand_surface_anchors: bool = False,
        require_scene_points: bool = False,
        enable_root_se2: bool = False,
        max_root_translation_delta: float = 0.10,
        max_root_yaw_delta: float = 10.0,
        root_ramp_frames: int = 6,
    ) -> None:
        super().__init__()
        if dim_model % num_heads:
            raise ValueError("dim_model must be divisible by num_heads")
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.require_scene_points = bool(require_scene_points)
        hand_surface_offsets = load_hand_surface_offsets(hand_surface_anchor_path)
        if require_hand_surface_anchors and hand_surface_offsets is None:
            raise ValueError("This Stage-2 configuration requires hand surface anchors")
        self.ambient_builder = GeometrySensorBuilder(
            ambient_points, ambient_radius, hand_surface_offsets
        )
        self.proximity_builder = GeometrySensorBuilder(
            proximity_points, proximity_radius, hand_surface_offsets
        )
        common_pass_kwargs = dict(
            dim_model=dim_model,
            num_heads=num_heads,
            dropout_p=dropout_p,
            max_frames=max_frames,
            contact_logit_delta=contact_logit_delta,
        )
        self.coarse_pass = RefinementPass(
            num_layers=coarse_layers,
            max_upper_rotation_delta=max_upper_rotation_delta,
            max_object_translation_delta=max_object_translation_delta,
            max_object_rotation_delta=max_object_rotation_delta,
            enable_root_se2=enable_root_se2,
            max_root_translation_delta=max_root_translation_delta,
            max_root_yaw_delta=max_root_yaw_delta,
            root_ramp_frames=root_ramp_frames,
            **common_pass_kwargs,
        )
        self.proximity_pass = RefinementPass(
            num_layers=proximity_layers,
            max_upper_rotation_delta=proximity_max_upper_rotation_delta,
            max_object_translation_delta=proximity_max_object_translation_delta,
            max_object_rotation_delta=proximity_max_object_rotation_delta,
            **common_pass_kwargs,
        )

    def _build_sensors(
        self,
        builder: GeometrySensorBuilder,
        state: torch.Tensor,
        object_rest_points: torch.Tensor,
        object_rest_normals: Optional[torch.Tensor],
        scene_points: Optional[torch.Tensor],
        object_rotation_reference: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if self.require_scene_points and scene_points is None:
            raise ValueError("This Stage-2 configuration requires scene_points")
        return builder(
            state,
            object_rest_points,
            object_rest_normals=object_rest_normals,
            scene_points=scene_points,
            object_rotation_reference=object_rotation_reference,
        )

    def coarse_refine(
        self,
        stage1_state: torch.Tensor,
        object_rest_points: torch.Tensor,
        object_rest_normals: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        object_rotation_reference: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        sensors = self._build_sensors(
            self.ambient_builder,
            stage1_state,
            object_rest_points,
            object_rest_normals,
            scene_points,
            object_rotation_reference,
        )
        return self.coarse_pass(
            stage1_state,
            sensors,
            seq_lengths=seq_lengths,
            preserve_prefix_frames=self.preserve_prefix_frames,
            object_mask=object_mask,
        )

    def proximity_refine(
        self,
        coarse_state: torch.Tensor,
        object_rest_points: torch.Tensor,
        object_rest_normals: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        object_rotation_reference: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # The proximity field is rebuilt from the coarse result.  This is the
        # learning-based counterpart of HOIFHLI's manual post-optimization.
        sensors = self._build_sensors(
            self.proximity_builder,
            coarse_state,
            object_rest_points,
            object_rest_normals,
            scene_points,
            object_rotation_reference,
        )
        return self.proximity_pass(
            coarse_state,
            sensors,
            seq_lengths=seq_lengths,
            preserve_prefix_frames=self.preserve_prefix_frames,
            object_mask=object_mask,
        )

    def forward(
        self,
        stage1_state: torch.Tensor,
        object_rest_points: torch.Tensor,
        object_rest_normals: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        object_rotation_reference: Optional[torch.Tensor] = None,
        seq_lengths: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        noise_levels: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
    ):
        if noise_levels is not None:
            raise ValueError(
                "GT-derived noise_levels were removed; Stage2 must use deployment-available inputs only"
            )
        coarse, coarse_residuals = self.coarse_refine(
            stage1_state,
            object_rest_points,
            object_rest_normals=object_rest_normals,
            scene_points=scene_points,
            object_rotation_reference=object_rotation_reference,
            seq_lengths=seq_lengths,
            object_mask=object_mask,
        )
        refined, proximity_residuals = self.proximity_refine(
            coarse,
            object_rest_points,
            object_rest_normals=object_rest_normals,
            scene_points=scene_points,
            object_rotation_reference=object_rotation_reference,
            seq_lengths=seq_lengths,
            object_mask=object_mask,
        )
        if return_intermediates:
            return {
                "refined_state": refined,
                "coarse_state": coarse,
                "coarse_residuals": coarse_residuals,
                "proximity_residuals": proximity_residuals,
            }
        return refined
