"""Persistent-contact Stage2 refiner conditioned on a frozen Stage1 rollout.

This version intentionally lives beside ``interweave_stage2_fullbody_v2``.  It
keeps that checkpoint contract untouched and changes the representation, not
just the loss: object surface samples remain tokens, upper-body joints and
finger chains are decoded separately, and contact anchors persist in the
object coordinate frame.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import nn
import pytorch3d.transforms as transforms

from models.fullbody_backbone import (
    CORRECTION_DIMS,
    GATED_MODALITIES,
    HAND_DIM,
    LOWER_ROTATION_CHANNELS,
    MODALITIES,
    UPPER_POSITION_REFINEMENT_JOINTS,
    UPPER_ROTATION_CHANNELS,
    UPPER_ROTATION_JOINTS,
    WRIST_JOINTS,
    InterWeaveStage2Fullbody,
    _compose_axis_angle,
    neutral_hand_rot6d_like,
)
from models.hand_decoder import (
    AdaLayerNorm,
    CrossAttention,
    PointPoolEncoder,
    RotarySelfAttention,
    TimestepEncoder,
)


FINGER_CHAINS = 10
HAND_JOINTS_PER_FINGER = 3
GLOBAL_TOKENS = 3  # root context, lower-body context, object motion
UPPER_TOKENS = len(UPPER_ROTATION_JOINTS)
MOTION_TOKENS = GLOBAL_TOKENS + UPPER_TOKENS + FINGER_CHAINS
UPPER_ROTATION_DIM = UPPER_TOKENS * 3
UPPER_POSITION_DIM = len(UPPER_POSITION_REFINEMENT_JOINTS) * 3


def _expand_timestep(value: torch.Tensor, batch: int, frames: int) -> torch.Tensor:
    if value.shape == (batch,):
        return value[:, None].expand(batch, frames)
    if value.shape != (batch, frames):
        raise ValueError("timestep must be [B] or [B,T]")
    return value


def _limit_vector(value: torch.Tensor, maximum: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    return value * (float(maximum) / norm.clamp_min(float(maximum))).clamp_max(1.0)


class SurfaceTokenEncoder(nn.Module):
    """Encode sampled rest-surface positions and normals without pooling."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(
        self, points: torch.Tensor, normals: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("object_points must be [B,K,3]")
        if normals is None:
            centered = points - points.mean(dim=1, keepdim=True)
            normals = torch.nn.functional.normalize(centered, dim=-1, eps=1e-6)
        if normals.shape != points.shape:
            raise ValueError("object_normals must match object_points")
        return self.net(torch.cat((points, normals), dim=-1))


class ContactEpisodeEncoder(nn.Module):
    """Track contact phase and a persistent object-frame surface anchor."""

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Linear(7, dim)
        self.hand_embedding = nn.Parameter(torch.zeros(2, dim))
        nn.init.normal_(self.hand_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, ff_dim, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=2)
        self.surface_norm = nn.LayerNorm(dim)
        self.surface_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.output_norm = nn.LayerNorm(dim)
        self.phase = nn.Linear(dim, 1)
        self.stick = nn.Linear(dim, 1)
        self.anchor_query = nn.Linear(dim, dim, bias=False)
        self.anchor_key = nn.Linear(dim, dim, bias=False)
        self.anchor_offset = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 3), nn.Tanh()
        )

    def forward(
        self,
        features: torch.Tensor,
        surface_tokens: torch.Tensor,
        surface_points: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch, frames, hands, _ = features.shape
        if hands != 2:
            raise ValueError("contact features must contain two hands")
        query = self.input(features) + self.hand_embedding[None, None]
        temporal = query.permute(0, 2, 1, 3).reshape(batch * hands, frames, -1)
        temporal_mask = (~valid_mask[:, None].expand(batch, hands, frames)).reshape(
            batch * hands, frames
        )
        temporal = self.temporal(temporal, src_key_padding_mask=temporal_mask)
        query = temporal.reshape(batch, hands, frames, -1).permute(0, 2, 1, 3)
        flat = query.reshape(batch, frames * hands, -1)
        surface_update, _ = self.surface_attention(
            self.output_norm(flat), self.surface_norm(surface_tokens),
            self.surface_norm(surface_tokens), need_weights=False,
        )
        hidden = self.output_norm(flat + surface_update).reshape(batch, frames, hands, -1)
        anchor_logits = torch.einsum(
            "bthd,bkd->bthk", self.anchor_query(hidden), self.anchor_key(surface_tokens)
        ) / math.sqrt(hidden.shape[-1])
        anchor_weight = torch.softmax(anchor_logits.float(), dim=-1).to(anchor_logits.dtype)
        anchor_local = torch.einsum("bthk,bkd->bthd", anchor_weight, surface_points)
        # The surface anchor is persistent; the bounded offset represents the
        # wrist center relative to that surface point.
        anchor_offset = self.anchor_offset(hidden) * 0.20
        return {
            "hidden": hidden,
            "contact_logits": self.phase(hidden).squeeze(-1),
            "stick_logits": self.stick(hidden).squeeze(-1),
            "contact_anchor_logits": anchor_logits,
            "contact_anchor_local": anchor_local,
            "contact_anchor_offset": anchor_offset,
        }


class ContactRepairBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.adaln = AdaLayerNorm(dim)
        self.self_attention = RotarySelfAttention(dim, heads, dropout)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attention = CrossAttention(dim, heads, dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        time_condition: torch.Tensor,
        positions: torch.Tensor,
        token_valid: torch.Tensor,
        memory: torch.Tensor,
        memory_valid: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.dropout(
            self.self_attention(self.adaln(x, time_condition), positions, token_valid)
        )
        x = x + self.dropout(
            self.cross_attention(self.cross_norm(x), memory, memory_valid)
        )
        x = x + self.dropout(self.ff(self.ff_norm(x)))
        return x * token_valid.unsqueeze(-1).to(x.dtype)


class InterWeaveStage2ContactRepair(InterWeaveStage2Fullbody):
    """Selective kinematic repair with persistent object-surface contact."""

    checkpoint_schema = "interweave_stage2_contact_repair_train_v3"

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        beta_dim: int = 16,
        preserve_prefix_frames: int = 2,
        max_object_translation: float = 0.05,
        max_object_rotation_degrees: float = 12.0,
    ) -> None:
        # Do not instantiate the v2 pooled-token network.  Inheriting only
        # keeps its native229 kinematic helpers and checkpoint-independent API.
        nn.Module.__init__(self)
        if dim_model % num_heads:
            raise ValueError("dim_model must be divisible by num_heads")
        self.dim_model = int(dim_model)
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.max_object_translation = float(max_object_translation)
        self.max_object_rotation = math.radians(float(max_object_rotation_degrees))

        self.root_input = nn.Linear(CORRECTION_DIMS["root"] + 9, dim_model)
        self.lower_input = nn.Linear(CORRECTION_DIMS["lower"], dim_model)
        self.object_input = nn.Linear(CORRECTION_DIMS["object"] + 9, dim_model)
        self.upper_joint_input = nn.Linear(12, dim_model)
        self.finger_input = nn.Linear(36, dim_model)
        self.stage1_condition = nn.Linear(229, dim_model)
        self.surface_encoder = SurfaceTokenEncoder(dim_model)
        self.scene_geometry = PointPoolEncoder(dim_model)
        self.shape_condition = nn.Linear(beta_dim, dim_model)
        self.null_scene = nn.Parameter(torch.zeros(1, dim_model))
        self.null_shape = nn.Parameter(torch.zeros(1, dim_model))
        self.contact_encoder = ContactEpisodeEncoder(
            dim_model, num_heads, ff_dim, dropout
        )

        self.token_embedding = nn.Parameter(torch.zeros(MOTION_TOKENS, dim_model))
        nn.init.normal_(self.token_embedding, std=0.02)
        self.time_encoder = TimestepEncoder(dim_model)
        self.blocks = nn.ModuleList(
            ContactRepairBlock(dim_model, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(dim_model)

        self.root_output = nn.Linear(dim_model, CORRECTION_DIMS["root"])
        self.lower_output = nn.Linear(dim_model, CORRECTION_DIMS["lower"])
        self.object_output = nn.Linear(dim_model, CORRECTION_DIMS["object"])
        self.upper_rotation_output = nn.Linear(dim_model, 3)
        self.upper_position_output = nn.Linear(dim_model, UPPER_POSITION_DIM)
        self.finger_output = nn.Linear(dim_model, HAND_JOINTS_PER_FINGER * 6)
        self.gate_outputs = nn.ModuleList(nn.Linear(dim_model, 1) for _ in GATED_MODALITIES)
        for head in self.gate_outputs:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -1.0)

    @classmethod
    def clean_targets(
        cls,
        stage1_state: torch.Tensor,
        target_state: torch.Tensor,
        hand_rot6d: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        targets = InterWeaveStage2Fullbody.clean_targets(
            stage1_state, target_state, hand_rot6d
        )
        # Root/lower motion are trusted Stage1 conditions.  Position residuals
        # are removed so wrist locations can only change through FK rotations.
        targets["root"] = torch.zeros_like(targets["root"])
        targets["lower"] = torch.zeros_like(targets["lower"])
        targets["upper"] = torch.cat(
            (targets["upper"][..., :UPPER_ROTATION_DIM],
             torch.zeros_like(targets["upper"][..., UPPER_ROTATION_DIM:])),
            dim=-1,
        )
        return targets

    @classmethod
    def _contact_features(cls, stage1_state: torch.Tensor) -> torch.Tensor:
        wrists = cls._joint_positions_world(stage1_state)[..., list(WRIST_JOINTS), :]
        object_rotation = transforms.rotation_6d_to_matrix(stage1_state[..., 12:18])
        object_inverse = object_rotation.transpose(-1, -2)
        relative = torch.einsum(
            "btij,bthj->bthi", object_inverse,
            wrists - stage1_state[..., 9:12].unsqueeze(-2),
        )
        velocity = torch.zeros_like(relative)
        velocity[:, 1:] = relative[:, 1:] - relative[:, :-1]
        contact = stage1_state[..., 225:227].unsqueeze(-1)
        return torch.nan_to_num(
            torch.cat((relative, velocity, contact), dim=-1),
            nan=0.0, posinf=0.0, neginf=0.0,
        )

    @classmethod
    def _upper_object_positions(cls, stage1_state: torch.Tensor) -> torch.Tensor:
        positions = cls._joint_positions_world(stage1_state)[
            ..., list(UPPER_ROTATION_JOINTS), :
        ]
        rotation = transforms.rotation_6d_to_matrix(stage1_state[..., 12:18])
        return torch.einsum(
            "btij,btkj->btki", rotation.transpose(-1, -2),
            positions - stage1_state[..., 9:12].unsqueeze(-2),
        )

    def forward(
        self,
        noisy_root: torch.Tensor,
        noisy_lower: torch.Tensor,
        noisy_upper: torch.Tensor,
        noisy_object: torch.Tensor,
        noisy_hand: torch.Tensor,
        stage1_state: torch.Tensor,
        timesteps: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        object_normals: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        coarse_hand_rot6d: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if stage1_state.ndim != 3 or stage1_state.shape[-1] != 229:
            raise ValueError("stage1_state must be [B,T,229]")
        batch, frames = stage1_state.shape[:2]
        values = {
            "root": noisy_root, "lower": noisy_lower, "upper": noisy_upper,
            "object": noisy_object, "hand": noisy_hand,
        }
        for name, value in values.items():
            if value.shape != (batch, frames, CORRECTION_DIMS[name]):
                raise ValueError(f"invalid {name} shape: {tuple(value.shape)}")
            if name not in timesteps:
                raise ValueError(f"missing timestep for {name}")
        if object_points is None:
            raise ValueError("Stage2 contact repair requires object_points")
        if valid_mask is None:
            valid_mask = torch.ones(
                batch, frames, dtype=torch.bool, device=stage1_state.device
            )
        else:
            valid_mask = valid_mask.to(device=stage1_state.device, dtype=torch.bool)
        if coarse_hand_rot6d is None:
            coarse_hand_rot6d = neutral_hand_rot6d_like(noisy_hand)
        if coarse_hand_rot6d.shape != noisy_hand.shape:
            raise ValueError("coarse_hand_rot6d must match noisy_hand")

        surface = self.surface_encoder(object_points, object_normals)
        contact = self.contact_encoder(
            self._contact_features(stage1_state), surface, object_points, valid_mask
        )

        upper_base = stage1_state.index_select(
            -1, torch.as_tensor(UPPER_ROTATION_CHANNELS, device=stage1_state.device)
        ).reshape(batch, frames, UPPER_TOKENS, 6)
        upper_noisy = noisy_upper[..., :UPPER_ROTATION_DIM].reshape(
            batch, frames, UPPER_TOKENS, 3
        )
        upper = self.upper_joint_input(torch.cat(
            (upper_noisy, upper_base, self._upper_object_positions(stage1_state)), dim=-1
        ))

        hand_noisy = noisy_hand.reshape(batch, frames, FINGER_CHAINS, 18)
        hand_base = coarse_hand_rot6d.reshape(batch, frames, FINGER_CHAINS, 18)
        fingers = self.finger_input(torch.cat((hand_noisy, hand_base), dim=-1))

        relation = contact["hidden"]
        upper_relation = []
        for joint in UPPER_ROTATION_JOINTS:
            if joint == WRIST_JOINTS[0]:
                upper_relation.append(relation[:, :, 0])
            elif joint == WRIST_JOINTS[1]:
                upper_relation.append(relation[:, :, 1])
            else:
                upper_relation.append(torch.zeros_like(relation[:, :, 0]))
        upper = upper + torch.stack(upper_relation, dim=2)
        finger_side = torch.arange(FINGER_CHAINS, device=stage1_state.device) // 5
        fingers = fingers + relation.index_select(2, finger_side)

        root = self.root_input(torch.cat((noisy_root, stage1_state[..., :9]), dim=-1))
        lower = self.lower_input(noisy_lower)
        obj = self.object_input(torch.cat((noisy_object, stage1_state[..., 9:18]), dim=-1))
        tokens = torch.cat(
            (root.unsqueeze(2), lower.unsqueeze(2), obj.unsqueeze(2), upper, fingers),
            dim=2,
        )
        tokens = tokens + self.token_embedding[None, None]

        level = {
            name: _expand_timestep(timesteps[name], batch, frames)
            for name in MODALITIES
        }
        token_level = torch.cat((
            level["root"].unsqueeze(-1), level["lower"].unsqueeze(-1),
            level["object"].unsqueeze(-1),
            level["upper"].unsqueeze(-1).expand(-1, -1, UPPER_TOKENS),
            level["hand"].unsqueeze(-1).expand(-1, -1, FINGER_CHAINS),
        ), dim=-1)
        time_condition = self.time_encoder(token_level).reshape(
            batch, frames * MOTION_TOKENS, self.dim_model
        )
        tokens = tokens.reshape(batch, frames * MOTION_TOKENS, self.dim_model)
        token_valid = valid_mask.repeat_interleave(MOTION_TOKENS, dim=1)
        positions = torch.arange(frames, device=stage1_state.device).repeat_interleave(
            MOTION_TOKENS
        )

        scene = (
            self.scene_geometry(scene_points) if scene_points is not None
            else self.null_scene.expand(batch, -1)
        )
        shape = (
            self.shape_condition(betas) if betas is not None
            else self.null_shape.expand(batch, -1)
        )
        relation_memory = relation.reshape(batch, frames * 2, self.dim_model)
        memory = torch.cat((
            self.stage1_condition(stage1_state), surface,
            relation_memory, scene[:, None], shape[:, None],
        ), dim=1)
        memory_valid = torch.cat((
            valid_mask,
            torch.ones(batch, surface.shape[1], dtype=torch.bool, device=surface.device),
            valid_mask.repeat_interleave(2, dim=1),
            torch.ones(batch, 2, dtype=torch.bool, device=surface.device),
        ), dim=1)
        for block in self.blocks:
            tokens = block(
                tokens, time_condition, positions, token_valid, memory, memory_valid
            )
        hidden = self.final_norm(tokens).reshape(
            batch, frames, MOTION_TOKENS, self.dim_model
        )
        root_hidden, lower_hidden, object_hidden = (
            hidden[:, :, 0], hidden[:, :, 1], hidden[:, :, 2]
        )
        upper_hidden = hidden[:, :, GLOBAL_TOKENS:GLOBAL_TOKENS + UPPER_TOKENS]
        finger_hidden = hidden[:, :, GLOBAL_TOKENS + UPPER_TOKENS:]
        upper_rotation = self.upper_rotation_output(upper_hidden).flatten(-2)
        upper_position = self.upper_position_output(upper_hidden.mean(dim=2))

        gate_sources = (
            root_hidden, lower_hidden, upper_hidden.mean(dim=2),
            object_hidden, finger_hidden.mean(dim=2),
        )
        gate_logits = torch.cat(
            tuple(head(source) for head, source in zip(self.gate_outputs, gate_sources)),
            dim=-1,
        )
        result = {
            "pred_root_x0": self.root_output(root_hidden),
            "pred_lower_x0": self.lower_output(lower_hidden),
            "pred_upper_x0": torch.cat((upper_rotation, upper_position), dim=-1),
            "pred_object_x0": self.object_output(object_hidden),
            "pred_hand_x0": self.finger_output(finger_hidden).flatten(-2),
            "gate_logits": gate_logits,
            **{key: value for key, value in contact.items() if key != "hidden"},
        }
        anchor_goal = contact["contact_anchor_local"] + contact["contact_anchor_offset"]
        object_rotation = transforms.rotation_6d_to_matrix(stage1_state[..., 12:18])
        goal_world = torch.einsum("btij,bthj->bthi", object_rotation, anchor_goal)
        goal_world = goal_world + stage1_state[..., 9:12].unsqueeze(-2)
        wrists = self._joint_positions_world(stage1_state)[..., list(WRIST_JOINTS), :]
        result["contact_goal_delta"] = goal_world - wrists
        return result

    def _sample_ddim_impl(
        self,
        diffusion,
        stage1_state: torch.Tensor,
        sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        object_normals: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        coarse_hand_rot6d: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        batch, frames = stage1_state.shape[:2]
        shapes = {
            name: (batch, frames, CORRECTION_DIMS[name]) for name in MODALITIES
        }
        if initial_noise is None:
            samples = {
                name: torch.randn(shape, device=stage1_state.device, dtype=stage1_state.dtype)
                for name, shape in shapes.items()
            }
        else:
            samples = {}
            for name, shape in shapes.items():
                value = initial_noise.get(name)
                if value is None or value.shape != shape:
                    raise ValueError(f"initial_noise[{name!r}] must have shape {shape}")
                samples[name] = value.to(stage1_state).clone()
        schedule = diffusion.ddim_schedule(sampling_steps).to(stage1_state.device)
        prediction = None
        for index, timestep_value in enumerate(schedule):
            previous_value = (
                schedule[index + 1] if index + 1 < len(schedule)
                else timestep_value.new_tensor(-1)
            )
            timestep = timestep_value.expand(batch)
            previous = previous_value.expand(batch)
            prediction = self(
                *(samples[name] for name in MODALITIES), stage1_state,
                {name: timestep for name in MODALITIES}, valid_mask=valid_mask,
                object_points=object_points, object_normals=object_normals,
                object_mask=object_mask, scene_points=scene_points, betas=betas,
                coarse_hand_rot6d=coarse_hand_rot6d,
            )
            for name in MODALITIES:
                samples[name] = diffusion.ddim_step(
                    name, samples[name], prediction[f"pred_{name}_x0"],
                    timestep, previous,
                )
        if prediction is None:
            raise RuntimeError("DDIM schedule is empty")
        return {
            **prediction,
            **{f"pred_{name}_x0": value for name, value in samples.items()},
        }

    def sample_ddim(self, diffusion, stage1_state: torch.Tensor, **kwargs):
        with torch.no_grad():
            return self._sample_ddim_impl(diffusion, stage1_state, **kwargs)

    def sample_ddim_grad(self, diffusion, stage1_state: torch.Tensor, **kwargs):
        return self._sample_ddim_impl(diffusion, stage1_state, **kwargs)

    def assemble_prediction(
        self,
        stage1_state: torch.Tensor,
        prediction: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        base_hand: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        # The v2 nearest-point projector is deliberately disabled.  Contact is
        # learned through a persistent object-frame anchor and FK objectives.
        assembled = InterWeaveStage2Fullbody.assemble_prediction(
            self, stage1_state, prediction, valid_mask=valid_mask,
            base_hand=base_hand, contact_projection_strength=0.0,
        )
        candidate = assembled["refined_state"]
        lower_index = torch.as_tensor(
            LOWER_ROTATION_CHANNELS, device=stage1_state.device
        )
        lower_local_index = lower_index - 99
        body_rotations = candidate[..., 99:225]
        body_rotations = body_rotations.index_copy(
            -1, lower_local_index, stage1_state.index_select(-1, lower_index)
        )

        translation_delta = _limit_vector(
            candidate[..., 9:12] - stage1_state[..., 9:12],
            self.max_object_translation,
        )
        object_translation = stage1_state[..., 9:12] + translation_delta
        base_rotation = transforms.rotation_6d_to_matrix(stage1_state[..., 12:18])
        candidate_rotation = transforms.rotation_6d_to_matrix(candidate[..., 12:18])
        rotation_delta = transforms.matrix_to_axis_angle(
            base_rotation.transpose(-1, -2) @ candidate_rotation
        )
        object_rotation = _compose_axis_angle(
            stage1_state[..., 12:18],
            _limit_vector(rotation_delta, self.max_object_rotation),
        )

        # Rebuild every body position from Stage1 bone offsets and predicted
        # rotations.  No wrist/hand position channel can bypass kinematics.
        kinematic_state = torch.cat((
            stage1_state[..., 0:9], object_translation, object_rotation,
            stage1_state[..., 18:99], body_rotations, candidate[..., 225:229],
        ), dim=-1)
        body_positions = self._rebuild_body_positions(
            stage1_state, kinematic_state
        )
        output = torch.cat((
            stage1_state[..., 0:9], object_translation, object_rotation,
            body_positions, body_rotations, candidate[..., 225:229],
        ), dim=-1)
        assembled["refined_state"] = output
        effective = dict(assembled["effective_corrections"])
        effective["root"] = torch.zeros_like(effective["root"])
        effective["lower"] = torch.zeros_like(effective["lower"])
        assembled["effective_corrections"] = effective
        return assembled

