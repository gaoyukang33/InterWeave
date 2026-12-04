"""Quality-gated full-body residual denoiser conditioned on frozen Stage1 output."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
import pytorch3d.transforms as transforms

from models.contact_first_refiner import project_wrists_to_object
from models.hand_decoder import (
    AdaLayerNorm,
    CrossAttention,
    HAND_CONTACT_CHANNELS,
    HAND_DIM,
    HAND_PROXY_PARENTS,
    LOWER_ROTATION_JOINTS,
    NATIVE_DIM,
    PointPoolEncoder,
    RotarySelfAttention,
    SMPL22_PARENTS,
    TimestepEncoder,
    UPPER_POSITION_JOINTS,
    UPPER_ROTATION_JOINTS,
)


MODALITIES = ("root", "lower", "upper", "object", "hand")
GATED_MODALITIES = MODALITIES
WRIST_JOINTS = (20, 21)
# Two wrist positions, two wrist/object relative rotations, object linear and
# angular velocity, and the coarse left/right contact state.
INTERACTION_FEATURE_DIM = 6 + 12 + 3 + 3 + 2
LOWER_POSITION_JOINTS = tuple(LOWER_ROTATION_JOINTS)
UPPER_POSITION_REFINEMENT_JOINTS = tuple(UPPER_POSITION_JOINTS) + (22, 23)
CORRECTION_DIMS = {
    "root": 6,
    "lower": (len(LOWER_ROTATION_JOINTS) + len(LOWER_POSITION_JOINTS)) * 3,
    "upper": (len(UPPER_ROTATION_JOINTS) + len(UPPER_POSITION_REFINEMENT_JOINTS)) * 3,
    "object": 6,
    "hand": HAND_DIM,
}
BODY_POSITION_JOINTS = tuple(range(1, 22)) + (24, 25, 26, 27)


def _rotation_channels(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        channels.extend(range(99 + (joint - 1) * 6, 99 + joint * 6))
    return tuple(channels)


def _position_channels(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        channels.extend(range(18 + (joint - 1) * 3, 18 + joint * 3))
    return tuple(channels)


LOWER_ROTATION_CHANNELS = _rotation_channels(LOWER_ROTATION_JOINTS)
UPPER_ROTATION_CHANNELS = _rotation_channels(UPPER_ROTATION_JOINTS)
BODY_POSITION_CHANNELS = _position_channels(BODY_POSITION_JOINTS)


def _yaw_matrix(rotation: torch.Tensor) -> torch.Tensor:
    yaw = torch.atan2(rotation[..., 0, 2], rotation[..., 2, 2])
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        (
            torch.stack((c, z, s), dim=-1),
            torch.stack((z, o, z), dim=-1),
            torch.stack((-s, z, c), dim=-1),
        ),
        dim=-2,
    )


def _relative_axis_angle(base_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
    base = transforms.rotation_6d_to_matrix(base_6d)
    target = transforms.rotation_6d_to_matrix(target_6d)
    return transforms.matrix_to_axis_angle(base.transpose(-1, -2) @ target)


def _bounded_axis_angle(value: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    return value * (torch.pi / angle.clamp_min(torch.pi)).clamp_max(1.0)


def _compose_axis_angle(base_6d: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    base = transforms.rotation_6d_to_matrix(base_6d)
    rotation = base @ transforms.axis_angle_to_matrix(_bounded_axis_angle(delta))
    return transforms.matrix_to_rotation_6d(rotation)


def neutral_hand_rot6d_like(reference: torch.Tensor) -> torch.Tensor:
    """Return an identity rotation for each of the 30 SMPL-X hand joints."""
    if reference.shape[-1] != HAND_DIM:
        raise ValueError("hand reference must end in 180 channels")
    identity = torch.eye(3, device=reference.device, dtype=reference.dtype)
    identity_6d = transforms.matrix_to_rotation_6d(identity).reshape(
        *((1,) * reference.ndim), 6
    )
    return identity_6d.expand(*reference.shape[:-1], 30, 6).reshape_as(reference)


def blend_rotation_6d(
    base_6d: torch.Tensor, target_6d: torch.Tensor, weight: torch.Tensor,
) -> torch.Tensor:
    """Interpolate base to target on SO(3), avoiding invalid linear 6D blends."""
    if base_6d.shape != target_6d.shape or base_6d.shape[-1] != 6:
        raise ValueError("base and target rotations must be matching [...,6]")
    while weight.ndim < base_6d.ndim - 1:
        weight = weight.unsqueeze(-1)
    base = transforms.rotation_6d_to_matrix(base_6d)
    target = transforms.rotation_6d_to_matrix(target_6d)
    delta = transforms.matrix_to_axis_angle(base.transpose(-1, -2) @ target)
    rotation = base @ transforms.axis_angle_to_matrix(delta * weight.unsqueeze(-1))
    return transforms.matrix_to_rotation_6d(rotation)


class FullbodyBlock(nn.Module):
    def __init__(
        self, dim: int, heads: int, ff_dim: int, dropout: float,
        interaction_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.interaction_conditioning = bool(interaction_conditioning)
        self.adaln = nn.ModuleList(AdaLayerNorm(dim) for _ in MODALITIES)
        self.self_attention = RotarySelfAttention(dim, heads, dropout)
        if self.interaction_conditioning:
            self.interaction_human_norm = nn.LayerNorm(dim)
            self.interaction_object_norm = nn.LayerNorm(dim)
            self.object_to_human = nn.MultiheadAttention(
                dim, heads, dropout=dropout, batch_first=True
            )
            self.human_to_object = nn.MultiheadAttention(
                dim, heads, dropout=dropout, batch_first=True
            )
            # Keep a migrated checkpoint identity-preserving at initialization.
            self.interaction_scale = nn.Parameter(torch.zeros(()))
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attention = CrossAttention(dim, heads, dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time_condition, positions, token_valid, memory, memory_valid):
        batch, token_count, dim = x.shape
        modulated = torch.stack(
            [self.adaln[index](x[:, index::len(MODALITIES)],
                                time_condition[:, index::len(MODALITIES)])
             for index in range(len(MODALITIES))],
            dim=2,
        ).reshape(batch, token_count, dim)
        x = x + self.dropout(self.self_attention(modulated, positions, token_valid))
        if self.interaction_conditioning:
            frames = token_count // len(MODALITIES)
            frame_tokens = x.reshape(batch, frames, len(MODALITIES), dim)
            frame_valid = token_valid.reshape(batch, frames, len(MODALITIES))
            upper_index = MODALITIES.index("upper")
            object_index = MODALITIES.index("object")
            hand_index = MODALITIES.index("hand")
            human = frame_tokens[:, :, (upper_index, hand_index)]
            object_token = frame_tokens[:, :, object_index:object_index + 1]
            human_flat = self.interaction_human_norm(human).reshape(batch * frames, 2, dim)
            object_flat = self.interaction_object_norm(object_token).reshape(batch * frames, 1, dim)
            # The two directions couple arm/hand and object tokens per frame.
            human_update, _ = self.object_to_human(
                human_flat, object_flat, object_flat, need_weights=False
            )
            object_update, _ = self.human_to_object(
                object_flat, human_flat, human_flat, need_weights=False
            )
            scale = self.interaction_scale.tanh()
            human_mask = frame_valid[:, :, (upper_index, hand_index)]
            object_mask = frame_valid[:, :, object_index:object_index + 1]
            human = human + scale * human_update.reshape(batch, frames, 2, dim) * human_mask.unsqueeze(-1).to(x.dtype)
            object_token = object_token + scale * object_update.reshape(batch, frames, 1, dim) * object_mask.unsqueeze(-1).to(x.dtype)
            # Avoid in-place writes into a view participating in attention
            # backward; concatenate the updated modality slots instead.
            frame_tokens = torch.cat(
                tuple(
                    human[:, :, 0:1] if index == upper_index else
                    human[:, :, 1:2] if index == hand_index else
                    object_token if index == object_index else
                    frame_tokens[:, :, index:index + 1]
                    for index in range(len(MODALITIES))
                ), dim=2,
            )
            x = frame_tokens.reshape(batch, token_count, dim)
        x = x + self.dropout(self.cross_attention(self.cross_norm(x), memory, memory_valid))
        x = x + self.dropout(self.ff(self.ff_norm(x)))
        return x * token_valid.unsqueeze(-1).to(x.dtype)


class InterWeaveStage2Fullbody(nn.Module):
    """Five denoised correction tokens with quality-aware preservation gates."""

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        beta_dim: int = 16,
        preserve_prefix_frames: int = 2,
        interaction_conditioning: bool = False,
    ) -> None:
        super().__init__()
        if dim_model % num_heads:
            raise ValueError("dim_model must be divisible by num_heads")
        self.dim_model = int(dim_model)
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.interaction_conditioning = bool(interaction_conditioning)
        self.inputs = nn.ModuleDict({
            name: nn.Linear(CORRECTION_DIMS[name], dim_model) for name in MODALITIES
        })
        self.outputs = nn.ModuleDict({
            name: nn.Linear(dim_model, CORRECTION_DIMS[name]) for name in MODALITIES
        })
        self.gate_outputs = nn.ModuleDict({name: nn.Linear(dim_model, 1) for name in GATED_MODALITIES})
        for head in self.gate_outputs.values():
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -1.0)
        self.stage1_condition = nn.Linear(NATIVE_DIM, dim_model)
        if self.interaction_conditioning:
            self.interaction_condition = nn.Sequential(
                nn.LayerNorm(INTERACTION_FEATURE_DIM),
                nn.Linear(INTERACTION_FEATURE_DIM, dim_model),
                nn.SiLU(),
                nn.Linear(dim_model, dim_model),
            )
            # Preserve the old model exactly at initialization and let the
            # interaction branch grow under the contact/geometry objectives.
            nn.init.zeros_(self.interaction_condition[-1].weight)
            nn.init.zeros_(self.interaction_condition[-1].bias)
            self.interaction_modality_gate = nn.Parameter(torch.zeros(len(MODALITIES)))
        self.stage1_dynamics = nn.Sequential(
            nn.LayerNorm(NATIVE_DIM * 2),
            nn.Linear(NATIVE_DIM * 2, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, dim_model),
        )
        nn.init.zeros_(self.stage1_dynamics[-1].weight)
        nn.init.zeros_(self.stage1_dynamics[-1].bias)
        self.object_geometry = PointPoolEncoder(dim_model)
        self.scene_geometry = PointPoolEncoder(dim_model)
        self.shape_condition = nn.Linear(beta_dim, dim_model)
        self.null_object = nn.Parameter(torch.zeros(1, dim_model))
        self.null_scene = nn.Parameter(torch.zeros(1, dim_model))
        self.null_shape = nn.Parameter(torch.zeros(1, dim_model))
        self.modality_embedding = nn.Parameter(torch.zeros(len(MODALITIES), dim_model))
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.time_encoder = TimestepEncoder(dim_model)
        self.blocks = nn.ModuleList(
            FullbodyBlock(
                dim_model, num_heads, ff_dim, dropout,
                interaction_conditioning=self.interaction_conditioning,
            ) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(dim_model)
        self.contact_output = nn.Linear(dim_model * 2, len(HAND_CONTACT_CHANNELS))
        # Explicit target for the coarse-to-contact wrist displacement. Zero
        # initialization keeps old checkpoints behaviorally unchanged.
        self.contact_goal_output = nn.Linear(dim_model * 2, 6)
        nn.init.zeros_(self.contact_goal_output.weight)
        nn.init.zeros_(self.contact_goal_output.bias)

    @classmethod
    def clean_targets(
        cls, stage1_state: torch.Tensor, target_state: torch.Tensor, hand_rot6d: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if stage1_state.shape != target_state.shape or stage1_state.shape[-1] != NATIVE_DIM:
            raise ValueError("stage1_state and target_state must be matching [B,T,229]")
        if hand_rot6d.shape != (*target_state.shape[:2], HAND_DIM):
            raise ValueError("hand_rot6d must be [B,T,180]")
        batch_shape = target_state.shape[:2]
        lower_index = torch.as_tensor(LOWER_ROTATION_CHANNELS, device=target_state.device)
        upper_index = torch.as_tensor(UPPER_ROTATION_CHANNELS, device=target_state.device)
        root_delta = _relative_axis_angle(stage1_state[..., 3:9], target_state[..., 3:9])
        lower_delta = _relative_axis_angle(
            stage1_state.index_select(-1, lower_index).reshape(*batch_shape, -1, 6),
            target_state.index_select(-1, lower_index).reshape(*batch_shape, -1, 6),
        ).flatten(-2)
        upper_delta = _relative_axis_angle(
            stage1_state.index_select(-1, upper_index).reshape(*batch_shape, -1, 6),
            target_state.index_select(-1, upper_index).reshape(*batch_shape, -1, 6),
        ).flatten(-2)
        oracle = stage1_state.clone()
        oracle[..., 0:9] = target_state[..., 0:9]
        oracle = oracle.index_copy(-1, lower_index, target_state.index_select(-1, lower_index))
        oracle = oracle.index_copy(-1, upper_index, target_state.index_select(-1, upper_index))
        fk_local = cls._rebuild_body_positions(stage1_state, oracle).reshape(*batch_shape, 27, 3)
        target_local = target_state[..., 18:99].reshape(*batch_shape, 27, 3)
        lower_position_delta = (
            target_local[..., [joint - 1 for joint in LOWER_POSITION_JOINTS], :]
            - fk_local[..., [joint - 1 for joint in LOWER_POSITION_JOINTS], :]
        ).flatten(-2)
        upper_position_delta = (
            target_local[..., [joint - 1 for joint in UPPER_POSITION_REFINEMENT_JOINTS], :]
            - fk_local[..., [joint - 1 for joint in UPPER_POSITION_REFINEMENT_JOINTS], :]
        ).flatten(-2)
        object_delta = _relative_axis_angle(stage1_state[..., 12:18], target_state[..., 12:18])
        return {
            "root": torch.cat((target_state[..., 0:3] - stage1_state[..., 0:3], root_delta), dim=-1),
            "lower": torch.cat((lower_delta, lower_position_delta), dim=-1),
            "upper": torch.cat((upper_delta, upper_position_delta), dim=-1),
            "object": torch.cat((target_state[..., 9:12] - stage1_state[..., 9:12], object_delta), dim=-1),
            "hand": hand_rot6d,
        }

    @staticmethod
    def effective_corrections(
        prediction: Mapping[str, torch.Tensor], gate_logits: torch.Tensor,
        base_hand: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if gate_logits.shape != (*prediction["root"].shape[:2], len(GATED_MODALITIES)):
            raise ValueError("gate_logits must be [B,T,5]")
        gate = torch.sigmoid(gate_logits)
        result = {}
        for index, name in enumerate(GATED_MODALITIES[:-1]):
            result[name] = prediction[name] * gate[..., index:index + 1]
        if base_hand is None:
            base_hand = neutral_hand_rot6d_like(prediction["hand"])
        if base_hand.shape != prediction["hand"].shape:
            raise ValueError("base_hand must match predicted hand shape")
        result["hand"] = blend_rotation_6d(
            base_hand.reshape(*base_hand.shape[:2], 30, 6),
            prediction["hand"].reshape(*prediction["hand"].shape[:2], 30, 6),
            gate[..., GATED_MODALITIES.index("hand")],
        ).flatten(-2)
        result["gates"] = gate
        return result

    def _memory(self, stage1_state, valid_mask, object_points, scene_points, betas):
        batch = stage1_state.shape[0]
        device = stage1_state.device
        obj = self.object_geometry(object_points) if object_points is not None else self.null_object.expand(batch, -1)
        scene = self.scene_geometry(scene_points) if scene_points is not None else self.null_scene.expand(batch, -1)
        shape = self.shape_condition(betas) if betas is not None else self.null_shape.expand(batch, -1)
        velocity = torch.zeros_like(stage1_state)
        velocity[:, 1:] = stage1_state[:, 1:] - stage1_state[:, :-1]
        acceleration = torch.zeros_like(stage1_state)
        acceleration[:, 2:] = velocity[:, 2:] - velocity[:, 1:-1]
        dynamics = self.stage1_dynamics(torch.cat((velocity, acceleration), dim=-1))
        dynamics = dynamics * valid_mask.unsqueeze(-1).to(dynamics.dtype)
        memory = torch.cat((
            self.stage1_condition(stage1_state) + dynamics,
            obj[:, None], scene[:, None], shape[:, None],
        ), dim=1)
        extra_valid = torch.ones(batch, 3, device=device, dtype=torch.bool)
        return memory, torch.cat((valid_mask, extra_valid), dim=1)

    @classmethod
    def _interaction_features(cls, stage1_state: torch.Tensor) -> torch.Tensor:
        """Build frame-wise wrist/object features in the object coordinate frame."""
        wrist_positions = cls._joint_positions_world(stage1_state)[..., WRIST_JOINTS, :]
        wrist_rotations = cls._joint_rotations_world(stage1_state)[..., WRIST_JOINTS, :, :]
        object_rotation = transforms.rotation_6d_to_matrix(stage1_state[..., 12:18])
        object_inverse = object_rotation.transpose(-1, -2)
        object_translation = stage1_state[..., 9:12]
        relative_position = torch.einsum(
            "btij,bthj->bthi", object_inverse,
            wrist_positions - object_translation.unsqueeze(-2),
        )
        relative_rotation = object_inverse.unsqueeze(-3) @ wrist_rotations
        relative_rotation_6d = transforms.matrix_to_rotation_6d(relative_rotation)
        object_velocity = torch.zeros_like(object_translation)
        object_velocity[:, 1:] = object_translation[:, 1:] - object_translation[:, :-1]
        object_angular_velocity = torch.zeros_like(object_translation)
        if stage1_state.shape[1] > 1:
            relative_object_rotation = object_rotation[:, :-1].transpose(-1, -2) @ object_rotation[:, 1:]
            object_angular_velocity[:, 1:] = transforms.matrix_to_axis_angle(
                relative_object_rotation
            )
        coarse_contact = stage1_state[..., list(HAND_CONTACT_CHANNELS)]
        features = torch.cat(
            (
                relative_position.flatten(-2),
                relative_rotation_6d.flatten(-2),
                object_velocity,
                object_angular_velocity,
                coarse_contact,
            ),
            dim=-1,
        )
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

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
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if stage1_state.ndim != 3 or stage1_state.shape[-1] != NATIVE_DIM:
            raise ValueError("stage1_state must be [B,T,229]")
        batch, frames = stage1_state.shape[:2]
        values = {
            "root": noisy_root, "lower": noisy_lower, "upper": noisy_upper,
            "object": noisy_object, "hand": noisy_hand,
        }
        for name in MODALITIES:
            expected = (batch, frames, CORRECTION_DIMS[name])
            if values[name].shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
            if name not in timesteps:
                raise ValueError(f"missing timestep for {name}")
        if valid_mask is None:
            valid_mask = torch.ones(batch, frames, device=stage1_state.device, dtype=torch.bool)
        else:
            valid_mask = valid_mask.to(device=stage1_state.device, dtype=torch.bool)
        tokens = torch.stack(
            tuple(self.inputs[name](values[name]) for name in MODALITIES), dim=2
        )
        if self.interaction_conditioning:
            interaction = self.interaction_condition(self._interaction_features(stage1_state))
            interaction = interaction * valid_mask.unsqueeze(-1).to(interaction.dtype)
            modality_gate = torch.sigmoid(self.interaction_modality_gate).reshape(1, 1, -1, 1)
            tokens = tokens + interaction.unsqueeze(2) * modality_gate
        tokens = (tokens + self.modality_embedding[None, None]).reshape(
            batch, frames * len(MODALITIES), self.dim_model
        )
        expanded_times = []
        for name in MODALITIES:
            value = timesteps[name]
            if value.shape == (batch,):
                value = value[:, None].expand(batch, frames)
            if value.shape != (batch, frames):
                raise ValueError("timestep must be [B] or [B,T]")
            expanded_times.append(value)
        time_condition = self.time_encoder(
            torch.stack(expanded_times, dim=2).reshape(batch, frames * len(MODALITIES))
        )
        positions = torch.arange(frames, device=stage1_state.device).repeat_interleave(len(MODALITIES))
        token_valid = valid_mask.repeat_interleave(len(MODALITIES), dim=1)
        memory, memory_valid = self._memory(stage1_state, valid_mask, object_points, scene_points, betas)
        for block in self.blocks:
            tokens = block(tokens, time_condition, positions, token_valid, memory, memory_valid)
        hidden = self.final_norm(tokens).reshape(batch, frames, len(MODALITIES), self.dim_model)
        result = {
            f"pred_{name}_x0": self.outputs[name](hidden[:, :, index])
            for index, name in enumerate(MODALITIES)
        }
        result["gate_logits"] = torch.cat(
            tuple(self.gate_outputs[name](hidden[:, :, MODALITIES.index(name)])
                  for name in GATED_MODALITIES), dim=-1
        )
        interaction_hidden = torch.cat(
            (hidden[:, :, MODALITIES.index("upper")], hidden[:, :, MODALITIES.index("hand")]),
            dim=-1,
        )
        result["contact_logits"] = self.contact_output(interaction_hidden)
        result["contact_goal_delta"] = self.contact_goal_output(interaction_hidden).reshape(
            batch, frames, 2, 3
        )
        return result

    def _sample_ddim_impl(
        self, diffusion, stage1_state: torch.Tensor, sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        batch, frames = stage1_state.shape[:2]
        shapes = {name: (batch, frames, CORRECTION_DIMS[name]) for name in MODALITIES}
        if initial_noise is None:
            samples = {name: torch.randn(shape, device=stage1_state.device, dtype=stage1_state.dtype)
                       for name, shape in shapes.items()}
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
            previous_value = schedule[index + 1] if index + 1 < len(schedule) else timestep_value.new_tensor(-1)
            timestep = timestep_value.expand(batch)
            previous = previous_value.expand(batch)
            prediction = self(
                *(samples[name] for name in MODALITIES), stage1_state,
                {name: timestep for name in MODALITIES}, valid_mask=valid_mask,
                object_points=object_points, scene_points=scene_points, betas=betas,
            )
            for name in MODALITIES:
                samples[name] = diffusion.ddim_step(
                    name, samples[name], prediction[f"pred_{name}_x0"], timestep, previous
                )
        if prediction is None:
            raise RuntimeError("DDIM schedule is empty")
        return {**prediction, **{f"pred_{name}_x0": value for name, value in samples.items()}}

    def sample_ddim(
        self, diffusion, stage1_state: torch.Tensor, sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self._sample_ddim_impl(
                diffusion, stage1_state, sampling_steps, valid_mask,
                object_points, scene_points, betas, initial_noise,
            )

    def sample_ddim_grad(
        self, diffusion, stage1_state: torch.Tensor, sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        return self._sample_ddim_impl(
            diffusion, stage1_state, sampling_steps, valid_mask,
            object_points, scene_points, betas, initial_noise,
        )

    @staticmethod
    def _joint_positions_world(state: torch.Tensor) -> torch.Tensor:
        root = state[..., 0:3]
        yaw = _yaw_matrix(transforms.rotation_6d_to_matrix(state[..., 3:9]))
        local = state[..., 18:99].reshape(*state.shape[:-1], 27, 3)
        return torch.cat(
            (root.unsqueeze(-2), torch.einsum("...ij,...kj->...ki", yaw, local) + root.unsqueeze(-2)), dim=-2
        )

    @staticmethod
    def _joint_rotations_world(state: torch.Tensor) -> torch.Tensor:
        root = transforms.rotation_6d_to_matrix(state[..., 3:9])
        local = transforms.rotation_6d_to_matrix(state[..., 99:225].reshape(*state.shape[:-1], 21, 6))
        world = [root]
        for joint in range(1, 22):
            world.append(world[SMPL22_PARENTS[joint]] @ local[..., joint - 1, :, :])
        return torch.stack(world, dim=-3)

    @classmethod
    def _rebuild_body_positions(cls, base_state: torch.Tensor, refined_state: torch.Tensor) -> torch.Tensor:
        base_world = cls._joint_positions_world(base_state)
        base_rotation = cls._joint_rotations_world(base_state)
        refined_rotation = cls._joint_rotations_world(refined_state)
        refined_world = [base_world[..., joint, :] for joint in range(28)]
        for joint in BODY_POSITION_JOINTS:
            parent = HAND_PROXY_PARENTS[joint] if joint in HAND_PROXY_PARENTS else SMPL22_PARENTS[joint]
            offset_world = base_world[..., joint, :] - base_world[..., parent, :]
            offset_parent = torch.einsum(
                "...ij,...j->...i", base_rotation[..., parent, :, :].transpose(-1, -2), offset_world
            )
            refined_world[joint] = refined_world[parent] + torch.einsum(
                "...ij,...j->...i", refined_rotation[..., parent, :, :], offset_parent
            )
        selected = torch.stack([refined_world[joint] for joint in BODY_POSITION_JOINTS], dim=-2)
        root = refined_state[..., 0:3]
        yaw_inverse = _yaw_matrix(
            transforms.rotation_6d_to_matrix(refined_state[..., 3:9])
        ).transpose(-1, -2)
        selected_local = torch.einsum(
            "...ij,...kj->...ki", yaw_inverse, selected - root.unsqueeze(-2)
        )
        local = base_state[..., 18:99].reshape(*base_state.shape[:-1], 27, 3).clone()
        joint_index = torch.as_tensor(BODY_POSITION_JOINTS, device=base_state.device)
        return local.index_copy(-2, joint_index - 1, selected_local).flatten(-2)

    def assemble_prediction(
        self, stage1_state: torch.Tensor, prediction: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None, base_hand: Optional[torch.Tensor] = None,
        object_rest_points: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        contact_projection_strength: float = 0.0,
        contact_projection_max_distance: float = 0.08,
        contact_projection_offset: float = 0.012,
        contact_projection_threshold: float = 0.45,
        contact_goal_delta: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch, frames = stage1_state.shape[:2]
        if valid_mask is None:
            valid_mask = torch.ones(batch, frames, device=stage1_state.device, dtype=torch.bool)
        frame = torch.arange(frames, device=stage1_state.device)[None]
        writable = valid_mask.bool() & (frame >= self.preserve_prefix_frames)
        lengths = valid_mask.long().sum(dim=1)
        object_writable = writable & (frame < lengths[:, None] - 1)
        metric = {name: prediction[f"pred_{name}_x0"] for name in MODALITIES}
        if base_hand is None:
            base_hand = neutral_hand_rot6d_like(metric["hand"])
        effective = self.effective_corrections(
            metric, prediction["gate_logits"], base_hand=base_hand
        )
        root_translation = stage1_state[..., 0:3] + effective["root"][..., :3]
        root_rotation = _compose_axis_angle(stage1_state[..., 3:9], effective["root"][..., 3:6])
        root_translation = torch.where(
            writable.unsqueeze(-1), root_translation, stage1_state[..., 0:3]
        )
        root_rotation = torch.where(
            writable.unsqueeze(-1), root_rotation, stage1_state[..., 3:9]
        )
        body_rotations = stage1_state[..., 99:225].reshape(batch, frames, 21, 6)
        for name, joints, channels in (
            ("lower", LOWER_ROTATION_JOINTS, LOWER_ROTATION_CHANNELS),
            ("upper", UPPER_ROTATION_JOINTS, UPPER_ROTATION_CHANNELS),
        ):
            index = torch.as_tensor(channels, device=stage1_state.device)
            base = stage1_state.index_select(-1, index).reshape(batch, frames, len(joints), 6)
            rotation_dim = len(joints) * 3
            delta = effective[name][..., :rotation_dim].reshape(batch, frames, len(joints), 3)
            refined = _compose_axis_angle(base, delta).flatten(-2)
            selected = torch.where(writable.unsqueeze(-1), refined, base.flatten(-2))
            joint_index = torch.as_tensor(joints, device=stage1_state.device) - 1
            body_rotations = body_rotations.index_copy(
                -2, joint_index, selected.reshape(batch, frames, len(joints), 6)
            )

        kinematic_state = torch.cat(
            (
                root_translation,
                root_rotation,
                stage1_state[..., 9:99],
                body_rotations.flatten(-2),
                stage1_state[..., 225:229],
            ),
            dim=-1,
        )
        rebuilt = self._rebuild_body_positions(stage1_state, kinematic_state).reshape(
            batch, frames, 27, 3
        )
        for name, rotation_joints, position_joints in (
            ("lower", LOWER_ROTATION_JOINTS, LOWER_POSITION_JOINTS),
            ("upper", UPPER_ROTATION_JOINTS, UPPER_POSITION_REFINEMENT_JOINTS),
        ):
            position_index = torch.as_tensor(position_joints, device=stage1_state.device) - 1
            residual = effective[name][..., len(rotation_joints) * 3:].reshape(
                batch, frames, len(position_joints), 3
            )
            rebuilt = rebuilt.index_copy(
                -2, position_index, rebuilt.index_select(-2, position_index) + residual
            )
        body_positions = torch.where(
            writable.unsqueeze(-1), rebuilt.flatten(-2), stage1_state[..., 18:99]
        )
        object_translation = stage1_state[..., 9:12] + effective["object"][..., :3]
        object_rotation = _compose_axis_angle(stage1_state[..., 12:18], effective["object"][..., 3:6])
        object_translation = torch.where(
            object_writable.unsqueeze(-1), object_translation, stage1_state[..., 9:12]
        )
        object_rotation = torch.where(
            object_writable.unsqueeze(-1), object_rotation, stage1_state[..., 12:18]
        )
        contact = torch.tanh(prediction["contact_logits"])
        contact = torch.where(
            writable.unsqueeze(-1), contact, stage1_state[..., list(HAND_CONTACT_CHANNELS)]
        )
        contact_channels = stage1_state[..., 225:229]
        contact_index = torch.as_tensor(
            [channel - 225 for channel in HAND_CONTACT_CHANNELS], device=stage1_state.device
        )
        contact_channels = contact_channels.index_copy(-1, contact_index, contact)
        output = torch.cat(
            (
                root_translation,
                root_rotation,
                object_translation,
                object_rotation,
                body_positions,
                body_rotations.flatten(-2),
                contact_channels,
            ),
            dim=-1,
        )
        projection_distance = None
        projection_gate = None
        if contact_projection_strength > 0.0 and object_rest_points is not None:
            # Use the learned contact score first and a small coarse fallback
            # so old checkpoints remain useful before retraining a goal head.
            learned_score = torch.tanh(prediction["contact_logits"]).clamp_min(0.0)
            coarse_score = ((stage1_state[..., list(HAND_CONTACT_CHANNELS)] + 1.0) * 0.5).clamp(0.0, 1.0)
            contact_score = torch.maximum(learned_score, coarse_score * 0.35)
            wrists = self._joint_positions_world(output)[..., WRIST_JOINTS, :]
            projected, projection_distance, projection_gate = project_wrists_to_object(
                wrists, output, object_rest_points, contact_score,
                valid_mask=writable, object_mask=object_mask,
                strength=contact_projection_strength,
                max_distance=contact_projection_max_distance,
                surface_offset=contact_projection_offset,
                threshold=contact_projection_threshold,
                goal_delta=contact_goal_delta,
            )
            root = output[..., 0:3]
            yaw_inverse = _yaw_matrix(
                transforms.rotation_6d_to_matrix(output[..., 3:9])
            ).transpose(-1, -2)
            projected_local = torch.einsum(
                "...ij,...kj->...ki", yaw_inverse,
                projected - root.unsqueeze(-2),
            )
            local_positions = body_positions.reshape(batch, frames, 27, 3).clone()
            wrist_index = torch.as_tensor(
                [joint - 1 for joint in WRIST_JOINTS], device=stage1_state.device
            )
            local_positions = local_positions.index_copy(-2, wrist_index, projected_local)
            body_positions = local_positions.flatten(-2)
            output = torch.cat((output[..., :18], body_positions, output[..., 99:]), dim=-1)
        predicted_hand = torch.where(writable.unsqueeze(-1), effective["hand"], base_hand)
        result = {
            "refined_state": output, "hand_rot6d": predicted_hand,
            "effective_corrections": effective, **dict(prediction),
        }
        if projection_distance is not None:
            result["contact_projection_distance"] = projection_distance
            result["contact_projection_gate"] = projection_gate
        return result
