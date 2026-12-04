"""LIGHT-style conditional diffusion denoiser for InterWeave Stage-2.

The model keeps the Stage-1 root/lower body as an immutable condition and
denoises three independently noised modalities: upper-body local rotations,
object SE(3), and articulated SMPL-X hands.  It predicts clean (x0) states,
not a one-shot residual.  Tokens are interleaved per frame, as in LIGHT, and
each modality owns its timestep embedding and adaptive layer normalisation.

This is a clean-room integration informed by the MIT-licensed LIGHT decoder
in ../../LIGHT/model/rope_decoder.py; it intentionally does not import LIGHT's
dataset or diffusion-forcing training stack.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms


NATIVE_DIM = 229
HAND_JOINTS = 30
HAND_DIM = HAND_JOINTS * 6
NUM_MODALITIES = 4
MODALITIES = ("anchor", "upper", "object", "hand")

LOWER_ROTATION_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)
UPPER_ROTATION_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
UPPER_POSITION_JOINTS = (
    3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27
)
SMPL22_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
HAND_PROXY_PARENTS = {24: 20, 25: 20, 26: 21, 27: 21}


def _rotation_channels(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        if not 1 <= joint <= 21:
            raise ValueError("native229 non-root rotation joints must be in [1,21]")
        channels.extend(range(99 + (joint - 1) * 6, 99 + joint * 6))
    return tuple(channels)


def _position_channels(joints: Sequence[int]) -> Tuple[int, ...]:
    channels = []
    for joint in joints:
        if not 1 <= joint <= 27:
            raise ValueError("native229 position joints must be in [1,27]")
        channels.extend(range(18 + (joint - 1) * 3, 18 + joint * 3))
    return tuple(channels)


LOWER_ROTATION_CHANNELS = _rotation_channels(LOWER_ROTATION_JOINTS)
UPPER_ROTATION_CHANNELS = _rotation_channels(UPPER_ROTATION_JOINTS)
UPPER_POSITION_CHANNELS = _position_channels(UPPER_POSITION_JOINTS)
ANCHOR_CHANNELS = tuple(range(9)) + LOWER_ROTATION_CHANNELS
OBJECT_CHANNELS = tuple(range(9, 18))
HAND_CONTACT_CHANNELS = (225, 226)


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


def _timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal timestep embedding supporting [B] or [B,T] inputs."""
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = timesteps.float().unsqueeze(-1) * frequencies
    embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimestepEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(_timestep_embedding(timesteps, self.dim))


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


def _apply_rope(value: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply temporal RoPE to [B,H,L,D], sharing time across modalities."""
    half = value.shape[-1] // 2
    frequencies = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=value.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = positions.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    cos = torch.cos(angles).to(value.dtype)[None, None]
    sin = torch.sin(angles).to(value.dtype)[None, None]
    first, second = value[..., :half], value[..., half : 2 * half]
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    if value.shape[-1] > 2 * half:
        rotated = torch.cat((rotated, value[..., 2 * half :]), dim=-1)
    return rotated


class RotarySelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), positions)
        k = _apply_rope(k.transpose(1, 2), positions)
        v = v.transpose(1, 2)
        allowed = valid[:, None, None, :]
        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)
        attended = torch.matmul(probabilities, v)
        output = attended.transpose(1, 2).reshape(batch, tokens, dim)
        return self.out(output) * valid.unsqueeze(-1).to(output.dtype)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, memory_valid: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        mem_tokens = memory.shape[1]
        q = self.q(x).reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(memory).reshape(batch, mem_tokens, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(memory).reshape(batch, mem_tokens, self.heads, self.head_dim).transpose(1, 2)
        allowed = memory_valid[:, None, None, :]
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)
        attended = torch.matmul(probabilities, v)
        return self.out(attended.transpose(1, 2).reshape(batch, tokens, dim))


class MultimodalBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.adaln = nn.ModuleList(AdaLayerNorm(dim) for _ in range(NUM_MODALITIES))
        self.self_attention = RotarySelfAttention(dim, heads, dropout)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attention = CrossAttention(dim, heads, dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim)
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
        batch, token_count, dim = x.shape
        modulated = torch.stack(
            [self.adaln[i](x[:, i::NUM_MODALITIES], time_condition[:, i::NUM_MODALITIES])
             for i in range(NUM_MODALITIES)],
            dim=2,
        ).reshape(batch, token_count, dim)
        x = x + self.dropout(self.self_attention(modulated, positions, token_valid))
        x = x + self.dropout(self.cross_attention(self.cross_norm(x), memory, memory_valid))
        x = x + self.dropout(self.ff(self.ff_norm(x)))
        return x * token_valid.unsqueeze(-1).to(x.dtype)


class PointPoolEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.point = nn.Sequential(nn.Linear(3, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.out = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] == 0:
            raise ValueError("point condition must be non-empty [B,P,3]")
        encoded = self.point(points)
        return self.out(torch.cat((encoded.mean(dim=1), encoded.amax(dim=1)), dim=-1))


class InterWeaveStage2LIGHT(nn.Module):
    """Four-token-per-frame conditional x0 denoiser."""

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        beta_dim: int = 16,
        preserve_prefix_frames: int = 2,
    ) -> None:
        super().__init__()
        if dim_model % num_heads:
            raise ValueError("dim_model must be divisible by num_heads")
        self.dim_model = int(dim_model)
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.register_buffer("anchor_channels", torch.tensor(ANCHOR_CHANNELS), persistent=False)
        self.register_buffer("upper_channels", torch.tensor(UPPER_ROTATION_CHANNELS), persistent=False)

        self.anchor_input = nn.Linear(len(ANCHOR_CHANNELS), dim_model)
        self.upper_input = nn.Linear(len(UPPER_ROTATION_CHANNELS), dim_model)
        self.object_input = nn.Linear(9, dim_model)
        self.hand_input = nn.Linear(HAND_DIM, dim_model)
        self.stage1_condition = nn.Linear(NATIVE_DIM, dim_model)
        self.object_geometry = PointPoolEncoder(dim_model)
        self.scene_geometry = PointPoolEncoder(dim_model)
        self.shape_condition = nn.Linear(beta_dim, dim_model)
        self.null_object = nn.Parameter(torch.zeros(1, dim_model))
        self.null_scene = nn.Parameter(torch.zeros(1, dim_model))
        self.null_shape = nn.Parameter(torch.zeros(1, dim_model))
        self.modality_embedding = nn.Parameter(torch.zeros(NUM_MODALITIES, dim_model))
        nn.init.normal_(self.modality_embedding, std=0.02)

        self.time_encoder = TimestepEncoder(dim_model)
        self.blocks = nn.ModuleList(
            MultimodalBlock(dim_model, num_heads, ff_dim, dropout) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(dim_model)
        self.upper_output = nn.Linear(dim_model, len(UPPER_ROTATION_CHANNELS))
        self.object_output = nn.Linear(dim_model, 9)
        self.hand_output = nn.Linear(dim_model, HAND_DIM)
        self.contact_output = nn.Linear(dim_model * 2, len(HAND_CONTACT_CHANNELS))

    @staticmethod
    def clean_targets(target_state: torch.Tensor, hand_rot6d: torch.Tensor) -> Dict[str, torch.Tensor]:
        if target_state.ndim != 3 or target_state.shape[-1] != NATIVE_DIM:
            raise ValueError("target_state must be [B,T,229]")
        if hand_rot6d.shape != (*target_state.shape[:2], HAND_DIM):
            raise ValueError("hand_rot6d must be [B,T,180]")
        index = torch.tensor(UPPER_ROTATION_CHANNELS, device=target_state.device)
        return {
            "upper": target_state.index_select(-1, index),
            "object": target_state[..., 9:18],
            "hand": hand_rot6d,
        }

    @staticmethod
    def _expand_timestep(value: torch.Tensor, batch: int, frames: int) -> torch.Tensor:
        if value.shape == (batch,):
            return value[:, None].expand(batch, frames)
        if value.shape == (batch, frames):
            return value
        raise ValueError(f"timestep must be [B] or [B,T], got {tuple(value.shape)}")

    def _memory(
        self,
        stage1_state: torch.Tensor,
        valid_mask: torch.Tensor,
        object_points: Optional[torch.Tensor],
        scene_points: Optional[torch.Tensor],
        betas: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = stage1_state.shape[0]
        device = stage1_state.device
        obj = self.object_geometry(object_points) if object_points is not None else self.null_object.expand(batch, -1)
        scene = self.scene_geometry(scene_points) if scene_points is not None else self.null_scene.expand(batch, -1)
        shape = self.shape_condition(betas) if betas is not None else self.null_shape.expand(batch, -1)
        memory = torch.cat(
            (self.stage1_condition(stage1_state), obj[:, None], scene[:, None], shape[:, None]), dim=1
        )
        extra_valid = torch.ones(batch, 3, device=device, dtype=torch.bool)
        return memory, torch.cat((valid_mask, extra_valid), dim=1)

    def forward(
        self,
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
        expected = {
            "upper": (batch, frames, len(UPPER_ROTATION_CHANNELS)),
            "object": (batch, frames, 9),
            "hand": (batch, frames, HAND_DIM),
        }
        values = {"upper": noisy_upper, "object": noisy_object, "hand": noisy_hand}
        for name, shape in expected.items():
            if values[name].shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(values[name].shape)}")
            if name not in timesteps:
                raise ValueError(f"missing independent timestep for {name}")
        if valid_mask is None:
            valid_mask = torch.ones(batch, frames, device=stage1_state.device, dtype=torch.bool)
        else:
            valid_mask = valid_mask.to(device=stage1_state.device, dtype=torch.bool)
            if valid_mask.shape != (batch, frames):
                raise ValueError("valid_mask must be [B,T]")

        tokens = torch.stack(
            (
                self.anchor_input(stage1_state.index_select(-1, self.anchor_channels)),
                self.upper_input(noisy_upper),
                self.object_input(noisy_object),
                self.hand_input(noisy_hand),
            ),
            dim=2,
        )
        tokens = tokens + self.modality_embedding[None, None]
        tokens = tokens.reshape(batch, frames * NUM_MODALITIES, self.dim_model)
        expanded_times = [torch.zeros(batch, frames, device=stage1_state.device, dtype=torch.long)]
        expanded_times.extend(
            self._expand_timestep(timesteps[name], batch, frames) for name in ("upper", "object", "hand")
        )
        time_condition = torch.stack(expanded_times, dim=2).reshape(batch, frames * NUM_MODALITIES)
        time_condition = self.time_encoder(time_condition)
        positions = torch.arange(frames, device=stage1_state.device).repeat_interleave(NUM_MODALITIES)
        token_valid = valid_mask.repeat_interleave(NUM_MODALITIES, dim=1)
        memory, memory_valid = self._memory(stage1_state, valid_mask, object_points, scene_points, betas)
        for block in self.blocks:
            tokens = block(tokens, time_condition, positions, token_valid, memory, memory_valid)
        tokens = self.final_norm(tokens).reshape(batch, frames, NUM_MODALITIES, self.dim_model)
        upper_hidden, object_hidden, hand_hidden = tokens[:, :, 1], tokens[:, :, 2], tokens[:, :, 3]
        return {
            "pred_upper_x0": self.upper_output(upper_hidden),
            "pred_object_x0": self.object_output(object_hidden),
            "pred_hand_x0": self.hand_output(hand_hidden),
            "contact_logits": self.contact_output(torch.cat((upper_hidden, hand_hidden), dim=-1)),
        }

    @torch.no_grad()
    def sample_ddim(
        self,
        diffusion: nn.Module,
        stage1_state: torch.Tensor,
        sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run a complete shared-schedule deterministic DDIM chain."""
        batch, frames = stage1_state.shape[:2]
        shapes = {
            "upper": (batch, frames, len(UPPER_ROTATION_CHANNELS)),
            "object": (batch, frames, 9),
            "hand": (batch, frames, HAND_DIM),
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
                samples[name] = value.to(
                    device=stage1_state.device, dtype=stage1_state.dtype
                ).clone()
        schedule = diffusion.ddim_schedule(sampling_steps).to(stage1_state.device)
        prediction = None
        for index, timestep_value in enumerate(schedule):
            previous_value = (
                schedule[index + 1]
                if index + 1 < schedule.numel()
                else timestep_value.new_tensor(-1)
            )
            timestep = timestep_value.expand(batch)
            previous = previous_value.expand(batch)
            levels = {name: timestep for name in samples}
            prediction = self(
                samples["upper"],
                samples["object"],
                samples["hand"],
                stage1_state,
                levels,
                valid_mask=valid_mask,
                object_points=object_points,
                scene_points=scene_points,
                betas=betas,
            )
            for name in samples:
                samples[name] = diffusion.ddim_step(
                    samples[name], prediction[f"pred_{name}_x0"], timestep, previous
                )
        if prediction is None:
            raise RuntimeError("DDIM schedule is empty")
        return {
            **prediction,
            **{f"pred_{name}_x0": value for name, value in samples.items()},
        }

    @staticmethod
    def _joint_positions_world(state: torch.Tensor) -> torch.Tensor:
        root = state[..., 0:3]
        yaw = _yaw_matrix(transforms.rotation_6d_to_matrix(state[..., 3:9]))
        local = state[..., 18:99].reshape(*state.shape[:-1], 27, 3)
        return torch.cat((root.unsqueeze(-2), torch.einsum("...ij,...kj->...ki", yaw, local) + root.unsqueeze(-2)), dim=-2)

    @staticmethod
    def _joint_rotations_world(state: torch.Tensor) -> torch.Tensor:
        root = transforms.rotation_6d_to_matrix(state[..., 3:9])
        local = transforms.rotation_6d_to_matrix(state[..., 99:225].reshape(*state.shape[:-1], 21, 6))
        world = [root]
        for joint in range(1, 22):
            world.append(world[SMPL22_PARENTS[joint]] @ local[..., joint - 1, :, :])
        return torch.stack(world, dim=-3)

    @classmethod
    def _rebuild_upper_positions(cls, base_state: torch.Tensor, refined_state: torch.Tensor) -> torch.Tensor:
        base_world = cls._joint_positions_world(base_state)
        base_rotation = cls._joint_rotations_world(base_state)
        refined_rotation = cls._joint_rotations_world(refined_state)
        refined_world = [base_world[..., joint, :] for joint in range(28)]
        for joint in UPPER_POSITION_JOINTS:
            parent = (HAND_PROXY_PARENTS[joint] if joint in HAND_PROXY_PARENTS else SMPL22_PARENTS[joint])
            offset_world = base_world[..., joint, :] - base_world[..., parent, :]
            offset_parent = torch.einsum("...ij,...j->...i", base_rotation[..., parent, :, :].transpose(-1, -2), offset_world)
            refined_offset = torch.einsum("...ij,...j->...i", refined_rotation[..., parent, :, :], offset_parent)
            refined_world[joint] = refined_world[parent] + refined_offset
        selected = torch.stack([refined_world[j] for j in UPPER_POSITION_JOINTS], dim=-2)
        root = base_state[..., 0:3]
        yaw_inv = _yaw_matrix(transforms.rotation_6d_to_matrix(base_state[..., 3:9])).transpose(-1, -2)
        return torch.einsum("...ij,...kj->...ki", yaw_inv, selected - root.unsqueeze(-2)).flatten(-2)

    def assemble_prediction(
        self,
        stage1_state: torch.Tensor,
        prediction: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        base_hand: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Insert x0 predictions while exactly preserving root/lower/prefix/padding."""
        batch, frames = stage1_state.shape[:2]
        if valid_mask is None:
            valid_mask = torch.ones(batch, frames, device=stage1_state.device, dtype=torch.bool)
        frame = torch.arange(frames, device=stage1_state.device)[None]
        writable = valid_mask & (frame >= self.preserve_prefix_frames)
        lengths = valid_mask.long().sum(dim=1)
        object_writable = writable & (frame < lengths[:, None] - 1)
        refined = stage1_state.clone()
        upper_index = self.upper_channels.to(stage1_state.device)
        old_upper = refined.index_select(-1, upper_index)
        upper = torch.where(writable.unsqueeze(-1), prediction["pred_upper_x0"], old_upper)
        refined = refined.index_copy(-1, upper_index, upper)
        position_index = torch.as_tensor(UPPER_POSITION_CHANNELS, device=stage1_state.device)
        position_values = torch.where(
            writable.unsqueeze(-1), self._rebuild_upper_positions(stage1_state, refined),
            stage1_state.index_select(-1, position_index),
        )
        refined = refined.index_copy(-1, position_index, position_values)
        object_index = torch.arange(9, 18, device=stage1_state.device)
        object_values = torch.where(
            object_writable.unsqueeze(-1), prediction["pred_object_x0"],
            stage1_state.index_select(-1, object_index),
        )
        refined = refined.index_copy(-1, object_index, object_values)
        contact_index = torch.as_tensor(HAND_CONTACT_CHANNELS, device=stage1_state.device)
        contact_values = torch.where(
            writable.unsqueeze(-1), torch.tanh(prediction["contact_logits"]),
            stage1_state.index_select(-1, contact_index),
        )
        refined = refined.index_copy(-1, contact_index, contact_values)
        predicted_hand = prediction["pred_hand_x0"]
        if base_hand is not None:
            predicted_hand = torch.where(writable.unsqueeze(-1), predicted_hand, base_hand)
        return {"refined_state": refined, "hand_rot6d": predicted_hand, **dict(prediction)}
