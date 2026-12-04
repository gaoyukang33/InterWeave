"""KIMODO-style global-to-local Stage-1 denoiser for HOSI generation.

This module deliberately keeps the public 232D CoarseStage interface so the
existing dataset, diffusion sampler, temporal voxel queries, and long-sequence
generation code continue to work. Inside the model the state is converted to
the 229D representation used by the two-stage denoiser:

    global 18D = human root SE(3) + rigid-object SE(3)
    local 211D = 27 yaw-local joints + 21 local rotations + 4 contacts

The first version (M3) feeds the same CoarseStage fixed/temporal voxel tokens to
both stages. A later M4 sampler can pass prediction-centred local voxels through
``local_occ_list`` and ``local_occ_pos`` without changing the denoiser.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms

from models.coarse_diffusion import Unet


LEGACY_DIM = 232
INTERNAL_DIM = 229
GLOBAL_DIM = 18
LOCAL_DIM = 211
BRIDGE_DIM = 14

# SMPL/SMPL-X body kinematic tree for joints 0..21.
SMPL22_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def _rotation_yaw(rotation: torch.Tensor) -> torch.Tensor:
    """Return Y-up yaw from rotation matrices [..., 3, 3]."""
    return torch.atan2(rotation[..., 0, 2], rotation[..., 2, 2])


def _yaw_matrix(yaw: torch.Tensor) -> torch.Tensor:
    """Build Y-up yaw matrices from angles [...]."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    zeros = torch.zeros_like(c)
    ones = torch.ones_like(c)
    row0 = torch.stack((c, zeros, s), dim=-1)
    row1 = torch.stack((zeros, ones, zeros), dim=-1)
    row2 = torch.stack((-s, zeros, c), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class HOSIStateAdapter(nn.Module):
    """Invertible adapter between CoarseStage 232D and structured HOSI 229D.

    Clean legacy layout:
      joints84 | global_body_rot6d132 | object_translation3 |
      object_rotation_matrix9 | contacts4

    Internal layout:
      root_translation3 | root_rotation6d6 | object_translation3 |
      object_rotation6d6 | yaw-local_nonroot_positions81 |
      parent-local_nonroot_rotations126 | signed_contacts4
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("parents", torch.tensor(SMPL22_PARENTS, dtype=torch.long), persistent=False)

    def _global_to_parent_local(self, global_rot: torch.Tensor) -> torch.Tensor:
        local = [global_rot[..., 0, :, :]]
        for joint in range(1, 22):
            parent = int(self.parents[joint])
            local.append(global_rot[..., parent, :, :].transpose(-1, -2) @ global_rot[..., joint, :, :])
        return torch.stack(local, dim=-3)

    def _parent_local_to_global(self, local_rot: torch.Tensor) -> torch.Tensor:
        global_rot = [local_rot[..., 0, :, :]]
        for joint in range(1, 22):
            parent = int(self.parents[joint])
            global_rot.append(global_rot[parent] @ local_rot[..., joint, :, :])
        return torch.stack(global_rot, dim=-3)

    def legacy_to_internal(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != LEGACY_DIM:
            raise ValueError(f"Expected legacy state dim {LEGACY_DIM}, got {state.shape[-1]}")

        joints = state[..., :84].reshape(*state.shape[:-1], 28, 3)
        global_rot6d = state[..., 84:216].reshape(*state.shape[:-1], 22, 6)
        global_rot = transforms.rotation_6d_to_matrix(global_rot6d)

        root_pos = joints[..., 0, :]
        root_rot = global_rot[..., 0, :, :]
        root_rot6d = transforms.matrix_to_rotation_6d(root_rot)
        yaw_rot = _yaw_matrix(_rotation_yaw(root_rot))

        nonroot_offset = joints[..., 1:, :] - root_pos.unsqueeze(-2)
        nonroot_local = torch.einsum("...ij,...kj->...ki", yaw_rot.transpose(-1, -2), nonroot_offset)

        parent_local = self._global_to_parent_local(global_rot)
        parent_local6d = transforms.matrix_to_rotation_6d(parent_local[..., 1:, :, :])

        object_translation = state[..., 216:219]
        object_matrix = state[..., 219:228].reshape(*state.shape[:-1], 3, 3)
        # Clean data are valid matrices. For noisy legacy compatibility this
        # intentionally retains the first two matrix rows, matching the 6D rep.
        object_rot6d = transforms.matrix_to_rotation_6d(object_matrix)
        signed_contact = state[..., 228:232] * 2.0 - 1.0

        return torch.cat(
            (
                root_pos,
                root_rot6d,
                object_translation,
                object_rot6d,
                nonroot_local.flatten(-2),
                parent_local6d.flatten(-2),
                signed_contact,
            ),
            dim=-1,
        )

    def internal_to_legacy(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != INTERNAL_DIM:
            raise ValueError(f"Expected internal state dim {INTERNAL_DIM}, got {state.shape[-1]}")

        root_pos = state[..., 0:3]
        root_rot = transforms.rotation_6d_to_matrix(state[..., 3:9])
        object_translation = state[..., 9:12]
        object_rot = transforms.rotation_6d_to_matrix(state[..., 12:18])

        yaw_rot = _yaw_matrix(_rotation_yaw(root_rot))
        nonroot_local = state[..., 18:99].reshape(*state.shape[:-1], 27, 3)
        nonroot_world = torch.einsum("...ij,...kj->...ki", yaw_rot, nonroot_local)
        nonroot_world = nonroot_world + root_pos.unsqueeze(-2)
        joints = torch.cat((root_pos.unsqueeze(-2), nonroot_world), dim=-2)

        parent_local_nonroot = transforms.rotation_6d_to_matrix(
            state[..., 99:225].reshape(*state.shape[:-1], 21, 6)
        )
        parent_local = torch.cat((root_rot.unsqueeze(-3), parent_local_nonroot), dim=-3)
        global_rot = self._parent_local_to_global(parent_local)
        global_rot6d = transforms.matrix_to_rotation_6d(global_rot)

        contact = (state[..., 225:229] + 1.0) * 0.5
        return torch.cat(
            (
                joints.flatten(-2),
                global_rot6d.flatten(-2),
                object_translation,
                object_rot.flatten(-2),
                contact,
            ),
            dim=-1,
        )

    def global_to_local_bridge(self, global_state: torch.Tensor) -> torch.Tensor:
        """Convert clean global18 prediction to a 14D yaw-local descriptor."""
        if global_state.shape[-1] != GLOBAL_DIM:
            raise ValueError(f"Expected global state dim {GLOBAL_DIM}, got {global_state.shape[-1]}")

        root_pos = global_state[..., 0:3]
        root_rot = transforms.rotation_6d_to_matrix(global_state[..., 3:9])
        object_pos = global_state[..., 9:12]
        object_rot = transforms.rotation_6d_to_matrix(global_state[..., 12:18])

        yaw = _rotation_yaw(root_rot)
        yaw_rot = _yaw_matrix(yaw)
        velocity_world = torch.zeros_like(root_pos)
        yaw_velocity = torch.zeros_like(yaw)
        if root_pos.shape[-2] > 1:
            velocity_world[..., :-1, :] = root_pos[..., 1:, :] - root_pos[..., :-1, :]
            velocity_world[..., -1, :] = velocity_world[..., -2, :]
            yaw_velocity[..., :-1] = _wrap_angle(yaw[..., 1:] - yaw[..., :-1])
            yaw_velocity[..., -1] = yaw_velocity[..., -2]

        velocity_local = torch.einsum(
            "...ij,...j->...i", yaw_rot.transpose(-1, -2), velocity_world
        )
        object_translation_local = torch.einsum(
            "...ij,...j->...i", yaw_rot.transpose(-1, -2), object_pos - root_pos
        )
        object_rotation_local = yaw_rot.transpose(-1, -2) @ object_rot
        object_rotation6d_local = transforms.matrix_to_rotation_6d(object_rotation_local)

        return torch.cat(
            (
                velocity_local,
                yaw_velocity.unsqueeze(-1),
                root_pos[..., 1:2],
                object_translation_local,
                object_rotation6d_local,
            ),
            dim=-1,
        )


class HOSIStateNormalizer(nn.Module):
    """Field normalizer for native 229D diffusion; defaults to identity.

    The compatibility M3 path keeps diffusion in the existing legacy space,
    but these buffers make the native-229 sampler upgrade checkpoint-compatible.
    """

    def __init__(self, stats_path: Optional[str] = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(INTERNAL_DIM))
        self.register_buffer("std", torch.ones(INTERNAL_DIM))
        if stats_path:
            self.load_stats(stats_path)

    def load_stats(self, path: str) -> None:
        stats = torch.load(path, map_location="cpu")
        mean, std = stats["mean"].float(), stats["std"].float()
        if mean.numel() != INTERNAL_DIM or std.numel() != INTERNAL_DIM:
            raise ValueError(f"Normalization stats must have {INTERNAL_DIM} elements")
        self.mean.copy_(mean.reshape(-1))
        self.std.copy_(std.reshape(-1).clamp_min(self.eps))

    def normalize(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.mean) / self.std

    def denormalize(self, state: torch.Tensor) -> torch.Tensor:
        return state * self.std + self.mean

    def denormalize_global(self, state: torch.Tensor) -> torch.Tensor:
        return state * self.std[:GLOBAL_DIM] + self.mean[:GLOBAL_DIM]


class TwoStageHOSIDenoiser(nn.Module):
    """Global-root/object transformer followed by detached local-body transformer."""

    _SHARED_CONDITION_MODULES = (
        "scene_embedding",
        "embedding_language",
        "embedding_scene_goal",
        "embedding_pelvis_goal",
        "embedding_object_goal",
        "bps_encoder",
    )

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 16,
        num_layers: int = 8,
        dropout_p: float = 0.1,
        nb_voxels=None,
        temp_voxel_num: int = 3,
        free_p: float = 0.1,
        load_scene: bool = True,
        load_language: bool = True,
        load_scene_goal: bool = True,
        load_pelvis_goal: bool = True,
        load_object_goal: bool = True,
        language_feature_dim: int = 768,
        scene_type: Optional[str] = "occ_temp",
        is_mix: bool = False,
        baseline_ckpt: str = "",
        freeze_condition_encoders: bool = False,
        normalization_stats: Optional[str] = None,
        ckpt: str = "",
        **kwargs,
    ) -> None:
        super().__init__()
        del ckpt, kwargs
        self.adapter = HOSIStateAdapter()
        self.normalizer = HOSIStateNormalizer(normalization_stats)
        self.freeze_condition_encoders_requested = freeze_condition_encoders

        common = dict(
            dim_model=dim_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout_p=dropout_p,
            nb_voxels=nb_voxels,
            temp_voxel_num=temp_voxel_num,
            free_p=free_p,
            load_scene=load_scene,
            load_language=load_language,
            load_scene_goal=load_scene_goal,
            load_pelvis_goal=load_pelvis_goal,
            load_object_goal=load_object_goal,
            language_feature_dim=language_feature_dim,
            scene_type=scene_type,
            is_mix=is_mix,
        )
        # KIMODO principle: the global model reads the entire noisy state.
        self.global_model = Unet(dim_input=INTERNAL_DIM, dim_output=GLOBAL_DIM, **common)
        self.local_model = Unet(dim_input=LOCAL_DIM + BRIDGE_DIM, dim_output=LOCAL_DIM, **common)
        self._share_condition_modules()

        if baseline_ckpt:
            self.load_coarse_stage_initialization(baseline_ckpt)
        elif freeze_condition_encoders:
            raise ValueError("freeze_condition_encoders=True requires a pretrained baseline_ckpt")
        if freeze_condition_encoders:
            self.freeze_condition_encoders()

    def _share_condition_modules(self) -> None:
        """Use one CoarseStage perception/condition backbone for both stages."""
        for name in self._SHARED_CONDITION_MODULES:
            if hasattr(self.global_model, name):
                setattr(self.local_model, name, getattr(self.global_model, name))

    def freeze_condition_encoders(self) -> None:
        for name in self._SHARED_CONDITION_MODULES:
            module = getattr(self.global_model, name, None)
            if module is not None:
                module.requires_grad_(False)

    @staticmethod
    def _checkpoint_state(path: str) -> Dict[str, torch.Tensor]:
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        return {key.replace("module.", "", 1): value for key, value in checkpoint.items()}

    def load_coarse_stage_initialization(self, path: str) -> Dict[str, Tuple[str, ...]]:
        """Load every shape-compatible CoarseStage tensor into both stages."""
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        source = self._checkpoint_state(path)
        report: Dict[str, Tuple[str, ...]] = {}
        for stage_name, stage in (("global", self.global_model), ("local", self.local_model)):
            current = stage.state_dict()
            compatible = {key: value for key, value in source.items() if key in current and current[key].shape == value.shape}
            missing, unexpected = stage.load_state_dict(compatible, strict=False)
            report[stage_name] = tuple(missing) + tuple(unexpected)
        return report

    def encode_legacy(self, state: torch.Tensor) -> torch.Tensor:
        return self.normalizer.normalize(self.adapter.legacy_to_internal(state))

    def decode_internal(self, state: torch.Tensor) -> torch.Tensor:
        return self.adapter.internal_to_legacy(self.normalizer.denormalize(state))

    def _forward_internal(
        self,
        state: torch.Tensor,
        cond,
        timesteps,
        text_emb,
        pelvis_goal,
        scene_goal,
        is_loco,
        need_scene,
        need_pelvis_dir,
        pi,
        end_pi,
        seq_length,
        need_pi,
        object_goal,
        is_object,
        obj_bps_data,
        occ_list,
        occ_pos,
        is_sample=False,
        is_uncondition=False,
        mask_timestep=10,
        cfg_scale=None,
        local_occ_list=None,
        local_occ_pos=None,
    ) -> torch.Tensor:
        global_pred = self.global_model(
            state, cond, timesteps, text_emb, pelvis_goal, scene_goal, is_loco,
            need_scene, need_pelvis_dir, pi, end_pi, seq_length, need_pi,
            object_goal, is_object, obj_bps_data, occ_list, occ_pos,
            is_sample=is_sample, is_uncondition=is_uncondition,
            mask_timestep=mask_timestep, cfg_scale=cfg_scale,
        )

        # Detach is intentional in both train and inference. It guarantees that
        # body/contact losses cannot change the global root/object predictor.
        global_for_local = self.normalizer.denormalize_global(global_pred).detach()
        bridge = self.adapter.global_to_local_bridge(global_for_local)
        local_input = torch.cat((state[..., GLOBAL_DIM:], bridge), dim=-1)

        local_pred = self.local_model(
            local_input,
            cond,
            timesteps,
            text_emb,
            pelvis_goal,
            scene_goal,
            is_loco,
            need_scene,
            need_pelvis_dir,
            pi,
            end_pi,
            seq_length,
            need_pi,
            object_goal,
            is_object,
            obj_bps_data,
            occ_list if local_occ_list is None else local_occ_list,
            occ_pos if local_occ_pos is None else local_occ_pos,
            is_sample=is_sample,
            is_uncondition=is_uncondition,
            mask_timestep=mask_timestep,
            cfg_scale=cfg_scale,
        )
        return torch.cat((global_pred, local_pred), dim=-1)

    def forward(
        self,
        x,
        cond,
        timesteps,
        text_emb,
        pelvis_goal,
        scene_goal,
        is_loco,
        need_scene,
        need_pelvis_dir,
        pi,
        end_pi,
        seq_length,
        need_pi,
        object_goal,
        is_object,
        obj_bps_data,
        occ_list,
        occ_pos,
        is_sample=False,
        is_uncondition=False,
        mask_timestep=10,
        cfg_scale=None,
        local_occ_list=None,
        local_occ_pos=None,
        return_internal=False,
    ):
        legacy_io = x.shape[-1] == LEGACY_DIM
        if legacy_io:
            state = self.encode_legacy(x)
        elif x.shape[-1] == INTERNAL_DIM:
            state = x
        else:
            raise ValueError(f"Expected {LEGACY_DIM}D legacy or {INTERNAL_DIM}D internal input, got {x.shape[-1]}")

        output = self._forward_internal(
            state, cond, timesteps, text_emb, pelvis_goal, scene_goal, is_loco,
            need_scene, need_pelvis_dir, pi, end_pi, seq_length, need_pi,
            object_goal, is_object, obj_bps_data, occ_list, occ_pos,
            is_sample=is_sample, is_uncondition=is_uncondition,
            mask_timestep=mask_timestep, cfg_scale=cfg_scale,
            local_occ_list=local_occ_list, local_occ_pos=local_occ_pos,
        )
        if return_internal or not legacy_io:
            return output
        return self.decode_internal(output)

