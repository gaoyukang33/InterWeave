"""Geometry-only contact projection used by the Stage-2 refinement rollout.

The learned Stage-2 model predicts which hand should be in contact, but the
old assembly path never used that signal to enforce a reachable hand/object
relationship. This module is intentionally parameter-free so it can be
enabled with an existing checkpoint. It is a bounded projection, not a
replacement for the learned denoiser.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from pytorch3d import transforms


def _expand_object_mask(
    object_mask: Optional[torch.Tensor],
    batch: int,
    frames: int,
    device: torch.device,
) -> torch.Tensor:
    if object_mask is None:
        return torch.ones(batch, frames, 2, device=device, dtype=torch.bool)
    value = object_mask.to(device=device, dtype=torch.bool)
    if value.ndim == 1 and value.shape[0] == batch:
        value = value[:, None].expand(batch, frames)
    if value.shape == (batch, frames):
        value = value[:, :, None].expand(batch, frames, 2)
    if value.shape != (batch, frames, 2):
        raise ValueError("object_mask must be [B], [B,T], or [B,T,2]")
    return value


def project_wrists_to_object(
    wrist_world: torch.Tensor,
    object_state: torch.Tensor,
    object_rest_points: torch.Tensor,
    contact_score: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    object_mask: Optional[torch.Tensor] = None,
    strength: float = 0.65,
    max_distance: float = 0.08,
    surface_offset: float = 0.012,
    threshold: float = 0.45,
    goal_delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project active wrists toward the nearest object surface point.

    ``wrist_world`` and object points are expressed in the same canonical
    metric frame. The returned gate is differentiable with respect to the
    contact score; nearest-point selection is intentionally discrete.
    """
    if wrist_world.ndim != 4 or wrist_world.shape[-2:] != (2, 3):
        raise ValueError("wrist_world must be [B,T,2,3]")
    if object_state.shape[:2] != wrist_world.shape[:2] or object_state.shape[-1] != 229:
        raise ValueError("object_state must be [B,T,229]")
    if object_rest_points.ndim != 3 or object_rest_points.shape[0] != wrist_world.shape[0]:
        raise ValueError("object_rest_points must be [B,K,3]")
    if object_rest_points.shape[1] < 1:
        raise ValueError("object_rest_points must contain at least one point")
    if contact_score.shape != wrist_world.shape[:3]:
        raise ValueError("contact_score must be [B,T,2]")
    if goal_delta is not None and goal_delta.shape != wrist_world.shape:
        raise ValueError("goal_delta must be [B,T,2,3]")
    if strength < 0 or max_distance < 0 or surface_offset < 0:
        raise ValueError("projection parameters must be non-negative")

    batch, frames = wrist_world.shape[:2]
    device = wrist_world.device
    points = object_rest_points.to(device=device, dtype=wrist_world.dtype)
    rotation = transforms.rotation_6d_to_matrix(object_state[..., 12:18])
    object_points = torch.einsum("btij,bpj->btpi", rotation, points)
    object_points = object_points + object_state[..., 9:12].unsqueeze(-2)
    expanded_points = object_points[:, :, None].expand(-1, -1, 2, -1, -1)
    distances = torch.cdist(
        wrist_world.reshape(batch * frames * 2, 1, 3),
        expanded_points.reshape(batch * frames * 2, -1, 3),
    ).squeeze(1)
    nearest_distance, nearest_index = distances.min(dim=-1)
    nearest_distance = nearest_distance.reshape(batch, frames, 2)
    nearest = torch.gather(
        expanded_points.reshape(batch * frames * 2, -1, 3),
        dim=-2,
        index=nearest_index[:, None, None].expand(-1, 1, 3),
    ).reshape(batch, frames, 2, 3)
    direction = wrist_world - nearest
    direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    fallback = torch.zeros_like(direction)
    fallback[..., 1] = 1.0
    direction = torch.where(
        direction_norm > 1e-6,
        direction / direction_norm.clamp_min(1e-6),
        fallback,
    )
    surface_target = nearest + direction * float(surface_offset)
    if goal_delta is not None:
        goal_delta = goal_delta.to(device=device, dtype=wrist_world.dtype)
        goal_norm = torch.linalg.vector_norm(goal_delta, dim=-1, keepdim=True)
        desired = torch.where(goal_norm > 1e-5, wrist_world + goal_delta, surface_target)
    else:
        desired = surface_target
    displacement = desired - wrist_world
    displacement_norm = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    if max_distance > 0:
        displacement = displacement * (
            float(max_distance) / displacement_norm.clamp_min(float(max_distance))
        )
    score = contact_score.to(device=device, dtype=wrist_world.dtype).clamp(0.0, 1.0)
    gate = ((score - float(threshold)) / max(1.0 - float(threshold), 1e-6)).clamp(0.0, 1.0)
    gate = gate * float(strength)
    gate = gate * _expand_object_mask(object_mask, batch, frames, device).to(wrist_world.dtype)
    if valid_mask is not None:
        if valid_mask.shape != (batch, frames):
            raise ValueError("valid_mask must be [B,T]")
        gate = gate * valid_mask[:, :, None].to(wrist_world.dtype)
    projected = wrist_world + displacement * gate.unsqueeze(-1)
    return projected, nearest_distance, gate
