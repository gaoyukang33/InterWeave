"""Independent-noise diffusion utilities for Stage2-LIGHT-Refine."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import nn


def cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
    alpha_bar = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5).square()
    alpha_bar = alpha_bar / alpha_bar[0]
    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-8, 0.999).float()


class MultimodalGaussianDiffusion(nn.Module):
    """Cosine diffusion with independently sampled upper/object/hand levels."""

    names = ("upper", "object", "hand")

    def __init__(
        self,
        steps: int = 500,
        independent_probability: float = 0.50,
        asymmetric_probability: float = 0.35,
        upper_range: Tuple[int, int] = (50, 200),
        object_range: Tuple[int, int] = (25, 125),
        hand_range: Tuple[int, int] = (250, 499),
    ) -> None:
        super().__init__()
        if steps < 2:
            raise ValueError("steps must be >=2")
        if independent_probability < 0 or asymmetric_probability < 0:
            raise ValueError("mixture probabilities must be non-negative")
        if independent_probability + asymmetric_probability > 1:
            raise ValueError("mixture probabilities must sum to <=1")
        self.steps = int(steps)
        self.independent_probability = float(independent_probability)
        self.asymmetric_probability = float(asymmetric_probability)
        self.ranges = {"upper": upper_range, "object": object_range, "hand": hand_range}
        for name, (low, high) in self.ranges.items():
            if low < 0 or high < low or high >= steps:
                raise ValueError(f"invalid {name} timestep range {(low, high)} for {steps} steps")
        betas = cosine_beta_schedule(steps)
        alphas = 1.0 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", cumulative)
        self.register_buffer("sqrt_alpha_bar", cumulative.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1.0 - cumulative).sqrt())

    @staticmethod
    def _extract(values: torch.Tensor, timestep: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        selected = values.index_select(0, timestep.reshape(-1)).reshape(*timestep.shape)
        while selected.ndim < target.ndim:
            selected = selected.unsqueeze(-1)
        return selected.to(dtype=target.dtype)

    def q_sample(self, x0: torch.Tensor, timestep: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        if noise.shape != x0.shape:
            raise ValueError("noise must match x0")
        return self._extract(self.sqrt_alpha_bar, timestep, x0) * x0 + self._extract(
            self.sqrt_one_minus_alpha_bar, timestep, x0
        ) * noise

    def sample_training_timesteps(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Per-example mixture: independent, asymmetric, or shared timesteps."""
        mode = torch.rand(batch_size, device=device)
        independent = mode < self.independent_probability
        asymmetric = (mode >= self.independent_probability) & (
            mode < self.independent_probability + self.asymmetric_probability
        )
        shared = torch.randint(0, self.steps, (batch_size,), device=device)
        result = {}
        for name in self.names:
            random_level = torch.randint(0, self.steps, (batch_size,), device=device)
            low, high = self.ranges[name]
            biased_level = torch.randint(low, high + 1, (batch_size,), device=device)
            result[name] = torch.where(independent, random_level, torch.where(asymmetric, biased_level, shared))
        return result

    def noise_clean_targets(
        self,
        clean: Mapping[str, torch.Tensor],
        timesteps: Optional[Mapping[str, torch.Tensor]] = None,
        noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        first = clean[self.names[0]]
        if timesteps is None:
            timesteps = self.sample_training_timesteps(first.shape[0], first.device)
        noisy, used_noise = {}, {}
        for name in self.names:
            eps = torch.randn_like(clean[name]) if noise is None else noise[name]
            noisy[name] = self.q_sample(clean[name], timesteps[name], eps)
            used_noise[name] = eps
        return noisy, dict(timesteps), used_noise

    def ddim_step(
        self,
        x_t: torch.Tensor,
        pred_x0: torch.Tensor,
        timestep: torch.Tensor,
        previous_timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic DDIM update (eta=0); previous=-1 returns x0."""
        alpha = self._extract(self.alpha_bar, timestep, x_t)
        previous_index = previous_timestep.clamp_min(0)
        previous_alpha = self._extract(self.alpha_bar, previous_index, x_t)
        previous_alpha = torch.where(
            (previous_timestep < 0).reshape(*previous_timestep.shape, *([1] * (x_t.ndim - previous_timestep.ndim))),
            torch.ones_like(previous_alpha), previous_alpha,
        )
        epsilon = (x_t - alpha.sqrt() * pred_x0) / (1.0 - alpha).sqrt().clamp_min(1e-8)
        return previous_alpha.sqrt() * pred_x0 + (1.0 - previous_alpha).sqrt() * epsilon

    def ddim_schedule(self, sampling_steps: int) -> torch.Tensor:
        if sampling_steps < 2 or sampling_steps > self.steps:
            raise ValueError("sampling_steps must be in [2,diffusion steps]")
        return torch.linspace(self.steps - 1, 0, sampling_steps).round().long().unique_consecutive()

