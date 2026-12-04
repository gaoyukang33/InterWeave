"""Modality-specific log-SNR diffusion for Stage2-FULLBODY."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import nn


MODALITIES = ("root", "lower", "upper", "object", "hand")
DEFAULT_LOG_SNR_SHIFTS = {
    "root": 2.0,
    "lower": 1.0,
    "upper": 0.0,
    "object": 0.0,
    "hand": -1.0,
}
DEFAULT_ASYMMETRIC_RANGES = {
    "root": (10, 80),
    "lower": (25, 150),
    "upper": (50, 250),
    "object": (25, 200),
    "hand": (150, 499),
}


def cosine_alpha_bar(steps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
    cumulative = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5).square()
    cumulative = cumulative / cumulative[0]
    betas = (1.0 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, 0.999)
    return torch.cumprod(1.0 - betas, dim=0).float()


class FullbodyGaussianDiffusion(nn.Module):
    """Shared progress with independent per-modality log-SNR schedules."""

    names = MODALITIES

    def __init__(
        self,
        steps: int = 500,
        independent_probability: float = 0.50,
        asymmetric_probability: float = 0.35,
        log_snr_shifts: Optional[Mapping[str, float]] = None,
        asymmetric_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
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
        self.log_snr_shifts = dict(DEFAULT_LOG_SNR_SHIFTS)
        if log_snr_shifts is not None:
            self.log_snr_shifts.update({name: float(value) for name, value in log_snr_shifts.items()})
        self.ranges = dict(DEFAULT_ASYMMETRIC_RANGES)
        if asymmetric_ranges is not None:
            self.ranges.update(asymmetric_ranges)
        if set(self.log_snr_shifts) != set(self.names) or set(self.ranges) != set(self.names):
            raise ValueError("schedule mappings must define exactly the five fullbody modalities")
        for name, (low, high) in self.ranges.items():
            if low < 0 or high < low or high >= self.steps:
                raise ValueError(f"invalid {name} timestep range {(low, high)}")

        base = cosine_alpha_bar(self.steps).double().clamp(1e-12, 1 - 1e-12)
        base_log_snr = torch.log(base) - torch.log1p(-base)
        for name in self.names:
            alpha = torch.sigmoid(base_log_snr + self.log_snr_shifts[name]).float()
            self.register_buffer(f"alpha_bar_{name}", alpha)

    def alpha_bar(self, name: str) -> torch.Tensor:
        if name not in self.names:
            raise KeyError(name)
        return getattr(self, f"alpha_bar_{name}")

    @staticmethod
    def _extract(values: torch.Tensor, timestep: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        selected = values.index_select(0, timestep.reshape(-1)).reshape(*timestep.shape)
        while selected.ndim < target.ndim:
            selected = selected.unsqueeze(-1)
        return selected.to(target.dtype)

    def q_sample(
        self, name: str, x0: torch.Tensor, timestep: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        if noise.shape != x0.shape:
            raise ValueError("noise must match x0")
        alpha = self._extract(self.alpha_bar(name), timestep, x0)
        return alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise

    def sample_training_timesteps(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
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
            result[name] = torch.where(
                independent, random_level, torch.where(asymmetric, biased_level, shared)
            )
        return result

    def noise_clean_targets(
        self,
        clean: Mapping[str, torch.Tensor],
        timesteps: Optional[Mapping[str, torch.Tensor]] = None,
        noise: Optional[Mapping[str, torch.Tensor]] = None,
    ):
        if set(clean) != set(self.names):
            raise ValueError("clean targets must contain exactly the five modalities")
        first = clean[self.names[0]]
        if timesteps is None:
            timesteps = self.sample_training_timesteps(first.shape[0], first.device)
        noisy, used_noise = {}, {}
        for name in self.names:
            eps = torch.randn_like(clean[name]) if noise is None else noise[name]
            noisy[name] = self.q_sample(name, clean[name], timesteps[name], eps)
            used_noise[name] = eps
        return noisy, dict(timesteps), used_noise

    def ddim_step(
        self, name: str, x_t: torch.Tensor, pred_x0: torch.Tensor,
        timestep: torch.Tensor, previous_timestep: torch.Tensor,
    ) -> torch.Tensor:
        values = self.alpha_bar(name)
        alpha = self._extract(values, timestep, x_t)
        previous = self._extract(values, previous_timestep.clamp_min(0), x_t)
        end_shape = (*previous_timestep.shape, *([1] * (x_t.ndim - previous_timestep.ndim)))
        previous = torch.where(
            (previous_timestep < 0).reshape(end_shape), torch.ones_like(previous), previous
        )
        epsilon = (x_t - alpha.sqrt() * pred_x0) / (1.0 - alpha).sqrt().clamp_min(1e-8)
        return previous.sqrt() * pred_x0 + (1.0 - previous).sqrt() * epsilon

    def ddim_schedule(self, sampling_steps: int) -> torch.Tensor:
        if sampling_steps < 2 or sampling_steps > self.steps:
            raise ValueError("sampling_steps must be in [2,diffusion steps]")
        return torch.linspace(self.steps - 1, 0, sampling_steps).round().long().unique_consecutive()
