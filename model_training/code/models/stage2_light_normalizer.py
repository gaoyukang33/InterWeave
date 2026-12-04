"""Versioned train-only feature normalisation for Stage2-LIGHT modalities."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
from torch import nn


STATS_SCHEMA = "interweave_stage2_light_stats_v1"


class Stage2LIGHTNormalizer(nn.Module):
    names = ("upper", "object", "hand")

    def __init__(self, stats_path: str) -> None:
        super().__init__()
        payload = torch.load(stats_path, map_location="cpu")
        if not isinstance(payload, dict) or payload.get("schema") != STATS_SCHEMA:
            raise ValueError("unsupported Stage2-LIGHT statistics asset")
        if payload.get("split") != "train":
            raise ValueError("Stage2-LIGHT statistics must be computed on train only")
        for name in self.names:
            entry = payload.get("modalities", {}).get(name, {})
            mean = torch.as_tensor(entry.get("mean"), dtype=torch.float32)
            std = torch.as_tensor(entry.get("std"), dtype=torch.float32)
            if mean.ndim != 1 or std.shape != mean.shape or not torch.isfinite(mean).all():
                raise ValueError(f"invalid {name} statistics")
            if not torch.isfinite(std).all() or not torch.all(std > 0):
                raise ValueError(f"invalid {name} standard deviations")
            self.register_buffer(f"{name}_mean", mean)
            self.register_buffer(f"{name}_std", std)
        self.provenance = payload.get("provenance", {})

    def normalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        if name not in self.names:
            raise KeyError(name)
        return (value - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_std")

    def denormalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        if name not in self.names:
            raise KeyError(name)
        return value * getattr(self, f"{name}_std") + getattr(self, f"{name}_mean")

    def normalize_dict(self, values: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {name: self.normalize(name, values[name]) for name in self.names}

    def denormalize_predictions(self, prediction: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        result = dict(prediction)
        result["pred_upper_x0"] = self.denormalize("upper", prediction["pred_upper_x0"])
        result["pred_object_x0"] = self.denormalize("object", prediction["pred_object_x0"])
        result["pred_hand_x0"] = self.denormalize("hand", prediction["pred_hand_x0"])
        return result
