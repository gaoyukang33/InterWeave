"""Train-only normalization for Stage2-FULLBODY correction modalities."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
from torch import nn

from models.fullbody_backbone import CORRECTION_DIMS, MODALITIES


STATS_SCHEMA = "interweave_stage2_fullbody_stats_v2"


class Stage2FullbodyNormalizer(nn.Module):
    names = MODALITIES

    def __init__(self, stats_path: str) -> None:
        super().__init__()
        payload = torch.load(stats_path, map_location="cpu")
        if not isinstance(payload, dict) or payload.get("schema") != STATS_SCHEMA:
            raise ValueError("unsupported Stage2-FULLBODY statistics asset")
        if payload.get("split") != "train":
            raise ValueError("Stage2-FULLBODY statistics must be train-only")
        expected_mask = {
            "preserve_prefix_frames": 2,
            "exclude_final_object_frame": True,
        }
        if payload.get("stats_mask") != expected_mask:
            raise ValueError("Stage2-FULLBODY statistics use an incompatible frame mask")
        training_frames = payload.get("training_frames", {})
        if set(training_frames) != set(self.names) or any(
            not isinstance(training_frames[name], int) or training_frames[name] <= 0
            for name in self.names
        ):
            raise ValueError("Stage2-FULLBODY statistics have invalid modality frame counts")
        for name in self.names:
            entry = payload.get("modalities", {}).get(name, {})
            mean = torch.as_tensor(entry.get("mean"), dtype=torch.float32)
            std = torch.as_tensor(entry.get("std"), dtype=torch.float32)
            expected = (CORRECTION_DIMS[name],)
            if mean.shape != expected or std.shape != expected:
                raise ValueError(f"invalid {name} statistics shape")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.all(std > 0):
                raise ValueError(f"invalid {name} statistics values")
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
        for name in self.names:
            result[f"pred_{name}_x0"] = self.denormalize(name, prediction[f"pred_{name}_x0"])
        return result
