"""Unified hand-pose extension for frozen Stage-1 Stage2 rollouts."""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from typing import Dict

import numpy as np
import torch
import pytorch3d.transforms as transforms

from datasets.stage2_rollout import Stage2RolloutDataset


class Stage2LIGHTRolloutDataset(Stage2RolloutDataset):
    """Join rollout-v1 records to Unified's real 90D SMPL-X hand targets.

    The join key is sample_id.  Construction fails closed unless every selected
    rollout has exactly one Unified window and that window has a hand asset.
    This avoids rewriting the verified 100,712 Stage-1 rollout payloads.
    """

    def __init__(self, unified_root: str, hand_cache_size: int = 4, **kwargs) -> None:
        self.unified_root = os.path.realpath(os.path.expanduser(unified_root))
        self.hand_cache_size = max(int(hand_cache_size), 0)
        self._hand_cache = OrderedDict()
        super().__init__(**kwargs)
        hand_index_path = os.path.join(self.unified_root, "hand_pose", "index.json")
        if not os.path.isfile(hand_index_path):
            raise FileNotFoundError(hand_index_path)
        with open(hand_index_path, "r", encoding="utf-8") as handle:
            self.hand_groups = json.load(handle).get("groups", {})
        self.unified_windows: Dict[str, Dict] = {}
        for split in ("train", "val"):
            path = os.path.join(self.unified_root, f"windows_{split}.jsonl")
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    item = json.loads(line)
                    sample_id = str(item["sample_id"])
                    if sample_id in self.unified_windows:
                        raise ValueError("duplicate Unified sample_id: " + sample_id)
                    item["split"] = split
                    self.unified_windows[sample_id] = item
        for record in self.records:
            sample_id = str(record["sample_id"])
            window = self.unified_windows.get(sample_id)
            if window is None:
                raise ValueError("rollout has no Unified window: " + sample_id)
            if window["split"] != str(record.get("split", self.split)):
                raise ValueError("rollout/Unified split mismatch: " + sample_id)
            if window["group_id"] not in self.hand_groups:
                raise ValueError("rollout has no real SMPL-X hand target: " + sample_id)
            sampled_frames = len(range(int(window["start"]), int(window["end"]), int(window["step"])))
            if sampled_frames != int(record["num_frames"]):
                raise ValueError("rollout/Unified frame mismatch: " + sample_id)

    def _load_hand_group(self, group_id: str) -> np.ndarray:
        if group_id in self._hand_cache:
            value = self._hand_cache.pop(group_id)
            self._hand_cache[group_id] = value
            return value
        relative = self.hand_groups[group_id]
        path = relative if os.path.isabs(relative) else os.path.join(self.unified_root, relative)
        value = np.load(path, mmap_mode="r")
        if value.ndim != 2 or value.shape[1] != 90:
            raise ValueError("Unified hand pose must be [T,90]: " + path)
        if self.hand_cache_size:
            self._hand_cache[group_id] = value
            while len(self._hand_cache) > self.hand_cache_size:
                self._hand_cache.popitem(last=False)
        return value

    def __getitem__(self, index: int) -> Dict:
        record_index, stage2_start, stage2_end = self.windows[index]
        result = super().__getitem__(index)
        sample_id = str(self.records[record_index]["sample_id"])
        window = self.unified_windows[sample_id]
        ids = np.arange(int(window["start"]), int(window["end"]), int(window["step"]), dtype=np.int64)
        selected = ids[stage2_start:stage2_end]
        axis_angle = torch.from_numpy(
            np.asarray(self._load_hand_group(window["group_id"])[selected], dtype=np.float32).copy()
        )
        valid_frames = axis_angle.shape[0]
        axis_angle = self._pad_motion(axis_angle, self.max_frames)
        matrices = transforms.axis_angle_to_matrix(axis_angle.reshape(self.max_frames, 30, 3))
        rotation_6d = transforms.matrix_to_rotation_6d(matrices).reshape(self.max_frames, 180)
        sequence_path = os.path.join(self.unified_root, str(window["sequence_path"]))
        with np.load(sequence_path, allow_pickle=True) as sequence:
            betas = torch.from_numpy(np.asarray(sequence["betas"], dtype=np.float32).copy())
            gender = str(np.asarray(sequence["gender"]).item())
            contact_valid = torch.from_numpy(
                np.asarray(sequence["contact_valid_mask"][selected], dtype=bool).copy()
            ) if "contact_valid_mask" in sequence.files else torch.ones(valid_frames, 4, dtype=torch.bool)
            contact_confidence = torch.from_numpy(
                np.asarray(sequence["contact_confidence"][selected], dtype=np.float32).copy()
            ) if "contact_confidence" in sequence.files else contact_valid.float()
        contact_valid = self._pad_motion(contact_valid, self.max_frames)
        contact_confidence = self._pad_motion(contact_confidence, self.max_frames)
        result.update(
            {
                "hand_pose_axis_angle": axis_angle,
                "hand_rot6d": rotation_6d,
                "hand_valid_mask": torch.arange(self.max_frames) < valid_frames,
                "contact_valid_mask": contact_valid,
                "contact_confidence": contact_confidence,
                "betas": betas,
                "gender": gender,
                "unified_group_id": str(window["group_id"]),
            }
        )
        return result

