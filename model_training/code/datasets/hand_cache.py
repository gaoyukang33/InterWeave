"""Portable Stage2-LIGHT dataset backed by a versioned hand-target sidecar."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from typing import Dict

import numpy as np
import torch
import pytorch3d.transforms as transforms

from datasets.stage2_rollout import Stage2RolloutDataset


HAND_CACHE_SCHEMA = "interweave_stage2_light_hand_cache_v1"


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Stage2LIGHTCachedDataset(Stage2RolloutDataset):
    def __init__(
        self,
        hand_cache_manifest: str,
        hand_shard_cache_size: int = 2,
        verify_hand_shards: bool = False,
        **kwargs,
    ) -> None:
        self.hand_cache_manifest_path = os.path.realpath(os.path.expanduser(hand_cache_manifest))
        self.hand_cache_dir = os.path.dirname(self.hand_cache_manifest_path)
        self.hand_shard_cache_size = max(int(hand_shard_cache_size), 0)
        self.verify_hand_shards = bool(verify_hand_shards)
        self._hand_shard_cache = OrderedDict()
        with open(self.hand_cache_manifest_path, "r", encoding="utf-8") as handle:
            self.hand_manifest = json.load(handle)
        if self.hand_manifest.get("schema") != HAND_CACHE_SCHEMA:
            raise ValueError("unsupported Stage2-LIGHT hand cache")
        super().__init__(**kwargs)
        if self.hand_manifest.get("source_manifest_sha256") != self.manifest_sha256:
            raise ValueError("hand cache was built for a different rollout manifest")
        sidecar_index = self.hand_manifest.get("sample_index", {})
        for record in self.records:
            if str(record["sample_id"]) not in sidecar_index:
                raise ValueError("hand cache is missing rollout: " + str(record["sample_id"]))

    def _shard(self, shard_id: int):
        if shard_id in self._hand_shard_cache:
            value = self._hand_shard_cache.pop(shard_id)
            self._hand_shard_cache[shard_id] = value
            return value
        entry = self.hand_manifest["shards"][shard_id]
        path = entry["path"] if os.path.isabs(entry["path"]) else os.path.join(self.hand_cache_dir, entry["path"])
        if self.verify_hand_shards and _sha256(path) != entry["sha256"]:
            raise ValueError("hand cache shard hash mismatch: " + path)
        with np.load(path, allow_pickle=False) as archive:
            value = {key: np.asarray(archive[key]) for key in archive.files}
        if self.hand_shard_cache_size:
            self._hand_shard_cache[shard_id] = value
            while len(self._hand_shard_cache) > self.hand_shard_cache_size:
                self._hand_shard_cache.popitem(last=False)
        return value

    def __getitem__(self, index: int) -> Dict:
        record_index, start, end = self.windows[index]
        result = super().__getitem__(index)
        sample_id = str(self.records[record_index]["sample_id"])
        shard_id, row = self.hand_manifest["sample_index"][sample_id]
        shard = self._shard(int(shard_id))
        if str(shard["sample_id"][int(row)]) != sample_id:
            raise ValueError("hand cache row identity mismatch: " + sample_id)
        axis_angle = torch.from_numpy(np.asarray(shard["hand_axis_angle"][int(row), start:end], dtype=np.float32).copy())
        valid_frames = axis_angle.shape[0]
        axis_angle = self._pad_motion(axis_angle, self.max_frames)
        hand_rot6d = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(axis_angle.reshape(self.max_frames, 30, 3))
        ).reshape(self.max_frames, 180)
        contact_valid = torch.from_numpy(np.asarray(shard["contact_valid"][int(row), start:end], dtype=bool).copy())
        contact_confidence = torch.from_numpy(np.asarray(shard["contact_confidence"][int(row), start:end], dtype=np.float32).copy())
        result.update({
            "hand_pose_axis_angle": axis_angle,
            "hand_rot6d": hand_rot6d,
            "hand_valid_mask": torch.arange(self.max_frames) < valid_frames,
            "contact_valid_mask": self._pad_motion(contact_valid, self.max_frames),
            "contact_confidence": self._pad_motion(contact_confidence, self.max_frames),
            "betas": torch.from_numpy(np.asarray(shard["betas"][int(row)], dtype=np.float32).copy()),
            "gender": "male" if int(shard["gender"][int(row)]) == 0 else "female",
        })
        return result
