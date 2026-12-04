"""Paired Stage-1 rollout dataset for InterWeave Stage-2 training.

Each record contains a free-running Stage-1 prediction and its time-aligned
ground truth in *metric native229* space.  The dataset deliberately does not
run Stage-1 online: rollout generation is expensive and must be frozen so that
training is reproducible.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from models.motion_state import HOSIStateAdapter
ROLLOUT_SCHEMA = "interweave_stage2_rollout_v1"
UNIFIED_ROLLOUT_SCHEMA = "interweave_unified_stage1_rollout_v1"
ROLLOUT_SCHEMAS = frozenset((ROLLOUT_SCHEMA, UNIFIED_ROLLOUT_SCHEMA))
MANIFEST_SCHEMA = "interweave_stage2_manifest_v1"
GEOMETRY_SCHEMA = "interweave_stage2_geometry_v1"
STATE_SPACE = "metric_native229"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_geometry_collate(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate full-resolution SDFs once per unique scene/object.

    Motion tensors remain per sample. Large shared geometry volumes are
    stacked only once per unique identity and an index maps each sample back
    to its volume. This avoids materializing B identical 48 MB scene grids.
    """
    if not samples:
        raise ValueError("Cannot collate an empty Stage2 batch")

    volume_specs = (("scene", "scene_name"), ("object", "object_name"))
    volume_keys = {
        f"{prefix}_{suffix}"
        for prefix, _ in volume_specs
        for suffix in ("sdf", "sdf_centroid", "sdf_extents")
    }
    regular = [
        {key: value for key, value in sample.items() if key not in volume_keys}
        for sample in samples
    ]
    result = default_collate(regular)

    for prefix, identity_key in volume_specs:
        sdf_key = f"{prefix}_sdf"
        availability = [sdf_key in sample for sample in samples]
        if not any(availability):
            continue
        if not all(availability):
            raise ValueError(f"Mixed availability for {sdf_key} in one batch")

        unique_positions: List[int] = []
        identity_to_index: Dict[str, int] = {}
        sample_indices: List[int] = []
        for position, sample in enumerate(samples):
            identity = str(sample[identity_key])
            if identity not in identity_to_index:
                identity_to_index[identity] = len(unique_positions)
                unique_positions.append(position)
            sample_indices.append(identity_to_index[identity])

        for suffix in ("sdf", "sdf_centroid", "sdf_extents"):
            key = f"{prefix}_{suffix}"
            result[key] = torch.stack([samples[position][key] for position in unique_positions])
        result[f"{prefix}_sdf_index"] = torch.tensor(sample_indices, dtype=torch.long)

    return result


def metric_legacy232_to_native229(state: torch.Tensor) -> torch.Tensor:
    """Convert a clean metric legacy232 tensor to metric native229.

    The legacy tensor must already be denormalized.  In particular, joint and
    object translations must be in metres and rotations must be clean 6D/matrix
    representations.  This function must never be applied to noisy diffusion
    states.
    """
    if state.shape[-1] != 232:
        raise ValueError("Expected clean metric legacy232 state")
    return HOSIStateAdapter().legacy_to_internal(state)


def make_metric_native229(
    joints: torch.Tensor,
    global_rot_6d: torch.Tensor,
    object_translation: torch.Tensor,
    object_rotation_matrix: torch.Tensor,
    contacts: torch.Tensor,
) -> torch.Tensor:
    """Pack metric components and convert them to native229."""
    if joints.shape[-2:] != (28, 3):
        raise ValueError("joints must end in [28,3]")
    if global_rot_6d.shape[-2:] != (22, 6):
        raise ValueError("global_rot_6d must end in [22,6]")
    if object_translation.shape[-1] != 3:
        raise ValueError("object_translation must end in 3")
    if object_rotation_matrix.shape[-2:] != (3, 3):
        raise ValueError("object_rotation_matrix must end in [3,3]")
    if contacts.shape[-1] != 4:
        raise ValueError("contacts must end in 4")
    leading = joints.shape[:-2]
    for tensor, trailing in (
        (global_rot_6d, 2),
        (object_translation, 1),
        (object_rotation_matrix, 2),
        (contacts, 1),
    ):
        if tensor.shape[:-trailing] != leading:
            raise ValueError("All motion components must share leading dimensions")
    legacy = torch.cat(
        (
            joints.flatten(-2),
            global_rot_6d.flatten(-2),
            object_translation,
            object_rotation_matrix.flatten(-2),
            contacts,
        ),
        dim=-1,
    )
    return metric_legacy232_to_native229(legacy)


def save_rollout_record(
    path: str,
    *,
    stage1_state: torch.Tensor,
    target_state: torch.Tensor,
    sample_id: str,
    scene_name: str,
    split: str,
    object_rest_points: torch.Tensor,
    object_rest_normals: torch.Tensor,
    scene_points: torch.Tensor,
    scene_sdf: torch.Tensor,
    scene_sdf_centroid: torch.Tensor,
    scene_sdf_extents: torch.Tensor,
    object_sdf: torch.Tensor,
    object_sdf_centroid: torch.Tensor,
    object_sdf_extents: torch.Tensor,
    object_rotation_reference: Optional[torch.Tensor] = None,
    object_mask: bool = True,
    preserve_prefix_frames: int = 2,
    allow_overwrite: bool = False,
) -> None:
    """Atomically save one paired rollout after metric conversion.

    Call this at the end of Stage-1 inference. ``stage1_state`` must be the
    actual free-running output, not a teacher-forced reconstruction.
    """
    destination = os.path.realpath(os.path.expanduser(path))
    if os.path.exists(destination) and not allow_overwrite:
        raise FileExistsError(destination)
    stage1_state = torch.as_tensor(stage1_state, dtype=torch.float32).cpu()
    target_state = torch.as_tensor(target_state, dtype=torch.float32).cpu()
    if stage1_state.ndim != 2 or stage1_state.shape[-1] != 229:
        raise ValueError("stage1_state must be metric native229 [T,229]")
    if target_state.shape != stage1_state.shape:
        raise ValueError("target_state must match stage1_state")
    if stage1_state.shape[0] <= preserve_prefix_frames:
        raise ValueError("Rollout is too short for the preserved prefix")
    if not torch.allclose(
        stage1_state[:preserve_prefix_frames],
        target_state[:preserve_prefix_frames],
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("Stage1 rollout does not preserve the exact GT prefix")
    if split not in {"train", "val"}:
        raise ValueError("Stage2 records may only use train or val splits")
    record = {
        "schema": ROLLOUT_SCHEMA,
        "state_space": STATE_SPACE,
        "stage1_state": stage1_state,
        "target_state": target_state,
        "sample_id": str(sample_id),
        "scene_name": str(scene_name),
        "split": str(split),
        "object_rest_points": torch.as_tensor(object_rest_points, dtype=torch.float32).cpu(),
        "object_rest_normals": torch.as_tensor(object_rest_normals, dtype=torch.float32).cpu(),
        "scene_points": torch.as_tensor(scene_points, dtype=torch.float32).cpu(),
        "scene_sdf": torch.as_tensor(scene_sdf, dtype=torch.float32).cpu(),
        "scene_sdf_centroid": torch.as_tensor(scene_sdf_centroid, dtype=torch.float32).cpu(),
        "scene_sdf_extents": torch.as_tensor(scene_sdf_extents, dtype=torch.float32).cpu(),
        "object_sdf": torch.as_tensor(object_sdf, dtype=torch.float32).cpu(),
        "object_sdf_centroid": torch.as_tensor(object_sdf_centroid, dtype=torch.float32).cpu(),
        "object_sdf_extents": torch.as_tensor(object_sdf_extents, dtype=torch.float32).cpu(),
        "object_rotation_reference": torch.as_tensor(
            object_rotation_reference if object_rotation_reference is not None else torch.eye(3),
            dtype=torch.float32,
        ).cpu(),
        "object_mask": bool(object_mask),
        "preserve_prefix_frames": int(preserve_prefix_frames),
    }
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    temporary = destination + ".tmp"
    torch.save(record, temporary)
    os.replace(temporary, destination)


class Stage2RolloutDataset(Dataset):
    """Windowed, fail-closed dataset for paired Stage-1/GT records."""

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        max_frames: int = 64,
        window_stride: int = 32,
        object_points: int = 256,
        scene_points: int = 1024,
        preserve_prefix_frames: int = 2,
        expected_stage1_checkpoint_sha256: str = "",
        expected_sampler_type: str = "ddim",
        expected_sampler_steps: int = 50,
        excluded_scene_ids: Optional[Sequence[str]] = None,
        excluded_sample_ids: Optional[Sequence[str]] = None,
        require_scene_points: bool = True,
        require_scene_sdf: bool = True,
        require_object_sdf: bool = True,
        verify_record_hashes: bool = True,
        verify_geometry_hashes: bool = True,
        cache_size: int = 2,
        geometry_cache_size: int = 4,
        seed: int = 42,
        stable_object_sampling: bool = False,
    ) -> None:
        super().__init__()
        self.manifest_path = os.path.realpath(os.path.expanduser(manifest_path))
        self.manifest_dir = os.path.dirname(self.manifest_path)
        self.split = str(split)
        self.max_frames = int(max_frames)
        self.window_stride = int(window_stride)
        self.object_point_count = int(object_points)
        self.scene_point_count = int(scene_points)
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.require_scene_points = bool(require_scene_points)
        self.require_scene_sdf = bool(require_scene_sdf)
        self.require_object_sdf = bool(require_object_sdf)
        self.verify_record_hashes = bool(verify_record_hashes)
        self.verify_geometry_hashes = bool(verify_geometry_hashes)
        self.cache_size = max(int(cache_size), 0)
        self.geometry_cache_size = max(int(geometry_cache_size), 0)
        self.seed = int(seed)
        self.stable_object_sampling = bool(stable_object_sampling)
        self.epoch = 0
        self._cache = OrderedDict()
        self._geometry_cache = OrderedDict()
        self._stable_object_index_cache = {}
        self.verified_geometry_assets = 0

        if self.max_frames < self.preserve_prefix_frames + 1:
            raise ValueError("max_frames is too small for the preserved prefix")
        if self.window_stride <= 0 or self.window_stride > self.max_frames:
            raise ValueError("window_stride must be in [1,max_frames]")
        if not os.path.isfile(self.manifest_path):
            raise FileNotFoundError(self.manifest_path)
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self.manifest_sha256 = sha256_file(self.manifest_path)
        self._validate_manifest(
            expected_stage1_checkpoint_sha256,
            expected_sampler_type,
            expected_sampler_steps,
        )
        self.geometry_manifest, self.geometry_dir = self._load_geometry_manifest()

        excluded = set(str(item) for item in (excluded_scene_ids or []))
        excluded.update(str(item) for item in self.manifest.get("excluded_scene_ids", []))
        excluded_samples = set(str(item) for item in (excluded_sample_ids or []))
        excluded_samples.update(str(item) for item in self.manifest.get("excluded_sample_ids", []))
        self.records = []
        self.windows: List[Tuple[int, int, int]] = []
        for item in self.manifest.get("records", []):
            if str(item.get("split", "train")) != self.split:
                continue
            scene_name = str(item.get("scene_name", ""))
            if not scene_name:
                raise ValueError("Every manifest record requires scene_name")
            if scene_name in excluded:
                raise ValueError(
                    "Stage2 training manifest contains an excluded evaluation scene: "
                    + scene_name
                )
            sample_id = str(item.get("sample_id", ""))
            if not sample_id:
                raise ValueError("Every manifest record requires sample_id")
            if sample_id in excluded_samples:
                raise ValueError(
                    "Stage2 training manifest contains an excluded evaluation sample: "
                    + sample_id
                )
            record_path = str(item.get("path", ""))
            if not os.path.isabs(record_path):
                record_path = os.path.join(self.manifest_dir, record_path)
            record_path = os.path.realpath(record_path)
            if not os.path.isfile(record_path):
                raise FileNotFoundError(record_path)
            item = dict(item)
            item["resolved_path"] = record_path
            if self.verify_record_hashes:
                declared = str(item.get("sha256", ""))
                if not declared:
                    raise ValueError("verify_record_hashes requires record sha256 values")
                actual = sha256_file(record_path)
                if actual != declared:
                    raise ValueError("Rollout record hash mismatch: " + record_path)
            frames = int(item.get("num_frames", 0))
            if frames < self.preserve_prefix_frames + 1:
                raise ValueError("Rollout record is shorter than the required prefix")
            record_index = len(self.records)
            self.records.append(item)
            starts = list(range(0, max(frames - self.max_frames + 1, 1), self.window_stride))
            final_start = max(frames - self.max_frames, 0)
            if not starts or starts[-1] != final_start:
                starts.append(final_start)
            for start in starts:
                self.windows.append((record_index, start, min(start + self.max_frames, frames)))
        if not self.records or not self.windows:
            raise ValueError("No records found for split=" + self.split)

    def _validate_manifest(
        self,
        expected_checkpoint: str,
        expected_sampler_type: str,
        expected_sampler_steps: int,
    ) -> None:
        if self.manifest.get("schema") != MANIFEST_SCHEMA:
            raise ValueError("Unsupported Stage2 manifest schema")
        if self.manifest.get("state_space") != STATE_SPACE:
            raise ValueError("Stage2 rollout manifest must declare metric_native229")
        source = self.manifest.get("stage1", {})
        checkpoint_sha = str(source.get("checkpoint_sha256", ""))
        if len(checkpoint_sha) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_sha.lower()):
            raise ValueError("Manifest requires a valid Stage1 checkpoint SHA256")
        if expected_checkpoint and checkpoint_sha != expected_checkpoint:
            raise ValueError("Stage1 checkpoint SHA256 does not match the training contract")
        sampler = source.get("sampler", {})
        if str(sampler.get("type", "")).lower() != str(expected_sampler_type).lower():
            raise ValueError("Stage2 rollouts were produced by the wrong sampler type")
        if int(sampler.get("steps", -1)) != int(expected_sampler_steps):
            raise ValueError("Stage2 rollouts were produced with the wrong sampler step count")
        if not bool(source.get("free_running_after_prefix", False)):
            raise ValueError("Stage2 rollouts must be free-running after the GT prefix")
        if int(source.get("preserve_prefix_frames", -1)) != self.preserve_prefix_frames:
            raise ValueError("Stage2 manifest prefix length does not match the dataset contract")
        if not self.manifest.get("excluded_scene_ids") and not self.manifest.get(
            "excluded_sample_ids"
        ):
            raise ValueError("Formal Stage2 manifests require explicit evaluation holdouts")

    def _load_geometry_manifest(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        contract = self.manifest.get("geometry")
        if contract is None:
            return None, None
        if not isinstance(contract, dict):
            raise ValueError("Stage2 geometry contract must be an object")
        path = str(contract.get("manifest_path", ""))
        if not path:
            raise ValueError("Stage2 geometry contract requires manifest_path")
        if not os.path.isabs(path):
            path = os.path.join(self.manifest_dir, path)
        path = os.path.realpath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        declared = str(contract.get("sha256", ""))
        actual = sha256_file(path)
        if not declared or actual != declared:
            raise ValueError("Stage2 geometry manifest hash mismatch: " + path)
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("schema") != GEOMETRY_SCHEMA:
            raise ValueError("Unsupported Stage2 geometry manifest schema")
        if value.get("sdf_value_space") != "metric_meters":
            raise ValueError("Stage2 geometry SDF values must be metric_meters")
        sign = value.get("sdf_sign", {})
        if sign.get("free") != "positive" or sign.get("occupied") != "negative":
            raise ValueError("Stage2 geometry uses the wrong SDF sign convention")
        return value, os.path.dirname(path)

    def _geometry_entry(self, kind: str, name: str) -> Optional[Dict[str, Any]]:
        if self.geometry_manifest is None:
            return None
        entry = self.geometry_manifest.get(kind, {}).get(name)
        if entry is None:
            return None
        return dict(entry)

    def verify_shared_geometry_assets(self) -> int:
        """Verify every shared geometry payload exactly once in the parent rank."""
        if self.geometry_manifest is None:
            self.verified_geometry_assets = 0
            return 0
        specs = {
            "scenes": (
                ("sdf_path", "sdf_sha256"),
                ("scene_points_path", "scene_points_sha256"),
            ),
            "objects": (("sdf_path", "sdf_sha256"),),
        }
        verified = 0
        for kind, key_pairs in specs.items():
            for name, entry in sorted(self.geometry_manifest.get(kind, {}).items()):
                for path_key, hash_key in key_pairs:
                    relative = str(entry.get(path_key, ""))
                    if not relative:
                        continue
                    path = relative if os.path.isabs(relative) else os.path.join(
                        self.geometry_dir, relative
                    )
                    path = os.path.realpath(path)
                    if not os.path.isfile(path):
                        raise FileNotFoundError(path)
                    declared = str(entry.get(hash_key, ""))
                    if not declared or sha256_file(path) != declared:
                        raise ValueError(
                            f"Geometry asset hash mismatch: {kind}/{name}/{path_key}"
                        )
                    verified += 1
        self.verified_geometry_assets = verified
        return verified

    def _load_geometry_tensor(
        self,
        kind: str,
        name: str,
        entry: Dict[str, Any],
        path_key: str,
        hash_key: str,
    ) -> torch.Tensor:
        cache_key = (kind, name, path_key)
        if cache_key in self._geometry_cache:
            value = self._geometry_cache.pop(cache_key)
            self._geometry_cache[cache_key] = value
            return value
        relative = str(entry.get(path_key, ""))
        if not relative:
            raise ValueError(f"Geometry entry {kind}/{name} requires {path_key}")
        path = relative if os.path.isabs(relative) else os.path.join(self.geometry_dir, relative)
        path = os.path.realpath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if self.verify_geometry_hashes:
            declared = str(entry.get(hash_key, ""))
            if not declared or sha256_file(path) != declared:
                raise ValueError("Geometry asset hash mismatch: " + path)
        value = torch.from_numpy(
            np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        )
        if self.geometry_cache_size:
            self._geometry_cache[cache_key] = value
            while len(self._geometry_cache) > self.geometry_cache_size:
                self._geometry_cache.popitem(last=False)
        return value

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.windows)

    def _load_record(self, index: int) -> Dict[str, Any]:
        if index in self._cache:
            value = self._cache.pop(index)
            self._cache[index] = value
            return value
        record = torch.load(self.records[index]["resolved_path"], map_location="cpu")
        if not isinstance(record, dict) or record.get("schema") not in ROLLOUT_SCHEMAS:
            raise ValueError("Unsupported Stage2 rollout record")
        if record.get("state_space") != STATE_SPACE:
            raise ValueError("Rollout record is not metric_native229")
        self._validate_record(record, self.records[index])
        if self.cache_size:
            self._cache[index] = record
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return record

    def _validate_record(self, record: Dict, manifest_item: Dict) -> None:
        stage1_state = torch.as_tensor(record.get("stage1_state"))
        target_state = torch.as_tensor(record.get("target_state"))
        if stage1_state.ndim != 2 or stage1_state.shape[-1] != 229:
            raise ValueError("stage1_state must be [T,229]")
        if target_state.shape != stage1_state.shape:
            raise ValueError("target_state must match stage1_state")
        if int(manifest_item["num_frames"]) != stage1_state.shape[0]:
            raise ValueError("Manifest num_frames does not match rollout record")
        if int(record.get("preserve_prefix_frames", -1)) != self.preserve_prefix_frames:
            raise ValueError("Rollout record prefix length does not match the dataset contract")
        if not torch.allclose(
            stage1_state[: self.preserve_prefix_frames],
            target_state[: self.preserve_prefix_frames],
            atol=1e-5,
            rtol=1e-5,
        ):
            raise ValueError("Rollout record does not preserve the exact GT prefix")
        if not torch.isfinite(stage1_state).all() or not torch.isfinite(target_state).all():
            raise ValueError("Rollout states contain non-finite values")
        object_points = torch.as_tensor(record.get("object_rest_points"))
        object_normals = torch.as_tensor(record.get("object_rest_normals"))
        if object_points.ndim != 2 or object_points.shape[-1] != 3:
            raise ValueError("object_rest_points must be [K,3]")
        if object_normals.shape != object_points.shape:
            raise ValueError("object_rest_normals must match object_rest_points")
        scene_name = str(record.get("scene_name", manifest_item.get("scene_name", "")))
        object_name = str(record.get("object_name", manifest_item.get("object_name", "")))
        scene_entry = self._geometry_entry("scenes", scene_name)
        object_entry = self._geometry_entry("objects", object_name)
        if self.require_scene_points:
            if record.get("scene_points") is not None:
                scene_points = torch.as_tensor(record.get("scene_points"))
                if scene_points.ndim != 2 or scene_points.shape[-1] != 3:
                    raise ValueError("Formal Stage2 training requires scene_points [S,3]")
            elif scene_entry is None or not scene_entry.get("scene_points_path"):
                raise ValueError("Formal Stage2 training requires shared scene_points")
        if self.require_scene_sdf:
            if record.get("scene_sdf") is not None:
                sdf = torch.as_tensor(record.get("scene_sdf"))
                centroid = torch.as_tensor(record.get("scene_sdf_centroid"))
                extents = torch.as_tensor(record.get("scene_sdf_extents"))
                if sdf.ndim != 3 or centroid.shape != (3,) or extents.shape != (3,):
                    raise ValueError("Formal Stage2 training requires scene SDF, centroid and extents")
                if not torch.all(extents > 0):
                    raise ValueError("scene_sdf_extents must be positive")
            elif scene_entry is None or not scene_entry.get("sdf_path"):
                raise ValueError("Formal Stage2 training requires a shared scene SDF")
            if record.get("scene_sdf") is None:
                transform = record.get("canonical_to_world")
                if transform is None or torch.as_tensor(transform).shape != (4, 4):
                    raise ValueError(
                        "Shared world-frame scene SDF requires canonical_to_world [4,4]"
                    )
        if self.require_object_sdf:
            if record.get("object_sdf") is not None:
                sdf = torch.as_tensor(record.get("object_sdf"))
                centroid = torch.as_tensor(record.get("object_sdf_centroid"))
                extents = torch.as_tensor(record.get("object_sdf_extents"))
                if sdf.ndim != 3 or centroid.shape != (3,) or extents.shape != (3,):
                    raise ValueError("Formal Stage2 training requires object SDF, centroid and extents")
                if not torch.all(extents > 0):
                    raise ValueError("object_sdf_extents must be positive")
            elif object_entry is None or not object_entry.get("sdf_path"):
                raise ValueError("Formal Stage2 training requires a shared object SDF")

    @staticmethod
    def _pad_motion(value: torch.Tensor, length: int) -> torch.Tensor:
        if value.shape[0] == length:
            return value
        if value.shape[0] <= 0:
            raise ValueError("Cannot pad an empty motion")
        padding = value[-1:].expand(length - value.shape[0], *value.shape[1:])
        return torch.cat((value, padding), dim=0)

    def _sample_indices(self, size: int, count: int, sample_index: int) -> torch.Tensor:
        if size <= 0:
            raise ValueError("Cannot sample an empty point set")
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1000003 + sample_index * 9176)
        if size >= count:
            indices = torch.randperm(size, generator=generator)[:count]
        else:
            repeats = (count + size - 1) // size
            indices = torch.arange(size).repeat(repeats)[:count]
        return indices

    def _sample_points(self, value: torch.Tensor, count: int, sample_index: int) -> torch.Tensor:
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.ndim != 2 or value.shape[-1] != 3 or value.shape[0] == 0:
            raise ValueError("Point sets must be non-empty [N,3]")
        indices = self._sample_indices(value.shape[0], count, sample_index)
        return value.index_select(0, indices)

    @staticmethod
    def _farthest_point_indices(value: torch.Tensor, count: int) -> torch.Tensor:
        """Deterministic CPU FPS used when surface IDs must persist across windows."""
        if value.ndim != 2 or value.shape[-1] != 3 or value.shape[0] == 0:
            raise ValueError("Point sets must be non-empty [N,3]")
        unique_count = min(int(count), int(value.shape[0]))
        centered = value - value.mean(dim=0, keepdim=True)
        selected = [int(centered.square().sum(dim=-1).argmax())]
        minimum = torch.full((value.shape[0],), float("inf"), dtype=value.dtype)
        for _ in range(1, unique_count):
            current = value[selected[-1]]
            minimum = torch.minimum(
                minimum, (value - current).square().sum(dim=-1)
            )
            selected.append(int(minimum.argmax()))
        result = torch.tensor(selected, dtype=torch.long)
        if unique_count < count:
            repeats = (int(count) + unique_count - 1) // unique_count
            result = result.repeat(repeats)[: int(count)]
        return result

    def _object_indices(
        self, value: torch.Tensor, count: int, sample_index: int, record_index: int
    ) -> torch.Tensor:
        if not self.stable_object_sampling:
            return self._sample_indices(value.shape[0], count, sample_index)
        object_name = str(self.records[record_index].get("object_name", ""))
        identity = object_name if object_name else f"record:{record_index}"
        key = (identity, int(value.shape[0]), int(count))
        indices = self._stable_object_index_cache.get(key)
        if indices is None:
            indices = self._farthest_point_indices(value, count)
            self._stable_object_index_cache[key] = indices
        return indices

    def __getitem__(self, index: int) -> Dict:
        record_index, start, end = self.windows[index]
        record = self._load_record(record_index)
        stage1_state = torch.as_tensor(record["stage1_state"], dtype=torch.float32)[start:end]
        target_state = torch.as_tensor(record["target_state"], dtype=torch.float32)[start:end]
        seq_length = int(end - start)
        stage1_state = self._pad_motion(stage1_state, self.max_frames)
        target_state = self._pad_motion(target_state, self.max_frames)
        valid_mask = torch.arange(self.max_frames) < seq_length

        object_points_full = torch.as_tensor(record["object_rest_points"], dtype=torch.float32)
        object_normals_full = torch.as_tensor(record["object_rest_normals"], dtype=torch.float32)
        selected_indices = self._object_indices(
            object_points_full, self.object_point_count, index, record_index
        )
        sampled = object_points_full.index_select(0, selected_indices)
        object_normals = object_normals_full.index_select(0, selected_indices)
        scene_name = str(record.get("scene_name", self.records[record_index]["scene_name"]))
        object_name = str(record.get("object_name", self.records[record_index].get("object_name", "")))
        canonical_to_world = torch.as_tensor(
            record.get("canonical_to_world", torch.eye(4)), dtype=torch.float32
        )
        scene_entry = self._geometry_entry("scenes", scene_name)
        object_entry = self._geometry_entry("objects", object_name)

        scene_points = None
        if record.get("scene_points") is not None:
            scene_points = self._sample_points(
                record["scene_points"], self.scene_point_count, index + 100000
            )
        elif scene_entry is not None and scene_entry.get("scene_points_path"):
            scene_points_world = self._load_geometry_tensor(
                "scenes",
                scene_name,
                scene_entry,
                "scene_points_path",
                "scene_points_sha256",
            )
            scene_points_world = self._sample_points(
                scene_points_world, self.scene_point_count, index + 100000
            )
            rotation = canonical_to_world[:3, :3]
            translation = canonical_to_world[:3, 3]
            scene_points = (scene_points_world - translation) @ rotation

        result = {
            "stage1_state": stage1_state,
            "target_state": target_state,
            "seq_length": torch.tensor(seq_length, dtype=torch.long),
            "valid_mask": valid_mask,
            "object_rest_points": sampled,
            "object_rest_normals": object_normals,
            "object_rotation_reference": torch.as_tensor(
                record.get("object_rotation_reference", torch.eye(3)), dtype=torch.float32
            ),
            "object_mask": torch.tensor(bool(record.get("object_mask", True))),
            "sample_id": str(record.get("sample_id", self.records[record_index].get("sample_id", record_index))),
            "scene_name": scene_name,
            "object_name": object_name,
            "canonical_to_world": canonical_to_world,
            "window_start": torch.tensor(start, dtype=torch.long),
        }
        if scene_points is not None:
            result["scene_points"] = scene_points
        if record.get("scene_sdf") is not None:
            result.update(
                {
                    "scene_sdf": torch.as_tensor(record["scene_sdf"], dtype=torch.float32),
                    "scene_sdf_centroid": torch.as_tensor(
                        record["scene_sdf_centroid"], dtype=torch.float32
                    ),
                    "scene_sdf_extents": torch.as_tensor(
                        record["scene_sdf_extents"], dtype=torch.float32
                    ),
                }
            )
        elif scene_entry is not None and scene_entry.get("sdf_path"):
            result.update(
                {
                    "scene_sdf": self._load_geometry_tensor(
                        "scenes", scene_name, scene_entry, "sdf_path", "sdf_sha256"
                    ),
                    "scene_sdf_centroid": torch.as_tensor(
                        scene_entry["sdf_centroid"], dtype=torch.float32
                    ),
                    "scene_sdf_extents": torch.as_tensor(
                        scene_entry["sdf_extents"], dtype=torch.float32
                    ),
                }
            )
        if record.get("object_sdf") is not None:
            result.update(
                {
                    "object_sdf": torch.as_tensor(record["object_sdf"], dtype=torch.float32),
                    "object_sdf_centroid": torch.as_tensor(
                        record["object_sdf_centroid"], dtype=torch.float32
                    ),
                    "object_sdf_extents": torch.as_tensor(
                        record["object_sdf_extents"], dtype=torch.float32
                    ),
                }
            )
        elif object_entry is not None and object_entry.get("sdf_path"):
            result.update(
                {
                    "object_sdf": self._load_geometry_tensor(
                        "objects", object_name, object_entry, "sdf_path", "sdf_sha256"
                    ),
                    "object_sdf_centroid": torch.as_tensor(
                        object_entry["sdf_centroid"], dtype=torch.float32
                    ),
                    "object_sdf_extents": torch.as_tensor(
                        object_entry["sdf_extents"], dtype=torch.float32
                    ),
                }
            )
        return result
