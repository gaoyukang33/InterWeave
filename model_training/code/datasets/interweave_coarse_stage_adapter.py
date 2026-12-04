"""CoarseStage-compatible adapter for the unified InterWeave Stage-1 dataset.

The unified dataset owns sample discovery and all per-window arrays.  This
adapter deliberately keeps CoarseStage's public normalization, FK and voxel-query
API so the sampler/model code does not need a second perception stack.
"""

from __future__ import annotations

import importlib
import hashlib
from collections import OrderedDict
from pathlib import Path
import sys
from typing import Dict
import json

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from datasets.coarse_dataset import CoarseStageDataset
from datasets.utils import get_smpl_parents


SOURCE_IDS = {"lingo": 0, "trumans": 1, "omomo": 2, "omomo_occ": 2}
SOURCE_LOSS_NAMES = ("motion", "scene", "object", "contact", "hand_pose")

# Unified sequences deliberately store native SMPL-X rotations in their
# metric-Y-up frame.  CoarseStage, however, was trained with a historical state
# convention in which every global joint frame carries this fixed local-basis
# change.  The inference path removes that basis change before calling SMPL-X.
# Keeping the conversion here makes the on-disk unified dataset model-agnostic
# while presenting exactly the same rotation contract as the legacy loader.
COARSE_STAGE_LEGACY_ROTATION_FRAME = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)


def _rotation_6d_to_matrix(value):
    """NumPy equivalent of PyTorch3D's row-wise 6D rotation conversion."""
    value = np.asarray(value, dtype=np.float32)
    first = value[..., :3]
    second = value[..., 3:6]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-2).astype(np.float32)


def _matrix_to_rotation_6d(value):
    value = np.asarray(value, dtype=np.float32)
    return value[..., :2, :].reshape(*value.shape[:-2], 6).astype(np.float32)


def to_coarse_stage_legacy_rotation_contract(global_rot_6d, rest_offsets=None):
    """Map native Y-up frames to the rotation/offset contract used by CoarseStage.

    For column-vector FK, ``G_legacy = G_native @ T`` and
    ``o_legacy = T.T @ o_native``.  Offsets are stored as row vectors, hence
    the NumPy expression ``o_native @ T`` below.  Their product is invariant:
    ``G_legacy @ o_legacy == G_native @ o_native``.
    """
    native_matrices = _rotation_6d_to_matrix(global_rot_6d)
    legacy_matrices = native_matrices @ COARSE_STAGE_LEGACY_ROTATION_FRAME
    legacy_rot_6d = _matrix_to_rotation_6d(legacy_matrices)
    if rest_offsets is None:
        return legacy_rot_6d
    legacy_offsets = (
        np.asarray(rest_offsets, dtype=np.float32)
        @ COARSE_STAGE_LEGACY_ROTATION_FRAME
    ).astype(np.float32)
    return legacy_rot_6d, legacy_offsets


def legacy_heading_recanonicalization(global_rot_6d):
    """Return the legacy-frame yaw shift and recanonicalized rotations.

    The unified reader removes heading while rotations are still in the native
    SMPL-X basis.  CoarseStage historically changes the joint-frame basis first
    and removes heading afterwards.  Those operations do not commute.  This
    residual legacy-frame yaw makes the adapter exactly follow the historical
    ordering without changing the model-agnostic files on disk.
    """
    matrices = _rotation_6d_to_matrix(global_rot_6d)
    root = matrices[0, 0]
    yaw = Rotation.from_matrix(root).as_euler("zxy")[2]
    shift = Rotation.from_euler("zxy", [0.0, 0.0, -yaw]).as_matrix().astype(
        np.float32
    )
    recanonicalized = shift[None, None] @ matrices
    return shift, _matrix_to_rotation_6d(recanonicalized)


def plain_text_before_metadata(text):
    """Return the natural-language portion of an OMOMO metadata caption."""
    return str(text).split("#", 1)[0].strip()


def world_origin_in_canonical(legacy_mat):
    """Match legacy inference: transform world [0,0,0] into the local frame."""
    legacy_mat = np.asarray(legacy_mat, dtype=np.float32)
    return ((-legacy_mat[:3, 3]) @ legacy_mat[:3, :3]).astype(np.float32)


def _load_unified_reader(root: Path):
    """Load the dataset-local reader without making the dataset a package."""
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    module = importlib.import_module("reader")
    return module.InterWeaveStage1Dataset


class InterWeaveCoarseStageAdapter(CoarseStageDataset):
    """Read unified samples while preserving CoarseStage's model-facing API.

    ``CoarseStageDataset.__init__`` is intentionally not called: it expects the
    legacy monolithic arrays and eagerly materializes the full scene bank on a
    GPU.  Normalization/FK methods are inherited, while occupancy is queried
    lazily one scene at a time.
    """

    def __init__(
        self,
        root,
        device,
        mesh_grid,
        batch_size,
        step,
        nb_voxels,
        split="train",
        train=True,
        load_scene=True,
        load_language=True,
        load_pelvis_goal=True,
        load_scene_goal=True,
        load_object_goal=True,
        use_random_frame_bps=False,
        use_object_keypoints=True,
        max_window_size=16,
        use_pi=True,
        vis=False,
        start_type="stand",
        random_text=True,
        seed=0,
        progress_jitter=5,
        scene_device_cache_size=4,
        nearest_free_cache_size=1,
        scene_goal_policy="legacy_world_origin",
        omomo_text_policy="plain_clip_overlay",
        plain_text_overlay=None,
        **kwargs,
    ):
        self.root = Path(root).resolve()
        reader_cls = _load_unified_reader(self.root)
        self.unified = reader_cls(
            self.root,
            split=split,
            as_torch=False,
            random_text=random_text,
            seed=seed,
        )

        self.folder = str(self.root)
        self.device = device
        self.train = bool(train)
        self.load_scene = bool(load_scene)
        self.load_language = bool(load_language)
        self.load_pelvis_goal = bool(load_pelvis_goal)
        self.load_scene_goal = bool(load_scene_goal)
        self.load_object_goal = bool(load_object_goal)
        self.use_random_frame_bps = bool(use_random_frame_bps)
        self.use_object_keypoints = bool(use_object_keypoints)
        self.use_pi = bool(use_pi)
        self.vis = bool(vis)
        self.start_type = start_type
        self.max_window_size = int(max_window_size)
        self.step = int(step)
        self.batch_size = int(batch_size)
        self.mesh_grid = list(mesh_grid)
        self.nb_voxels = list(nb_voxels)
        self.seed = int(seed)
        self.progress_jitter = int(progress_jitter)
        self.scene_device_cache_size = max(1, int(scene_device_cache_size))
        self.nearest_free_cache_size = max(1, int(nearest_free_cache_size))

        self.scene_goal_policy = str(scene_goal_policy)
        if self.scene_goal_policy not in {
            "legacy_world_origin",
            "contact_or_pelvis",
        }:
            raise ValueError(
                "scene_goal_policy must be legacy_world_origin or contact_or_pelvis"
            )

        self.omomo_text_policy = str(omomo_text_policy)
        if self.omomo_text_policy not in {"plain_clip_overlay", "unified_metadata"}:
            raise ValueError(
                "omomo_text_policy must be plain_clip_overlay or unified_metadata"
            )
        self._plain_text_features = None
        self._plain_text_to_index = None
        if self.omomo_text_policy == "plain_clip_overlay":
            if plain_text_overlay is None:
                raise ValueError(
                    "plain_text_overlay is required for plain_clip_overlay policy"
                )
            overlay = Path(plain_text_overlay).resolve()
            feature_path = overlay / "text_features.npy"
            index_path = overlay / "text_to_index.json"
            if not feature_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(
                    "plain OMOMO text overlay is incomplete: "
                    f"{feature_path}, {index_path}"
                )
            self._plain_text_features = np.load(feature_path, mmap_mode="r")
            self._plain_text_to_index = json.loads(
                index_path.read_text(encoding="utf-8")
            )

        if self.max_window_size != 16 or self.step != 3:
            raise ValueError(
                "The unified Stage-1 windows are fixed at 16 frames with step=3"
            )

        # Legacy CoarseStage training samples one BPS/object-rotation reference
        # uniformly from the complete source motion, rather than restricting
        # it to the current 48-frame window.  The unified dataset keeps an
        # optional contiguous per-sequence BPS store for the same policy.  A
        # deterministic (seed, epoch, sample) hash makes the augmentation
        # independent of DataLoader worker scheduling and DDP rank timing.
        self._sequence_bps_data = None
        self._sequence_bps_entries = None
        if self.use_random_frame_bps:
            self._load_sequence_bps_store()

        norm = np.asarray(self.unified.norm, dtype=np.float32)
        self.min, self.max, self.obj_min, self.obj_max = norm
        # Keep the Dataset picklable/CPU-only for DataLoader workers. The
        # inherited API is preserved below with per-input-device conversion.
        self.min_torch = torch.as_tensor(self.min)
        self.max_torch = torch.as_tensor(self.max)
        self.obj_min_torch = torch.as_tensor(self.obj_min)
        self.obj_max_torch = torch.as_tensor(self.obj_max)

        self.parents_22 = get_smpl_parents(use_joints24=False)
        self.parents_24 = get_smpl_parents(use_joints24=True)

        # Exact CoarseStage scene coordinate convention: [xmin,ymin,zmin,
        # xmax,ymax,zmax,nx,ny,nz].  Occupancies remain mmap-backed on CPU.
        self.scene_grid_np = np.asarray(
            [-3, 0, -4, 3, 2, 4, 300, 100, 400], dtype=np.float32
        )
        self.scene_grid_torch = torch.as_tensor(
            self.scene_grid_np
        )
        self.scene_name = self.unified.scene_ids
        self.scene_dict = self.unified.scene_to_flag
        self._scene_cpu_cache: Dict[int, torch.Tensor] = {}
        self._scene_device_cache: Dict[str, OrderedDict[int, torch.Tensor]] = {}
        self._nearest_free_cpu_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self):
        return len(self.unified)

    def set_epoch(self, epoch):
        self.unified.set_epoch(epoch)

    def set_test_scene(self, scene_name):
        """Retain the legacy API; unified samples already carry scene IDs."""
        self.test_scene_name = str(scene_name)

    def __getstate__(self):
        """Keep the 30 GiB sequence-BPS mmap out of spawn pickles.

        Both the eight DDP ranks and their DataLoader workers are created with
        ``multiprocessing.spawn``.  NumPy memmaps are not safely cheap to pass
        through that boundary: pickling can materialize the mapped array in
        every child.  Persist only the small dataset contract and reopen the
        read-only mapping inside each child process.
        """
        state = self.__dict__.copy()
        state["_sequence_bps_data"] = None
        state["_sequence_bps_entries"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.use_random_frame_bps:
            self._load_sequence_bps_store()

    @staticmethod
    def _file_sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_sequence_bps_store(self):
        index_path = self.root / "bps/sequence_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                "use_random_frame_bps=true requires the full-sequence BPS "
                f"store, but {index_path} is missing; run "
                "precompute_interweave_sequence_bps.py first"
            )
        contract = json.loads(index_path.read_text(encoding="utf-8"))
        if not bool(contract.get("complete", False)):
            raise ValueError(f"full-sequence BPS store is incomplete: {index_path}")
        manifest_path = self.root / "manifest.jsonl"
        expected_manifest = contract.get("manifest_sha256")
        actual_manifest = self._file_sha256(manifest_path)
        if expected_manifest != actual_manifest:
            raise ValueError(
                "stale full-sequence BPS contract: manifest hash mismatch "
                f"({expected_manifest} != {actual_manifest})"
            )
        data_contract = contract.get("data", {})
        relative_path = data_contract.get("relative_path")
        if not relative_path:
            raise ValueError("full-sequence BPS contract has no data path")
        data = np.load(self.root / relative_path, mmap_mode="r")
        expected_shape = tuple(int(value) for value in data_contract.get("shape", ()))
        if data.shape != expected_shape or data.dtype != np.float32:
            raise ValueError(
                "full-sequence BPS data shape/dtype mismatch: "
                f"{data.shape}/{data.dtype} vs {expected_shape}/float32"
            )
        entries = contract.get("sequences", {})
        if not isinstance(entries, dict) or not entries:
            raise ValueError("full-sequence BPS contract has no sequence entries")
        self._sequence_bps_data = data
        self._sequence_bps_entries = entries

    def _bps_reference_frame(
        self, index, sequence_id, sequence_length, draw_id=0
    ):
        if sequence_length <= 0:
            raise ValueError(f"invalid BPS source length: {sequence_length}")
        payload = (
            f"interweave-bps-v1|{self.seed}|{self.unified.epoch}|"
            f"{int(index)}|{int(draw_id)}|{sequence_id}"
        ).encode("utf-8")
        value = int.from_bytes(
            hashlib.blake2b(payload, digest_size=8).digest(), "little"
        )
        return value % int(sequence_length)

    def _apply_random_bps_reference(self, sample, index, draw_id=0):
        if not bool(sample["is_object"]):
            sample["bps_reference_frame"] = np.int64(-1)
            return
        window = self.unified.windows[index]
        relative_path = str(window["sequence_path"])
        try:
            entry = self._sequence_bps_entries[relative_path]
        except KeyError as error:
            raise KeyError(
                f"full-sequence BPS entry is missing for {relative_path}"
            ) from error
        sequence_length = int(entry["length"])
        reference_frame = self._bps_reference_frame(
            index, window["sequence_id"], sequence_length, draw_id=draw_id
        )
        offset = int(entry["offset"])
        sample["obj_bps_data"] = np.asarray(
            self._sequence_bps_data[offset + reference_frame], dtype=np.float32
        )[None].copy()

        start = int(window["start"])
        end = int(window["end"])
        step = int(window["step"])
        with np.load(self.root / relative_path, mmap_mode="r") as sequence:
            object_rotations = sequence["object_rotmat"]
            if int(object_rotations.shape[0]) != sequence_length:
                raise ValueError(
                    f"BPS/source length mismatch for {relative_path}: "
                    f"{sequence_length} vs {object_rotations.shape[0]}"
                )
            reference = np.asarray(
                object_rotations[reference_frame], dtype=np.float32
            ).copy()
            sampled = np.asarray(
                object_rotations[start:end:step], dtype=np.float32
            ).copy()
        # Keep BPS and the relative object-rotation condition on the exact same
        # full-motion reference frame, matching legacy CoarseStage __getitem__.
        sample["obj_rot_mat_ref"] = reference
        sample["object_rot_mat"] = (
            sampled @ reference.T
        ).astype(np.float32)
        sample["bps_reference_frame"] = np.int64(reference_frame)

    def normalize_torch(self, data, is_object=False):
        shape = data.shape
        flattened = data.reshape(-1, 3)
        if is_object:
            minimum = self.obj_min_torch.to(flattened.device)
            maximum = self.obj_max_torch.to(flattened.device)
        else:
            minimum = self.min_torch.to(flattened.device)
            maximum = self.max_torch.to(flattened.device)
        return (-1.0 + 2.0 * (flattened - minimum) / (maximum - minimum)).reshape(shape)

    def denormalize_torch(self, data, is_object=False):
        shape = data.shape
        flattened = data.reshape(-1, 3)
        if is_object:
            minimum = self.obj_min_torch.to(flattened.device)
            maximum = self.obj_max_torch.to(flattened.device)
        else:
            minimum = self.min_torch.to(flattened.device)
            maximum = self.max_torch.to(flattened.device)
        return ((flattened + 1.0) * (maximum - minimum) / 2.0 + minimum).reshape(shape)

    @staticmethod
    def _legacy_mat(sample):
        """Repair the reader's duplicated rotation block into a strict 4x4."""
        raw = np.asarray(sample["mat"], dtype=np.float32)
        result = np.eye(4, dtype=np.float32)
        result[:3, :3] = raw[:3, :3]
        result[:3, 3] = raw[:3, 3]
        return result

    def _final_object_goal(self, window, legacy_mat):
        if not window["has_object"]:
            return np.zeros(3, dtype=np.float32)
        with np.load(self.root / window["sequence_path"], allow_pickle=True) as data:
            # CoarseStage conditions on ``end_range - 4`` rather than the very
            # last frame. Keep that exact horizon for checkpoint parity.
            goal_index = max(0, int(data["object_trans"].shape[0]) - 4)
            world_goal = np.asarray(data["object_trans"][goal_index], dtype=np.float32)
        origin = legacy_mat[:3, 3]
        # legacy_mat rotation maps canonical column vectors back to world;
        # row-vector world->canonical therefore right-multiplies by the same R.
        return ((world_goal - origin) @ legacy_mat[:3, :3]).astype(np.float32)

    @staticmethod
    def _scene_goal(sample, pelvis_goal):
        labels = np.asarray(sample["contact_label"], dtype=np.float32)
        valid = np.asarray(sample["contact_valid_mask"], dtype=bool)
        hand_contact = (labels[:, :2] > 0.5) & valid[:, :2]
        indices = np.argwhere(hand_contact)
        if indices.size:
            frame, hand = indices[0]
            joint_index = 24 if hand == 0 else 26
            return np.asarray(
                sample["joints_canonical"][frame, joint_index], dtype=np.float32
            )
        return pelvis_goal.copy()

    @staticmethod
    def _legacy_is_loco(text):
        """Match CoarseStage goal routing; object presence is an independent flag."""
        text = str(text).lower()
        return not ("sit down" in text or "lie down" in text)

    def _apply_omomo_text_policy(self, sample):
        if str(sample["source"]) not in {"omomo", "omomo_occ"}:
            return
        if self.omomo_text_policy != "plain_clip_overlay":
            return
        text = plain_text_before_metadata(sample["text"])
        try:
            feature_index = int(self._plain_text_to_index[text])
        except KeyError as error:
            raise KeyError(
                f"plain OMOMO caption is missing from text overlay: {text!r}"
            ) from error
        feature = np.asarray(
            self._plain_text_features[feature_index], dtype=np.float32
        ).reshape(1, -1).copy()
        feature /= np.maximum(np.linalg.norm(feature, axis=1, keepdims=True), 1e-8)
        sample["text"] = text
        sample["text_clip_embedding"] = feature

    def __getitem__(self, index):
        draw_id = 0
        if isinstance(index, (tuple, list)):
            if len(index) != 2:
                raise ValueError(f"unexpected composite dataset index: {index}")
            index, draw_id = int(index[0]), int(index[1])
        else:
            index = int(index)
        sample = self.unified[index]
        if self.use_random_frame_bps:
            self._apply_random_bps_reference(sample, index, draw_id=draw_id)
        else:
            sample["bps_reference_frame"] = np.int64(
                int(self.unified.windows[index]["start"])
                if bool(sample["is_object"])
                else -1
            )
        self._apply_omomo_text_policy(sample)
        # The unified artifact stores native metric-Y-up SMPL-X rotations,
        # whereas the inherited CoarseStage FK/reconstruction API expects its
        # historical global-frame basis.  Convert both sampled/full-rate
        # targets and the paired rest offsets at the adapter boundary.  Then
        # apply the residual legacy-frame heading shift to every model-facing
        # canonical coordinate below; this reproduces CoarseStage's operation
        # order while keeping the on-disk unified artifact model-agnostic.
        sample["global_rot_6d"], sample["rest_human_offsets"] = (
            to_coarse_stage_legacy_rotation_contract(
                sample["global_rot_6d"], sample["rest_human_offsets"]
            )
        )
        sample["global_rot_6d_gt"] = to_coarse_stage_legacy_rotation_contract(
            sample["global_rot_6d_gt"]
        )
        legacy_shift, sample["global_rot_6d"] = (
            legacy_heading_recanonicalization(sample["global_rot_6d"])
        )
        # Use the same shift for full-rate targets so sampled and GT rotations
        # remain frame-identical at every third frame.
        full_matrices = _rotation_6d_to_matrix(sample["global_rot_6d_gt"])
        sample["global_rot_6d_gt"] = _matrix_to_rotation_6d(
            legacy_shift[None, None] @ full_matrices
        )

        # Rotate every model-facing metric canonical coordinate by the same
        # residual yaw.  World-space supervision and object-relative rotations
        # deliberately remain untouched.
        sample["joints_canonical"] = (
            np.asarray(sample["joints_canonical"], dtype=np.float32)
            @ legacy_shift.T
        ).astype(np.float32)
        human_min = self.min.reshape(1, 1, 3)
        human_max = self.max.reshape(1, 1, 3)
        sample["joints"] = (
            2.0
            * (sample["joints_canonical"] - human_min)
            / (human_max - human_min)
            - 1.0
        ).reshape(len(sample["joints_canonical"]), -1).astype(np.float32)

        if bool(sample["is_object"]):
            object_min = self.obj_min.reshape(1, 3)
            object_max = self.obj_max.reshape(1, 3)
            object_metric = (
                (np.asarray(sample["object_trans"], dtype=np.float32) + 1.0)
                * (object_max - object_min)
                / 2.0
                + object_min
            )
            object_metric = (object_metric @ legacy_shift.T).astype(np.float32)
            sample["object_trans"] = (
                2.0 * (object_metric - object_min) / (object_max - object_min) - 1.0
            ).astype(np.float32)

        window = self.unified.windows[index]
        mat = self._legacy_mat(sample)
        # If p_new = p_old @ S.T, then R_new = R_old @ S.T preserves
        # world = p_new @ R_new.T + origin for the reader's row-vector API.
        mat[:3, :3] = mat[:3, :3] @ legacy_shift.T
        sample["mat"] = mat
        pelvis_goal = np.asarray(
            sample["joints_canonical"][-1, 0], dtype=np.float32
        ).copy()
        pelvis_goal[1] = 0.0
        sample["pelvis_goal"] = pelvis_goal
        if self.scene_goal_policy == "legacy_world_origin":
            # Do not condition on future GT contact. Long-task inference has
            # only the scene/world origin available and uses this exact value.
            scene_goal = world_origin_in_canonical(mat)
        else:
            scene_goal = self._scene_goal(sample, pelvis_goal)
        object_goal = self._final_object_goal(window, mat)

        start = int(window["start"])
        end = int(window["end"])
        with np.load(self.root / window["sequence_path"], mmap_mode="r") as data:
            sequence_len = int(data["joints"].shape[0])
        source = str(sample["source"])
        if source == "trumans":
            # Each TRUMANS row is one action-centred training task. Absolute
            # progress in the long multi-action recording is unrelated to its
            # caption and can be thousands of frames. Treat the selected
            # 48-frame action window as a standalone task instead.
            seg_len = self.max_window_size * self.step
            base_pi = 0
            need_pi = False
        else:
            seg_len = sequence_len
            base_pi = start
            need_pi = bool(self.use_pi and (start > 0 or end < seg_len))
        has_object = bool(sample["is_object"])
        has_scene = bool(sample["has_scene"])

        # Stable source-level capability vector:
        # [motion, scene, object, contact, hand_pose].  Named scalar aliases
        # below are what the Stage-1 loss consumes.
        source_loss_mask = np.asarray(
            [
                1.0,
                float(sample["scene_loss_mask"]),
                float(sample["object_loss_mask"]),
                float(sample["contact_loss_mask"]),
                float(sample["hand_pose_loss_mask"]),
            ],
            dtype=np.float32,
        )

        # Reproduce CoarseStage's +/-5-frame progress augmentation, but make it
        # deterministic per (epoch, sample) so resumed DDP runs are stable.
        pi = base_pi
        if self.train and self.progress_jitter > 0:
            rng = np.random.default_rng(
                self.seed + self.unified.epoch * len(self) + int(index)
            )
            if need_pi:
                pi = max(0, pi + int(rng.integers(-self.progress_jitter, self.progress_jitter)))
            else:
                max_start = max(0, seg_len - self.max_window_size * self.step)
                pi = int(rng.integers(0, max_start + 1)) if max_start else 0

        # TRUMANS contains reliable wrists/feet, but its two synthetic palm
        # markers do not follow the 24-joint FK chain used by CoarseStage.
        fk_valid_mask = np.ones(8, dtype=bool)
        if source == "trumans":
            fk_valid_mask[2:4] = False

        sample.update(
            {
                "mat": mat,
                # Nine legacy CoarseStage compatibility fields.
                "scene_goal": scene_goal,
                "object_goal": object_goal,
                "need_scene": np.bool_(has_scene),
                "need_pelvis_dir": np.bool_(True),
                "pi": np.int64(pi),
                "need_pi": np.bool_(need_pi),
                "is_loco": np.bool_(self._legacy_is_loco(sample["text"])),
                "seg_len": np.int64(seg_len),
                "end_pi": np.int64(
                    min(pi + self.max_window_size * self.step, seg_len)
                ),
                # Source/capability loss routing.
                "source_id": np.int64(SOURCE_IDS.get(str(sample["source"]), -1)),
                "source_loss_mask": source_loss_mask,
                "motion_loss_mask": np.float32(1.0),
                "fk_valid_mask": fk_valid_mask,
            }
        )
        return sample

    def _scene_cpu(self, scene_flag):
        scene_flag = int(scene_flag)
        cached = self._scene_cpu_cache.get(scene_flag)
        if cached is None:
            scene_id = self.unified.scene_ids[scene_flag]
            scene_path = self.root / self.unified.scene_index[scene_id]["relative_path"]
            # Copy-on-write mmap is writable from Torch's perspective but does
            # not allocate the full scene unless a write actually occurs.
            occupancy = np.load(scene_path, mmap_mode="c")
            cached = torch.from_numpy(occupancy)
            self._scene_cpu_cache[scene_flag] = cached
        return cached

    def _scene_on_device(self, scene_flag, device):
        device = torch.device(device)
        if device.type == "cpu":
            return self._scene_cpu(scene_flag)
        per_device = self._scene_device_cache.setdefault(str(device), OrderedDict())
        key = int(scene_flag)
        cached = per_device.get(key)
        if cached is None:
            # Lazy population happens in the DDP process after DataLoader
            # workers start. Each scene is transferred at most once per GPU.
            cached = self._scene_cpu(scene_flag).to(device, non_blocking=True)
            per_device[key] = cached
            while len(per_device) > self.scene_device_cache_size:
                per_device.popitem(last=False)
        else:
            per_device.move_to_end(key)
        return cached

    def _voxel_indices(self, points):
        grid = self.scene_grid_torch.to(points.device)
        voxel_size = (grid[3:6] - grid[:3]) / grid[6:]
        voxel = ((points - grid[:3]) / voxel_size).long()
        in_bounds = ((voxel >= 0) & (voxel < grid[6:].long())).all(dim=-1)
        return voxel, in_bounds

    def get_occ_for_points(self, points, obj_points, scene_flag):
        """Lazy equivalent of CoarseStage occupancy lookup.

        It groups the batch by scene and transfers only the currently queried
        scene, avoiding a persistent ~1 GB scene tensor per DDP process.
        """
        original_shape = points.shape[:-1]
        voxel, in_bounds = self._voxel_indices(points)
        result = torch.ones(original_shape, dtype=torch.int8, device=points.device)
        flags = scene_flag.reshape(-1).long()

        for flag in torch.unique(flags).tolist():
            batch_indices = torch.nonzero(flags == flag, as_tuple=False).flatten()
            scene = self._scene_on_device(flag, points.device)
            for batch_index in batch_indices.tolist():
                valid = in_bounds[batch_index]
                coordinates = voxel[batch_index][valid]
                result[batch_index][valid] = scene[
                    coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
                ].to(torch.int8)

        if obj_points is not None:
            object_voxel, object_in_bounds = self._voxel_indices(obj_points)
            dims = self.scene_grid_torch[6:].long().to(points.device)
            for batch_index in range(points.shape[0]):
                if not torch.any(obj_points[batch_index] != 0):
                    continue
                valid_object_voxel = object_voxel[batch_index][
                    object_in_bounds[batch_index]
                ]
                if valid_object_voxel.numel() == 0:
                    continue
                query = voxel[batch_index]
                query_hash = (query[..., 0] * dims[1] + query[..., 1]) * dims[2] + query[..., 2]
                object_hash = (
                    (valid_object_voxel[:, 0] * dims[1] + valid_object_voxel[:, 1])
                    * dims[2]
                    + valid_object_voxel[:, 2]
                )
                object_hit = torch.isin(query_hash, object_hash) & in_bounds[batch_index]
                result[batch_index][object_hit] = 2
        return result.reshape(points.shape[0], points.shape[1], -1)

    def get_nearest_free_voxel(self, points, scene_flag):
        """Return exact nearest-free voxel positions using a lazy CPU EDT.

        The potentially large nearest-index volume is computed only when
        collision guidance is enabled and retained in a small LRU cache. Only
        queried indices cross the CPU/GPU boundary.
        """
        voxel, in_bounds = self._voxel_indices(points)
        is_penetrating = torch.zeros(
            points.shape[:-1], dtype=torch.bool, device=points.device
        )
        nearest_free_points = points.clone()
        flags = scene_flag.reshape(-1).long()
        for flag in torch.unique(flags).tolist():
            batch_indices = torch.nonzero(flags == flag, as_tuple=False).flatten()
            scene = self._scene_on_device(flag, points.device)
            for batch_index in batch_indices.tolist():
                valid = in_bounds[batch_index]
                coordinates = voxel[batch_index][valid]
                is_penetrating[batch_index][valid] = scene[
                    coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
                ].bool()

                penetrating = is_penetrating[batch_index] & valid
                if not penetrating.any():
                    continue
                nearest_map = self._nearest_free_indices(int(flag))
                penetrating_voxel = voxel[batch_index][penetrating].detach().cpu().numpy()
                nearest_voxel = nearest_map[
                    :,
                    penetrating_voxel[:, 0],
                    penetrating_voxel[:, 1],
                    penetrating_voxel[:, 2],
                ].T.astype(np.float32)
                nearest_voxel = torch.from_numpy(nearest_voxel).to(
                    points.device, dtype=points.dtype
                )
                grid = self.scene_grid_torch.to(points.device, dtype=points.dtype)
                voxel_size = (grid[3:6] - grid[:3]) / grid[6:]
                nearest_free_points[batch_index][penetrating] = (
                    nearest_voxel * voxel_size + grid[:3]
                )
        return is_penetrating, nearest_free_points

    def _nearest_free_indices(self, scene_flag):
        scene_flag = int(scene_flag)
        cached = self._nearest_free_cpu_cache.get(scene_flag)
        if cached is not None:
            self._nearest_free_cpu_cache.move_to_end(scene_flag)
            return cached
        scene_id = self.unified.scene_ids[scene_flag]
        scene_path = self.root / self.unified.scene_index[scene_id]["relative_path"]
        occupancy = np.load(scene_path, mmap_mode="r")
        # EDT returns the absolute index of the nearest zero (free) voxel for
        # every occupied cell. int16 is sufficient for the 300x100x400 grid.
        cached = distance_transform_edt(
            occupancy, return_distances=False, return_indices=True
        ).astype(np.int16)
        self._nearest_free_cpu_cache[scene_flag] = cached
        while len(self._nearest_free_cpu_cache) > self.nearest_free_cache_size:
            self._nearest_free_cpu_cache.popitem(last=False)
        return cached
