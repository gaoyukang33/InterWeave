import os
import time
import pickle as pkl
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.transform import Rotation as R
from tqdm.auto import tqdm
import trimesh
import hydra
import json
import torch.nn.functional as F
import random
import hashlib
import inspect
import platform
from datetime import datetime, timezone

from utils import *
from constants import *
from datasets.coarse_dataset import CoarseStageDataset
from datasets.coarse_stage_four_state_unified import CoarseStageFourStateDataset
from datasets.four_state_dataset import FourStateDataset
from datasets.interweave_coarse_stage_adapter import InterWeaveCoarseStageAdapter
from astar import get_path
from guidance_loss import *
from hosi_unified_metrics import *

import pytorch3d.transforms as transforms
import math

METRIC_NAMES = [
    'feet_height', 'foot_sliding', 'hand_pen_loss_omomo', 'hand_pen_ratio',
    'human_pen_loss_coarse_stage', 'human_pen_ratio',
    'xy_points_err', 'end_obj_trans_err', 'contact_percent',
    'scene_human_penetration_s_mean',
    'scene_human_penetration_s_max', 'scene_human_penetration_frame_ratio',
    'scene_obj_penetration_s_mean',
    'scene_obj_penetration_s_max', 'scene_obj_penetration_frame_ratio',
    'left_contact_percent', 'right_contact_percent',
    'bimanual_contact_percent', 'left_hand_obj_distance_cm',
    'right_hand_obj_distance_cm', 'left_contact_sliding_cm',
    'right_contact_sliding_cm', 'contact_flicker_rate',
    'contact_anchor_switch_rate',
    'contact_frame_count', 'contact_total_frames',
    'left_contact_sliding_sum_cm', 'right_contact_sliding_sum_cm',
    'left_persistent_contact_count', 'right_persistent_contact_count',
    'contact_flicker_count', 'contact_transition_count',
    'contact_anchor_switch_count', 'persistent_contact_count',
    'foot_world_y_min_cm', 'foot_world_y_median_cm',
    'foot_horizontal_displacement_sum_cm',
    'foot_horizontal_displacement_count',
    'foot_horizontal_displacement_mean_cm',
    'hand_pen_mean_depth_cm', 'human_pen_mean_depth_cm',
]

EVALUATION_TYPE = {
    "trajectory_ground_truth": "none",
    "endpoint_completion": "task_condition_proxy",
    "contact_and_foot": "self_supervised_proxy",
    "penetration": "simulation_geometry_proxy",
    "latency": "system_measurement",
}

METRIC_UNITS = {
    name: (
        "count" if name.endswith("_count") or name.endswith("_frames")
        else "ratio_0_1" if name.endswith("_ratio") or name.endswith("_percent") or name.endswith("_rate")
        else "centimeter" if "cm" in name or name in {
            "feet_height", "foot_sliding", "hand_pen_loss_omomo",
            "xy_points_err", "end_obj_trans_err",
        }
        else "scene_sdf_sum_m"
    )
    for name in METRIC_NAMES
}
METRIC_UNITS["human_pen_loss_coarse_stage"] = "vertex_sdf_sum_m_per_frame"

POOLED_METRIC_SPECS = {
    "pooled_contact_percent": ("contact_frame_count", "contact_total_frames", "ratio_0_1"),
    "pooled_left_contact_sliding_cm": (
        "left_contact_sliding_sum_cm", "left_persistent_contact_count", "centimeter"
    ),
    "pooled_right_contact_sliding_cm": (
        "right_contact_sliding_sum_cm", "right_persistent_contact_count", "centimeter"
    ),
    "pooled_contact_flicker_rate": (
        "contact_flicker_count", "contact_transition_count", "ratio_0_1"
    ),
    "pooled_contact_anchor_switch_rate": (
        "contact_anchor_switch_count", "persistent_contact_count", "ratio_0_1"
    ),
    "pooled_foot_horizontal_displacement_mean_cm": (
        "foot_horizontal_displacement_sum_cm",
        "foot_horizontal_displacement_count",
        "centimeter",
    ),
}

UNIFIED_INFERENCE_SCHEMA = "hosi_unified_inference_v2"
METRIC_SUITE_VERSION = "hosi_unified_metrics_v2"
NOISE_POLICY = "sha256_task_window_seed_v1"
COORDINATE_CONTRACT = {
    "state_layout": "legacy_coarse_stage_232",
    "human_global_rotation_basis": "legacy_coarse_stage_smplx_global_recanonicalized",
    "smplx_param_frame": "legacy_coarse_stage_state",
    "render_frame": "metric_y_up",
    "provenance": "declared_for_metadata_less_legacy_checkpoints",
}

BACKEND_CONTRACTS = {
    "interweave_aligned": {
        "model_target": "models.motion_state.TwoStageHOSIDenoiser",
        "model_dependency_targets": ["models.coarse_stage.Unet"],
        "sampler_target": "models.coarse_stage.Sampler",
        "checkpoint_kind": "interweave_two_stage",
        "dataset_target": "datasets.coarse_dataset.CoarseStageDataset",
    },
    "interweave_v2": {
        "model_target": "unified_inference_adapters.InterWeaveV2LegacyInferenceAdapter",
        "model_dependency_targets": [
            "models.motion_state.TwoStageHOSIDenoiser",
            "models.coarse_stage.Unet",
        ],
        "sampler_target": "models.coarse_stage.Sampler",
        "checkpoint_kind": "interweave_two_stage",
        "dataset_target": "datasets.coarse_dataset.CoarseStageDataset",
    },
    "interweave_v2_frozen": {
        "model_target": "models.stage1_denoiser.TwoStageHOSIDenoiser",
        "model_dependency_targets": ["models.coarse_diffusion.Unet"],
        "sampler_target": "models.coarse_diffusion.Sampler",
        "checkpoint_kind": "interweave_two_stage",
        "dataset_target": "datasets.coarse_dataset.CoarseStageDataset",
    },
    "interweave_v2_fourstate": {
        "model_target": "models.stage1_denoiser.TwoStageHOSIDenoiser",
        "model_dependency_targets": ["models.coarse_diffusion.Unet"],
        "sampler_target": "models.coarse_diffusion.Sampler",
        "checkpoint_kind": "interweave_two_stage",
        "dataset_target": "datasets.interweave_coarse_stage_adapter.InterWeaveCoarseStageAdapter",
    },
    "interweave_native229": {
        "model_target": "models.motion_state.TwoStageHOSIDenoiser",
        "model_dependency_targets": ["models.coarse_stage.Unet"],
        "sampler_target": "models.coarse_stage.Sampler",
        "checkpoint_kind": "interweave_two_stage",
        "dataset_target": "datasets.coarse_dataset.CoarseStageDataset",
    },
    "coarse_stage_four_state": {
        "model_target": "unified_inference_adapters.CoarseStageFourStateInferenceAdapter",
        "model_dependency_targets": ["models.coarse_stage_multivoxel_base.Unet"],
        "sampler_target": "models.coarse_stage.Sampler",
        "checkpoint_kind": "coarse_stage_single_stage",
        "dataset_target": "datasets.coarse_dataset_four_state_unified.CoarseStageFourStateDataset",
    },
}


def _seed_everything(seed):
    seed = int(seed) % (2**31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _task_window_seed(base_seed, scene_name, test_idx, window_idx):
    payload = (
        f"{NOISE_POLICY}|{int(base_seed)}|{scene_name}|"
        f"{int(test_idx)}|{int(window_idx)}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**31 - 1)


def _config_target(section):
    values = list(section.values())
    if len(values) != 1:
        raise RuntimeError(f"Expected exactly one configured component, got {len(values)}")
    return str(values[0].get("_target_", ""))


def _resolved_model_checkpoint_path(cfg):
    """Return the checkpoint path consumed by init_model and bind it to ckpt_path."""
    values = list(cfg.model.values())
    if len(values) != 1:
        raise RuntimeError(f"Expected exactly one configured model, got {len(values)}")
    nested_path = values[0].get("ckpt", None)
    if not nested_path:
        raise RuntimeError("The configured model must define model.<name>.ckpt")
    declared = os.path.realpath(os.path.abspath(os.path.expanduser(str(cfg.ckpt_path))))
    consumed = os.path.realpath(os.path.abspath(os.path.expanduser(str(nested_path))))
    if declared != consumed:
        raise RuntimeError(
            "Checkpoint binding mismatch: manifest ckpt_path and model loader ckpt differ: "
            f"{declared} != {consumed}"
        )
    if not os.path.isfile(consumed):
        raise FileNotFoundError(consumed)
    return consumed


def _checkpoint_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint container: {type(checkpoint)!r}")
    for key in ("state_dict", "model", "model_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value:
            return value
    tensor_items = {key: value for key, value in checkpoint.items() if torch.is_tensor(value)}
    if tensor_items:
        return tensor_items
    raise RuntimeError("Checkpoint contains no recognizable model state_dict")


def _load_checkpoint(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch build does not support safe weights_only checkpoint loading; "
            "upgrade PyTorch or convert the trusted checkpoint offline."
        ) from exc


def _init_model_safe(cfg, device):
    """Instantiate and load only tensor state without unrestricted pickle execution."""
    model_cfg = list(cfg.model.values())[0]
    model = hydra.utils.instantiate(model_cfg)
    checkpoint = _load_checkpoint(_resolved_model_checkpoint_path(cfg))
    state_dict = _checkpoint_state_dict(checkpoint)
    clean_state = {
        (key[len("module."):] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    if missing:
        print(f"[Eval] Missing keys in checkpoint (will use initialized values): {missing}")
    if unexpected:
        print(f"[Eval] Unexpected keys in checkpoint (will be ignored): {unexpected}")
    model = model.to(device)
    model.eval()
    return model


def _infer_checkpoint_kind(state_dict):
    keys = tuple(state_dict.keys())
    has_global = any(key.startswith(("global_denoiser.", "global_model.")) for key in keys)
    has_local = any(key.startswith(("local_refiner.", "local_model.")) for key in keys)
    if has_global and has_local and len(keys) >= 400:
        return "interweave_two_stage"
    single_stage_sentinels = {
        "embedding_input.weight",
        "embedding_output.weight",
        "scene_embedding.pos_embedding",
        "bps_encoder.0.weight",
    }
    if single_stage_sentinels.issubset(keys) and 200 <= len(keys) <= 260:
        return "coarse_stage_single_stage"
    return "unknown"


def _validate_loaded_model_state_keys(cfg, model):
    checkpoint = _load_checkpoint(_resolved_model_checkpoint_path(cfg))
    state_dict = _checkpoint_state_dict(checkpoint)
    expected = model.state_dict()
    allowed_missing = set()
    if str(cfg.unified_backend) in {"interweave_aligned", "interweave_v2"}:
        allowed_missing.update({
            "normalizer.bridge_mean", "normalizer.bridge_std",
        })
    if str(cfg.unified_backend) == "interweave_v2":
        allowed_missing.update({
            "legacy_human_min", "legacy_human_max",
            "legacy_object_min", "legacy_object_max",
        })
    missing = set(expected) - set(state_dict)
    unexpected = set(state_dict) - set(expected)
    shape_mismatches = {
        key: (tuple(state_dict[key].shape), tuple(expected[key].shape))
        for key in set(expected) & set(state_dict)
        if tuple(state_dict[key].shape) != tuple(expected[key].shape)
    }
    if missing != allowed_missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Checkpoint/model state_dict contract mismatch: "
            f"missing={sorted(missing)}, allowed_missing={sorted(allowed_missing)}, "
            f"unexpected={sorted(unexpected)}, shape_mismatches={shape_mismatches}"
        )


def _module_source_hash(target):
    module_name = target.rsplit(".", 1)[0]
    module = __import__(module_name, fromlist=["__name__"])
    source_path = inspect.getsourcefile(module)
    if not source_path:
        raise RuntimeError(f"Cannot resolve source file for {target}")
    return {"path": os.path.abspath(source_path), "sha256": _file_sha256(source_path)}


def _dataset_class_for_backend(backend):
    if backend in {"interweave_aligned", "interweave_v2", "interweave_v2_frozen", "interweave_native229"}:
        return CoarseStageDataset
    if backend == "interweave_v2_fourstate":
        return InterWeaveCoarseStageAdapter
    if backend == "coarse_stage_four_state":
        return CoarseStageFourStateDataset
    raise RuntimeError(f"Unsupported unified backend: {backend}")


def _hash_task_directory(path):
    entries = []
    total_items = 0
    for name in sorted(os.listdir(path)):
        if name.endswith(".json"):
            full_path = os.path.join(path, name)
            with open(full_path, "r") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                raise RuntimeError(f"Task file must contain a JSON list: {full_path}")
            count = len(payload)
            total_items += count
            entries.append({
                "name": name,
                "sha256": _file_sha256(full_path),
                "num_items": count,
            })
    if not entries:
        raise RuntimeError(f"No task JSON files found in {path}")
    joined = "\n".join(f"{item['name']}:{item['sha256']}" for item in entries)
    return {
        "path": os.path.abspath(path),
        "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "total_items": total_items,
        "files": entries,
    }


def _hash_asset_inventory(paths, label):
    records = []
    for path in sorted({os.path.realpath(os.path.abspath(str(item))) for item in paths}):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {label} asset: {path}")
        records.append({
            "path": path,
            "sha256": _file_sha256(path),
            "size_bytes": os.path.getsize(path),
        })
    joined = "\n".join(f"{item['path']}:{item['sha256']}" for item in records)
    return {
        "label": label,
        "file_count": len(records),
        "composite_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "files": records,
    }


def _task_scene_object_ids(task_dir):
    scenes, objects = set(), set()
    for name in sorted(os.listdir(task_dir)):
        if not name.endswith(".json"):
            continue
        scene = os.path.splitext(name)[0]
        with open(os.path.join(task_dir, name), "r") as handle:
            payload = json.load(handle)
        for index, item in enumerate(payload):
            if item.get("scene_name") != scene or not item.get("object_name"):
                raise RuntimeError(f"Malformed task identity: {name}[{index}]")
            scenes.add(scene)
            objects.add(str(item["object_name"]))
    return sorted(scenes), sorted(objects)


def _hash_inference_assets(cfg):
    configured_dataset_root = cfg.dataset.get(
        "root", cfg.dataset.get("folder", None)
    )
    if configured_dataset_root is None:
        raise RuntimeError("Dataset configuration must define root or folder")
    dataset_root = os.path.realpath(os.path.abspath(str(configured_dataset_root)))
    task_dir = os.path.realpath(os.path.abspath(str(cfg.test_data_dir)))
    scenes, objects = _task_scene_object_ids(task_dir)
    core_names = [
        "human_orient.npy", "human_pose.npy", "transl_aligned.npy", "betas.npy",
        "gender.pkl", "human_joints_aligned.npy", "start_idx.npy", "end_idx.npy",
        "object_rot_mat.npy", "object_trans.npy", "object_points.npy", "object_name.pkl",
        "rest_human_offsets_aligned.npy", "clip_features.npy", "text2features_idx.pkl",
        "scene_name.pkl", "scene_name2file.pkl", "seq_id.pkl", "text_aug.pkl",
        "language_motion_dict/language_motion_dict__inter_and_loco__16.pkl",
        "language_motion_dict/seq_id.pkl", "language_motion_dict/seq_len.pkl",
    ]
    contact_dir = os.path.join(dataset_root, "contact_label_npy_files")
    contact_files = [
        os.path.join(contact_dir, name) for name in sorted(os.listdir(contact_dir))
        if name.endswith(".npy")
    ]
    dataset_paths = [os.path.join(dataset_root, name) for name in core_names]
    dataset_paths.extend(contact_files)
    recompute_bps = bool(cfg.get("recompute_transformed_obj_bps", False))
    if not recompute_bps:
        bps_dir = os.path.join(
            dataset_root, "cano_object_bps_npy_files_joints24_120"
        )
        dataset_paths.extend(
            os.path.join(bps_dir, name) for name in sorted(os.listdir(bps_dir))
            if name.endswith(".npy")
        )
    dataset_paths.extend(
        os.path.join(dataset_root, "Scene_vis", f"{scene}.npy") for scene in scenes
    )

    object_geo_root = os.path.realpath(os.path.abspath(str(cfg.object_root)))
    object_sdf_root = os.path.realpath(os.path.abspath(str(cfg.object_sdf_root)))
    object_paths = []
    for obj in objects:
        object_paths.extend([
            os.path.join(object_geo_root, f"{obj}.ply"),
            os.path.join(object_sdf_root, f"{obj}.ply.npy"),
            os.path.join(object_sdf_root, f"{obj}.ply.json"),
        ])

    scene_sdf_root = os.path.realpath(os.path.abspath(str(cfg.scene_sdf_root)))
    scene_paths = []
    for scene in scenes:
        scene_paths.extend([
            os.path.join(scene_sdf_root, f"{scene}_sdf.npy"),
            os.path.join(scene_sdf_root, f"{scene}_sdf_info.json"),
        ])

    smpl_root = os.path.realpath(
        SMPL_DIR if os.path.isabs(SMPL_DIR)
        else os.path.join(os.path.dirname(__file__), SMPL_DIR)
    )
    body_paths = [os.path.join(smpl_root, "MANO_SMPLX_vertex_ids.pkl")]
    body_paths.extend(
        os.path.join(smpl_root, "smplx", f"SMPLX_{gender}.npz")
        for gender in ("FEMALE", "MALE", "NEUTRAL")
    )
    return {
        "dataset_and_task_scene": _hash_asset_inventory(dataset_paths, "dataset_and_task_scene"),
        "task_object_geometry_and_sdf": _hash_asset_inventory(
            object_paths, "task_object_geometry_and_sdf"
        ),
        "task_scene_sdf": _hash_asset_inventory(scene_paths, "task_scene_sdf"),
        "body_models": _hash_asset_inventory(body_paths, "body_models"),
        "selection": {
            "scenes": scenes,
            "objects": objects,
            "object_bps_policy": (
                "recomputed_from_manifest_bps_basis"
                if recompute_bps
                else "fixed_dataset_precomputed_first_frame"
            ),
        },
    }


def _find_config_values(value, wanted_key):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == wanted_key:
                found.append(item)
            found.extend(_find_config_values(item, wanted_key))
    elif isinstance(value, list):
        for item in value:
            found.extend(_find_config_values(item, wanted_key))
    return found


def _validate_diffusion_provenance(path):
    loaded = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=False)
    sample_types = [str(value) for value in _find_config_values(loaded, "sample_type")]
    if not sample_types:
        raise RuntimeError(f"No sample_type found in checkpoint provenance: {path}")
    if set(sample_types) != {"diffusion"}:
        raise RuntimeError(
            f"Checkpoint provenance is not unambiguously diffusion: {sample_types}, path={path}"
        )


def _validate_loaded_model_normalization(cfg, model):
    if str(cfg.unified_backend) not in {"interweave_aligned", "interweave_v2", "interweave_native229"}:
        return
    norm = np.load(str(cfg.dataset_norm_path)).astype(np.float32)
    names = (
        "legacy_human_min", "legacy_human_max",
        "legacy_object_min", "legacy_object_max",
    )
    for idx, name in enumerate(names):
        if not hasattr(model, name):
            raise RuntimeError(f"InterWeave V2 model is missing normalization buffer {name}")
        actual = getattr(model, name).detach().cpu().numpy()
        if not np.array_equal(actual, norm[idx]):
            raise RuntimeError(
                f"Loaded V2 normalization buffer mismatch for {name}: "
                f"model={actual.tolist()} file={norm[idx].tolist()}"
            )


def validate_unified_inference_contract(cfg):
    """Reject comparisons that change anything except the backend/checkpoint."""
    backend = str(cfg.get("unified_backend", ""))
    if backend not in BACKEND_CONTRACTS:
        raise RuntimeError(
            f"unified_backend must be one of {sorted(BACKEND_CONTRACTS)}, got {backend!r}"
        )
    contract = BACKEND_CONTRACTS[backend]
    _resolved_model_checkpoint_path(cfg)
    model_target = _config_target(cfg.model)
    sampler_target = _config_target(cfg.sampler)
    if model_target != contract["model_target"]:
        raise RuntimeError(
            f"Backend {backend} requires model target {contract['model_target']}, "
            f"got {model_target}"
        )
    if sampler_target != contract["sampler_target"]:
        raise RuntimeError(
            f"Backend {backend} requires sampler target {contract['sampler_target']}, "
            f"got {sampler_target}"
        )
    sampling_ablation_mode = bool(cfg.get("sampling_ablation_mode", False))
    sample_type = str(cfg.sample_type)
    if sampling_ablation_mode:
        if sample_type != "ddim":
            raise RuntimeError(
                "Sampling ablation mode requires sample_type=ddim so the trained "
                "500-step noise schedule remains unchanged while inference steps "
                "are subsampled."
            )
    elif sample_type != "diffusion":
        raise RuntimeError("Strict unified comparison requires sample_type=diffusion")
    sampler_cfg = list(cfg.sampler.values())[0]
    expected_state_space = (
        "native229" if backend == "interweave_native229" else "legacy232"
    )
    expected_channel = 229 if expected_state_space == "native229" else 232
    if str(sampler_cfg.get("state_space", "legacy232")) != expected_state_space:
        raise RuntimeError(
            f"Backend {backend} requires sampler state_space={expected_state_space}"
        )
    if int(sampler_cfg.get("channel", -1)) != expected_channel:
        raise RuntimeError(
            f"Backend {backend} requires sampler channel={expected_channel}"
        )
    comparison_timesteps = int(cfg.get("comparison_timesteps", 500))
    smoke_test_mode = bool(cfg.get("smoke_test_mode", False))
    if sampling_ablation_mode:
        if smoke_test_mode:
            raise RuntimeError("Sampling ablation mode cannot be combined with smoke_test_mode")
        if int(sampler_cfg.get("timesteps", -1)) != 500:
            raise RuntimeError(
                "DDIM ablation must preserve the checkpoint's 500-step training "
                f"noise schedule, got sampler.timesteps={sampler_cfg.get('timesteps')}"
            )
        if int(sampler_cfg.get("ddim_timesteps", -1)) != comparison_timesteps:
            raise RuntimeError(
                "DDIM sampler steps do not match comparison_timesteps: "
                f"{sampler_cfg.get('ddim_timesteps')} != {comparison_timesteps}"
            )
        if not 1 <= comparison_timesteps <= 500:
            raise RuntimeError("DDIM ablation steps must be in [1, 500]")
    elif int(sampler_cfg.get("timesteps", -1)) != comparison_timesteps:
        raise RuntimeError(
            "Sampler timesteps do not match comparison_timesteps: "
            f"{sampler_cfg.get('timesteps')} != {cfg.get('comparison_timesteps')}"
        )
    elif smoke_test_mode:
        if not 1 <= comparison_timesteps <= 10:
            raise RuntimeError("smoke_test_mode only permits 1-10 diffusion steps")
    elif comparison_timesteps != 500:
        raise RuntimeError("Production unified comparison requires exactly 500 DDPM steps")
    if not smoke_test_mode and (
        int(cfg.get("max_scenes", 0)) != 0
        or int(cfg.get("max_items_per_scene", 0)) != 0
    ):
        raise RuntimeError(
            "Production unified comparison must evaluate every task: "
            "max_scenes=0 and max_items_per_scene=0"
        )
    if int(cfg.batch_size) != 1:
        raise RuntimeError("Long-task unified inference currently requires batch_size=1")
    if bool(cfg.get("fit_pose_to_joints", False)):
        raise RuntimeError("fit_pose_to_joints must be false in a model-only comparison")
    if bool(cfg.get("native_yup_checkpoint_compat", False)):
        raise RuntimeError("native_yup_checkpoint_compat must be false for aligned checkpoints")
    if bool(cfg.get("collision_refine", {}).get("enabled", False)):
        raise RuntimeError("collision refinement must be disabled in a model-only comparison")
    if bool(cfg.get("recompute_transformed_obj_bps", False)):
        raise RuntimeError(
            "Checkpoint-faithful unified comparison requires "
            "recompute_transformed_obj_bps=false: both legacy checkpoints were "
            "trained and originally evaluated with the fixed dataset BPS descriptor."
        )
    if not cfg.get("dataset_norm_path", None):
        raise RuntimeError("dataset_norm_path is mandatory for every unified run")
    if not os.path.isfile(str(cfg.dataset_norm_path)):
        raise FileNotFoundError(str(cfg.dataset_norm_path))
    if not os.path.isdir(str(cfg.test_data_dir)):
        raise FileNotFoundError(str(cfg.test_data_dir))

    checkpoint = _load_checkpoint(_resolved_model_checkpoint_path(cfg))
    state_dict = _checkpoint_state_dict(checkpoint)
    actual_kind = _infer_checkpoint_kind(state_dict)
    if actual_kind != contract["checkpoint_kind"]:
        raise RuntimeError(
            f"Checkpoint/backend mismatch: expected {contract['checkpoint_kind']}, "
            f"detected {actual_kind}"
        )
    objective = ""
    metadata = checkpoint.get("metadata") if isinstance(checkpoint, dict) else None
    if isinstance(metadata, dict):
        objective = str(metadata.get("training_objective", ""))
    declared_objective = str(cfg.get("checkpoint_objective", ""))
    if objective and declared_objective and objective != declared_objective:
        raise RuntimeError(
            f"Checkpoint objective mismatch: metadata={objective}, declared={declared_objective}"
        )
    if (objective or declared_objective) != "diffusion":
        raise RuntimeError(
            "Unified diffusion sampling only accepts diffusion checkpoints; for legacy "
            "checkpoints set checkpoint_objective=diffusion explicitly."
        )
    provenance_path = cfg.get("checkpoint_provenance_path", None)
    if not objective:
        if not provenance_path:
            raise RuntimeError(
                "Metadata-less checkpoints require checkpoint_provenance_path; "
                "an unverified filename is not sufficient provenance."
            )
        if not os.path.isfile(str(provenance_path)):
            raise FileNotFoundError(str(provenance_path))
        _validate_diffusion_provenance(provenance_path)

    output_dir = os.path.realpath(os.path.abspath(str(cfg.output_dir)))
    if os.path.exists(output_dir) and os.listdir(output_dir) and not bool(
        cfg.get("allow_existing_output", False)
    ):
        raise RuntimeError(
            f"Refusing to mix outputs in non-empty directory: {output_dir}. "
            "Choose a new exp_name or set allow_existing_output=true intentionally."
        )

    coordinate_contract = dict(COORDINATE_CONTRACT)
    coordinate_contract["diffusion_state_space"] = expected_state_space
    if backend == "interweave_aligned":
        coordinate_contract["provenance"] = "checkpoint_metadata_v4"

    return {
        "schema": UNIFIED_INFERENCE_SCHEMA,
        "metric_suite": METRIC_SUITE_VERSION,
        "evaluation_type": EVALUATION_TYPE,
        "metric_schema": {name: {"unit": METRIC_UNITS[name]} for name in METRIC_NAMES},
        "pooled_metric_schema": {
            name: {"unit": spec[2], "aggregation": "ratio_of_sums", "nullable": True}
            for name, spec in POOLED_METRIC_SPECS.items()
        },
        "noise_policy": NOISE_POLICY,
        "coordinate_contract": coordinate_contract,
        "backend": backend,
        "checkpoint_kind": actual_kind,
        "dataset_target": contract["dataset_target"],
        "checkpoint_objective": objective or declared_objective,
        "checkpoint_objective_provenance": "metadata" if objective else "declared_legacy",
        "model_target": model_target,
        "sampler_target": sampler_target,
        "sampling_ablation_mode": sampling_ablation_mode,
        "output_dir": output_dir,
    }


def build_unified_manifest(cfg, contract):
    script_path = os.path.abspath(__file__)
    metric_path = os.path.abspath(inspect.getsourcefile(compute_collision))
    sampler_target = contract["sampler_target"]
    model_target = contract["model_target"]
    norm_path = os.path.abspath(str(cfg.dataset_norm_path))
    configured_bps_path = cfg.get("object_bps_basis_path", None)
    bps_path = (
        os.path.abspath(str(configured_bps_path))
        if configured_bps_path else None
    )
    provenance_path = cfg.get("checkpoint_provenance_path", None)
    checkpoint_path = _resolved_model_checkpoint_path(cfg)
    native_stats_path = cfg.get("normalization_stats", None)
    provenance = None
    backend_contract = BACKEND_CONTRACTS[str(cfg.unified_backend)]
    if provenance_path:
        provenance_path = os.path.abspath(str(provenance_path))
        provenance = {"path": provenance_path, "sha256": _file_sha256(provenance_path)}
    return {
        **contract,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "checkpoint": {
            "path": checkpoint_path,
            "sha256": _file_sha256(checkpoint_path),
        },
        "checkpoint_provenance": provenance,
        "normalization": {"path": norm_path, "sha256": _file_sha256(norm_path)},
        "native_state_normalization": (
            {
                "path": os.path.abspath(str(native_stats_path)),
                "sha256": _file_sha256(os.path.abspath(str(native_stats_path))),
            }
            if native_stats_path else None
        ),
        "bps": (
            {"path": bps_path, "sha256": _file_sha256(bps_path)}
            if bps_path else {"policy": "precomputed_dataset_features"}
        ),
        "tasks": _hash_task_directory(str(cfg.test_data_dir)),
        "inference_assets": (
            {
                "skipped": True,
                "reason": "generation_only",
                "dataset_root": os.path.realpath(os.path.abspath(str(
                    cfg.dataset.get("root", cfg.dataset.get("folder"))
                ))),
            }
            if bool(cfg.get("generation_only", False))
            else _hash_inference_assets(cfg)
        ),
        "code": {
            "runner": {"path": script_path, "sha256": _file_sha256(script_path)},
            "metrics": {"path": metric_path, "sha256": _file_sha256(metric_path)},
            "dataset_shared_base": _module_source_hash(
                "datasets.coarse_dataset.CoarseStageDataset"
            ),
            "dataset_backend": _module_source_hash(
                backend_contract["dataset_target"]
            ),
            "model": {
                "entrypoint": _module_source_hash(model_target),
                "dependencies": [
                    _module_source_hash(target)
                    for target in backend_contract.get("model_dependency_targets", [])
                ],
            },
            "sampler": _module_source_hash(sampler_target),
        },
        "comparison": {
            "sample_type": str(cfg.sample_type),
            "timesteps": int(cfg.comparison_timesteps),
            "sampler_base_timesteps": int(list(cfg.sampler.values())[0].timesteps),
            "ddim_timesteps": int(list(cfg.sampler.values())[0].ddim_timesteps),
            "sampling_ablation_mode": bool(cfg.get("sampling_ablation_mode", False)),
            "smoke_test_mode": bool(cfg.smoke_test_mode),
            "random_seed": int(cfg.random_seed),
            "classifier_free_guidance_w": float(cfg.w),
            "guidance_weight": float(cfg.guidance_weight),
            "batch_size": int(cfg.batch_size),
            "auto_regre_num": int(cfg.auto_regre_num),
            "max_window_size": int(cfg.max_window_size),
            "interp_s": int(cfg.interp_s),
            "temp_voxel_num": int(cfg.temp_voxel_num),
            "scene_type": str(cfg.scene_type),
            "load_language": bool(cfg.load_language),
            "load_scene": bool(cfg.load_scene),
            "load_scene_goal": bool(cfg.load_scene_goal),
            "load_pelvis_goal": bool(cfg.load_pelvis_goal),
            "load_object_goal": bool(cfg.load_object_goal),
            "use_pi": bool(cfg.use_pi),
            "add_object_voxel": bool(cfg.add_object_voxel),
            "use_object_keypoints": bool(cfg.use_object_keypoints),
            "use_random_frame_bps": bool(cfg.use_random_frame_bps),
            "recompute_transformed_obj_bps": bool(cfg.recompute_transformed_obj_bps),
            "force_need_scene": cfg.get("force_need_scene", None),
            "force_need_object": cfg.get("force_need_object", None),
            "force_model_is_loco": cfg.get("force_model_is_loco", None),
            "zero_obj_bps": bool(cfg.zero_obj_bps),
            "zero_text_embedding": bool(cfg.zero_text_embedding),
            "fit_pose_to_joints": bool(cfg.fit_pose_to_joints),
            "native_yup_checkpoint_compat": bool(cfg.native_yup_checkpoint_compat),
        },
        "resolved_config": OmegaConf.to_container(cfg, resolve=True),
    }


def write_unified_manifest(path, manifest):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(manifest, handle, indent=2, default=convert_to_serializable)
    os.replace(tmp_path, path)


# Fixed local-basis change separating unified native-Y-up checkpoints from
# the historical CoarseStage rotation state consumed by the existing renderer.
COARSE_STAGE_LEGACY_ROTATION_FRAME = torch.tensor(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=torch.float32,
)


def convert_global_rotation_6d_basis(global_rot_6d, *, to_legacy):
    """Convert all global joint frames between native and legacy contracts."""
    original_shape = global_rot_6d.shape
    matrices = transforms.rotation_6d_to_matrix(global_rot_6d.reshape(-1, 6))
    frame = COARSE_STAGE_LEGACY_ROTATION_FRAME.to(
        device=matrices.device, dtype=matrices.dtype
    )
    matrices = matrices @ (frame if to_legacy else frame.transpose(0, 1))
    return transforms.matrix_to_rotation_6d(matrices).reshape(original_shape)


def align_smplx_to_generated_pelvis(vertices, joints, generated_pelvis):
    """Rigidly align native-Y-up SMPL-X geometry to the position branch."""
    pelvis_delta = generated_pelvis - joints[:, 0, :]
    return (
        vertices + pelvis_delta[:, None, :],
        joints + pelvis_delta[:, None, :],
        pelvis_delta,
    )


@torch.no_grad()
def recompute_object_bps_deltas(
    basis, transformed_vertices, object_translation, chunk_size=256
):
    """Recompute the fixed-basis object descriptor after a world transform."""
    basis = torch.as_tensor(
        basis, device=transformed_vertices.device, dtype=transformed_vertices.dtype
    )
    if basis.ndim == 2:
        basis = basis.unsqueeze(0)
    batch = transformed_vertices.shape[0]
    if basis.shape[0] == 1 and batch > 1:
        basis = basis.expand(batch, -1, -1)
    if basis.shape[0] != batch:
        raise ValueError("BPS basis batch does not match object vertices")
    object_translation = object_translation.reshape(batch, 1, 3).to(
        device=transformed_vertices.device, dtype=transformed_vertices.dtype
    )
    queries = basis + object_translation
    deltas = []
    for start in range(0, queries.shape[1], int(chunk_size)):
        stop = min(start + int(chunk_size), queries.shape[1])
        query = queries[:, start:stop]
        nearest_index = torch.cdist(query.double(), transformed_vertices.double()).argmin(dim=-1)
        nearest = torch.gather(
            transformed_vertices,
            1,
            nearest_index[..., None].expand(-1, -1, 3),
        )
        deltas.append(nearest - query)
    return torch.cat(deltas, dim=1).unsqueeze(1)


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_checkpoint_contract(cfg):
    """Fail early on objective/normalization mismatches at inference."""
    checkpoint = _load_checkpoint(_resolved_model_checkpoint_path(cfg))
    metadata = checkpoint.get("metadata") if isinstance(checkpoint, dict) else None
    if metadata is None:
        if bool(cfg.get("require_checkpoint_metadata", True)):
            raise RuntimeError(
                "Checkpoint has no metadata. For an intentional legacy comparison, "
                "set require_checkpoint_metadata=false and provide dataset_norm_path explicitly."
            )
        if not cfg.get("dataset_norm_path", None):
            raise RuntimeError(
                "Legacy checkpoint inference requires an explicit dataset_norm_path; "
                "silently using the test dataset statistics is unsafe."
            )
        print("WARNING: legacy checkpoint metadata checks are disabled", flush=True)
        return

    objective = str(metadata.get("training_objective", ""))
    sample_type = str(cfg.sample_type)
    if objective == "diffusion" and sample_type == "consistency":
        raise RuntimeError(
            "A diffusion-trained checkpoint cannot use consistency sampling. "
            "Use sample_type=ddim (fast) or sample_type=diffusion (500-step ancestral)."
        )

    state_contract = metadata.get("state_contract", {})
    checkpoint_rotation_basis = state_contract.get("human_global_rotation_basis")
    native_compat = bool(cfg.get("native_yup_checkpoint_compat", False))
    if native_compat:
        if checkpoint_rotation_basis != "native_yup_smplx_global":
            raise RuntimeError(
                "native_yup_checkpoint_compat=true requires an explicitly native "
                "checkpoint contract; got human_global_rotation_basis="
                f"{checkpoint_rotation_basis!r}"
            )
        print(
            "Applying explicit native-Y-up checkpoint compatibility: "
            "sampling unchanged -> native-Y-up SMPL-X -> generated-pelvis alignment",
            flush=True,
        )
    else:
        legacy_frame_contract = {
            "human_global_rotation_basis": (
                "legacy_coarse_stage_smplx_global_recanonicalized"
            ),
            "smplx_param_frame": "legacy_coarse_stage_state",
            "render_frame": "metric_y_up",
        }
        legacy_v7_alias = (
            int(metadata.get("format_version", 0)) == 7
            and state_contract.get("external_layout") == "stage1_compat_232"
            and state_contract.get("human_global_rotation_basis")
            == "stage1_compat_unspecified"
            and state_contract.get("smplx_param_frame")
            == "stage1_compat_unspecified"
            and state_contract.get("render_frame") == "metric_y_up"
        )
        frame_mismatches = {} if legacy_v7_alias else {
            key: (state_contract.get(key), expected)
            for key, expected in legacy_frame_contract.items()
            if state_contract.get(key) != expected
        }
        if legacy_v7_alias:
            print(
                "Using the declared compatibility contract for legacy v7 "
                "Stage-I checkpoints",
                flush=True,
            )
        if frame_mismatches:
            raise RuntimeError(
                "Checkpoint coordinate/render contract mismatch: "
                f"{frame_mismatches}. Refusing to mix native, pre-fix legacy, "
                "and recanonicalized legacy states."
            )
    expected_contract = {
        "internal_layout": "hosi_global18_local211",
        "is_loco_policy": "text_not_sit_or_lie",
        "object_goal_policy": "terminal_minus_4",
    }
    external_layout = state_contract.get("external_layout")
    if external_layout not in {
        "legacy_coarse_stage_232", "stage1_compat_232"
    }:
        expected_contract["external_layout"] = "legacy_coarse_stage_232"
    if str(cfg.unified_backend) == "interweave_native229":
        expected_contract.update({
            "diffusion_state_space": "native229",
            "diffusion_channel": 229,
            "q_sample_order": "clean_legacy232_to_normalized_native229_then_q_sample",
        })
    mismatches = {
        key: (state_contract.get(key), expected)
        for key, expected in expected_contract.items()
        if state_contract.get(key) != expected
    }
    if int(metadata.get("format_version", 0)) >= 4:
        condition_contract = {
            "progress_policy": "omomo_lingo_window_progress_with_jitter__trumans_action_window_zero",
            "bps_policy": (
                "random_full_source_sequence_precomputed_deterministic_blake2b"
                if bool(cfg.dataset.get("use_random_frame_bps", False))
                else "fixed_window_first_frame_precomputed"
            ),
            "scene_goal_policy": str(
                cfg.dataset.get("scene_goal_policy", "legacy_world_origin")
            ),
            "text_policy": str(
                cfg.dataset.get("omomo_text_policy", "plain_clip_overlay")
            ),
        }
        mismatches.update(
            {
                key: (state_contract.get(key), expected)
                for key, expected in condition_contract.items()
                if state_contract.get(key) != expected
            }
        )
    if mismatches:
        raise RuntimeError(f"Checkpoint state/routing contract mismatch: {mismatches}")

    norm_path = cfg.get("dataset_norm_path", None)
    expected_norm = metadata.get("dataset_artifacts", {}).get("norm", {})
    if expected_norm:
        if not norm_path:
            raise RuntimeError("Checkpoint requires its training dataset_norm_path")
        resolved = os.path.abspath(os.path.expanduser(str(norm_path)))
        actual = _file_sha256(resolved)
        expected = expected_norm.get("sha256")
        if expected and actual != expected:
            raise RuntimeError(
                f"Normalization hash mismatch: checkpoint={expected}, file={actual}, path={resolved}"
            )
    if str(cfg.unified_backend) == "interweave_native229":
        stats_path = cfg.get("normalization_stats", None)
        expected_stats = metadata.get("dataset_artifacts", {}).get(
            "native229_normalization", {}
        )
        if not stats_path or not expected_stats:
            raise RuntimeError(
                "native229 inference requires checkpoint-bound normalization_stats"
            )
        resolved_stats = os.path.abspath(os.path.expanduser(str(stats_path)))
        actual_stats = _file_sha256(resolved_stats)
        if actual_stats != expected_stats.get("sha256"):
            raise RuntimeError(
                "Native229 normalization hash mismatch: "
                f"checkpoint={expected_stats.get('sha256')}, file={actual_stats}"
            )
    print(
        f"Checkpoint contract OK: objective={objective}, sampler={sample_type}, "
        f"epoch={metadata.get('epoch')}, global_step={metadata.get('global_step')}",
        flush=True,
    )


def apply_dataset_normalization(dataset, norm_path):
    """Override legacy test-set normalization with checkpoint training stats."""
    if not norm_path:
        return

    norm_path = os.path.abspath(os.path.expanduser(str(norm_path)))
    norm = np.load(norm_path).astype(np.float32)
    if norm.shape != (4, 3):
        raise ValueError(
            f"Expected normalization stats with shape (4, 3), got {norm.shape}: "
            f"{norm_path}"
        )

    dataset.min, dataset.max, dataset.obj_min, dataset.obj_max = [
        value.copy() for value in norm
    ]
    dataset.min_torch = torch.as_tensor(
        dataset.min, device=dataset.min_torch.device
    )
    dataset.max_torch = torch.as_tensor(
        dataset.max, device=dataset.max_torch.device
    )
    dataset.obj_min_torch = torch.as_tensor(
        dataset.obj_min, device=dataset.obj_min_torch.device
    )
    dataset.obj_max_torch = torch.as_tensor(
        dataset.obj_max, device=dataset.obj_max_torch.device
    )
    print(
        f"Using checkpoint-training normalization: {norm_path}\n"
        f"  human min/max: {dataset.min.tolist()} / {dataset.max.tolist()}\n"
        f"  object min/max: {dataset.obj_min.tolist()} / "
        f"{dataset.obj_max.tolist()}",
        flush=True,
    )


def fit_local_rotations_to_joints(
    dataset,
    target_joints,
    initial_local_rotations,
    rest_human_offsets,
    steps=200,
    lr=0.05,
    foot_weight=5.0,
    temporal_weight=1e-3,
    prior_weight=1e-4,
):
    """Fit SMPL local rotations to the generated joint-position branch.

    Stage-1 predicts positions and rotations independently. This projection is
    an inference-time safety net for checkpoints whose position branch has a
    grounded gait while their autoregressive rotation branch drifts off the FK
    manifold. It uses the exact CoarseStage FK convention and keeps leaf/twist
    degrees of freedom close to the generated rotations.
    """
    target = target_joints[..., :22, :].detach().float()
    initial = initial_local_rotations.detach().float().to(target.device)
    offsets = rest_human_offsets.detach().float().to(target.device)
    offsets = offsets.reshape(1, 24, 3).repeat(target.shape[0], 1, 1)
    offsets[:, 0] = target[:, 0]

    axis_angle_initial = transforms.matrix_to_axis_angle(initial).detach()
    axis_angle = axis_angle_initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([axis_angle], lr=float(lr))
    foot_indices = [7, 8, 10, 11]

    with torch.enable_grad():
        for _ in range(int(steps)):
            optimizer.zero_grad(set_to_none=True)
            local_rotations = transforms.axis_angle_to_matrix(axis_angle)
            _, fitted_joints = dataset.quat_fk_torch(local_rotations, offsets)
            joint_loss = F.mse_loss(fitted_joints[:, :22], target)
            foot_loss = F.mse_loss(
                fitted_joints[:, foot_indices], target[:, foot_indices]
            )
            if axis_angle.shape[0] > 1:
                temporal_loss = torch.mean(
                    (axis_angle[1:] - axis_angle[:-1]) ** 2
                )
            else:
                temporal_loss = joint_loss * 0.0
            prior_loss = torch.mean(
                (axis_angle - axis_angle_initial) ** 2
            )
            loss = (
                joint_loss
                + float(foot_weight) * foot_loss
                + float(temporal_weight) * temporal_loss
                + float(prior_weight) * prior_loss
            )
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        fitted_rotations = transforms.axis_angle_to_matrix(axis_angle.detach())
        _, fitted_joints = dataset.quat_fk_torch(fitted_rotations, offsets)
        fitted_foot_y = fitted_joints[:, foot_indices, 1]
        stats = {
            'joint_mse': float(F.mse_loss(fitted_joints[:, :22], target)),
            'foot_height_median': float(fitted_foot_y.median()),
            'foot_below_12cm': float((fitted_foot_y < 0.12).float().mean()),
        }
    return fitted_rotations, stats


def convert_to_serializable(obj):
    """Convert numpy/torch types to JSON-serializable Python types"""
    if isinstance(obj, (np.float32, np.float64, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif torch.is_tensor(obj):
        return obj.cpu().numpy().tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

_HAND_IDXS = None
def _get_hand_idxs():
    """Hand vertex index cache: MANO_SMPLX_vertex_ids.pkl content is fixed; read from disk and concatenated only on first call, reused afterward.
    Consumes no global random numbers; the return value is identical to re-reading every time."""
    global _HAND_IDXS
    if _HAND_IDXS is None:
        with open(os.path.join(SMPL_DIR, 'MANO_SMPLX_vertex_ids.pkl'), 'rb') as f:
            idxs_data = pkl.load(f)
        _HAND_IDXS = np.concatenate([idxs_data['left_hand'], idxs_data['right_hand']])  # 1556 hand vertices
    return _HAND_IDXS


def sample_step(cfg, step, mat, fixed_points, sampler, cond, trajectory, pi, end_pi, seq_length, obj_bps_data, object_points, obj_rest_verts, obj_vert_normals, seq_name_dict, obj_rot_mat_ref, human_dict, obj_rot_mat_prefix):
    raw_text = cond['raw_text']
    text_emb = cond['text_emb']
    pelvis_goal = cond['pelvis_goal']
    pelvis_goal = transform_points(pelvis_goal.reshape(1, 1, 3), torch.inverse(mat))
    scene_goal = torch.zeros_like(pelvis_goal)
    scene_goal = transform_points(scene_goal.reshape(1, 1, 3), torch.inverse(mat))
    object_goal = cond['object_goal']
    object_goal = transform_points(object_goal.reshape(1, 1, 3), torch.inverse(mat))

    need_scene = cond['need_scene']
    need_pelvis_dir = cond['need_pelvis_dir']
    # Keep high-level trajectory routing separate from the flag seen by the
    # denoiser. Old unified checkpoints were accidentally trained with
    # is_loco=False for object interactions, while the long-task planner still
    # needs locomotion enabled to construct local waypoints.
    is_loco = cond['is_loco']
    model_is_loco = cond.get('model_is_loco', is_loco)
    need_pi = cond['need_pi']

    is_object = cond['need_object']

    speed_new = None
    if is_loco:
        if not is_object:
            pi = torch.zeros((cfg.batch_size, ), dtype=torch.long).to(cfg.device)

        curr_loc = mat[0, :3, 3].cpu().numpy()
        curr_loc = np.array([curr_loc[0], curr_loc[2]]).reshape(1, 2)

        dist = np.linalg.norm(curr_loc - trajectory, axis=1)
        min_idx = np.argmin(dist)
        base_step = math.ceil(trajectory.shape[0] / np.sum(np.linalg.norm(trajectory[1:] - trajectory[:-1], axis=1)) * 0.8)
        pelvis_goal = torch.tensor([trajectory[min(min_idx+base_step, len(trajectory)-1)][0], 0,
                                    trajectory[min(min_idx+base_step, len(trajectory)-1)][1]]).reshape(1, 1, 3).to(cfg.device).float()

        pelvis_goal = transform_points(pelvis_goal, torch.inverse(mat))

    if not cfg.use_pi:
        need_pi = torch.zeros((cfg.batch_size, ), dtype=torch.bool).to(cfg.device)
        pi = torch.zeros((cfg.batch_size, ), dtype=torch.long).to(cfg.device)

    print(
        f'pelvis_goal: {pelvis_goal}', 'object_goal: ', object_goal,
        'seq_len: ', seq_length, 'pi: ', pi, 'raw_text: ', raw_text,
        'speed: ', speed_new, 'planner_is_loco: ', is_loco,
        'model_is_loco: ', model_is_loco,
    )

    scene_flag = sampler.dataset.scene_dict[cond['scene_name']]
    scene_flag = torch.tensor([scene_flag]*cfg.batch_size).to(cfg.device)

    pelvis_goal = pelvis_goal.reshape(cfg.batch_size, 3)
    scene_goal = scene_goal.reshape(cfg.batch_size, 3)
    object_goal = object_goal.reshape(cfg.batch_size, 3)

    if not cfg.add_object_voxel:
        object_points = None

    human_dict['rest_human_offsets'] = human_dict['rest_human_offsets'][None, None, :].repeat(1, cfg.max_window_size, 1, 1)

    guidance_fn = apply_hosi_guidance_loss

    if cfg.sample_type == 'consistency':
        samples, occs = sampler.cm_sample_loop(
            fixed_points, mat, scene_flag, text_emb, pelvis_goal, scene_goal,
            object_goal, need_scene, need_pelvis_dir, pi, end_pi, seq_length,
            need_pi, model_is_loco, is_object, obj_bps_data, object_points,
            obj_rot_mat_ref, obj_rest_verts, obj_vert_normals, seq_name_dict,
            human_dict, guidance_fn, cfg.guidance_weight, object_only=False,
            w=cfg.w, obj_rot_mat_prefix=obj_rot_mat_prefix,
        )
    elif cfg.sample_type == 'diffusion':
        samples, occs = sampler.p_sample_loop(
            fixed_points, mat, scene_flag, text_emb, pelvis_goal, scene_goal,
            object_goal, need_scene, need_pelvis_dir, pi, end_pi, seq_length,
            need_pi, model_is_loco, is_object, obj_bps_data, object_points,
            obj_rot_mat_ref, obj_rest_verts, seq_name_dict,
            obj_rot_mat_prefix=obj_rot_mat_prefix, object_only=False,
        )
    elif cfg.sample_type == 'ddim':
        samples, occs = sampler.ddim_sample_loop(
            fixed_points, mat, scene_flag, text_emb, pelvis_goal, scene_goal,
            object_goal, need_scene, need_pelvis_dir, pi, end_pi, seq_length,
            need_pi, model_is_loco, is_object, obj_bps_data, object_points,
            obj_rot_mat_ref, obj_rest_verts, seq_name_dict,
            obj_rot_mat_prefix=obj_rot_mat_prefix, object_only=False,
        )
    else:
        raise ValueError(
            f"Unsupported sample_type={cfg.sample_type!r}; expected "
            "'consistency', 'diffusion', or 'ddim'."
        )

    points_gene = samples[-1]

    points = points_gene[:, :, :cfg.dataset.nb_joints*3].reshape(cfg.batch_size, cfg.max_window_size, cfg.dataset.nb_joints*3)
    points_orig = transform_points(sampler.dataset.denormalize_torch(points), mat)

    global_rot_6d = points_gene[:, :, 84:216].reshape(cfg.batch_size, cfg.max_window_size, 22*6)

    obj_trans = points_gene[:, :, 216:219].reshape(cfg.batch_size, cfg.max_window_size, 3)
    obj_rot = points_gene[:, :, 219:228].reshape(cfg.batch_size, cfg.max_window_size, 3, 3)
    obj_trans_orig = transform_points(sampler.dataset.denormalize_torch(obj_trans, is_object=True), mat)

    contact_label = points_gene[:, :, 228:232].reshape(cfg.batch_size, cfg.max_window_size, 4)

    global_jrot_mat = transforms.rotation_6d_to_matrix(global_rot_6d.reshape(cfg.batch_size, cfg.max_window_size, 22, 6))
    global_jrot_mat = mat[:, None, None, :3, :3] @ global_jrot_mat
    global_rot_6d = transforms.matrix_to_rotation_6d(global_jrot_mat).reshape(cfg.batch_size, cfg.max_window_size, 22*6)

    info_dict = {
        'points_orig': points_orig.reshape(cfg.batch_size, cfg.max_window_size, 3*cfg.dataset.nb_joints),
        'obj_trans_orig': obj_trans_orig,
        'object_rot_mat': obj_rot.reshape(cfg.batch_size, cfg.max_window_size, 9),
        'contact_label': contact_label,
        'global_rot_6d': global_rot_6d,
    }

    return info_dict

def get_mat(cfg, points, t):
    batch_size = points.shape[0]
    pelvis_new = points[:, t, :9].cpu().numpy().reshape(batch_size, 3, 3)
    trans_mats = np.repeat(np.eye(4)[np.newaxis, :, :], batch_size, axis=0)
    for ip, pn in enumerate(pelvis_new):
        _, ret_R, ret_t = rigid_transform_3D(np.matrix(pn), rest_pelvis, False)
        ret_t[1] = 0.0
        rot_euler = R.from_matrix(ret_R).as_euler('zxy')
        shift_euler = np.array([0, 0, rot_euler[2]])
        shift_rot_matrix2 = R.from_euler('zxy', shift_euler).as_matrix()
        trans_mats[ip, :3, :3] = shift_rot_matrix2
        trans_mats[ip, :3, 3] = ret_t.reshape(-1)
    mat = torch.from_numpy(trans_mats).to(device=cfg.device, dtype=torch.float32)

    return mat

def get_guidance_from_json(cfg, test_item, max_episode=10):
    """Build guidance conditions from JSON test data"""
    cond = {}

    cond['scene_name'] = test_item['scene_name']

    cond['pelvis_goal'] = torch.tensor(test_item['pelvis_goal']).float().to(cfg.device)
    cond['object_goal'] = torch.tensor(test_item['object_goal']).float().to(cfg.device)

    forced_need_scene = cfg.get('force_need_scene', None)
    need_scene = True if forced_need_scene is None else bool(forced_need_scene)
    cond['need_scene'] = torch.full(
        (cfg.batch_size,), need_scene, dtype=torch.bool, device=cfg.device
    )
    cond['need_pelvis_dir'] = torch.ones((cfg.batch_size, ), dtype=torch.bool).to(cfg.device)
    forced_need_object = cfg.get('force_need_object', None)
    need_object = True if forced_need_object is None else bool(forced_need_object)
    cond['need_object'] = torch.full(
        (cfg.batch_size,), need_object, dtype=torch.bool, device=cfg.device
    )
    cond['is_loco'] = torch.ones((cfg.batch_size, ), dtype=torch.bool).to(cfg.device)
    forced_model_is_loco = cfg.get('force_model_is_loco', None)
    model_is_loco = True if forced_model_is_loco is None else bool(forced_model_is_loco)
    cond['model_is_loco'] = torch.full(
        (cfg.batch_size,), model_is_loco, dtype=torch.bool, device=cfg.device
    )
    cond['need_pi'] = torch.ones((cfg.batch_size, ), dtype=torch.bool).to(cfg.device)

    cond['start_location'] = torch.tensor(test_item['start_location']).float().to(cfg.device)
    cond['episode_num'] = max_episode

    return cond



def load_scene_sdf_data(scene_sdf_root):
    """Load SDF data and meta info for all scenes"""
    scene_sdf = {}
    scene_sdf_json = {}

    for file in os.listdir(scene_sdf_root):
        if not file.endswith('.npy'):
            continue
        scene_name = os.path.splitext(file)[0]
        if scene_name.endswith('_sdf'):
            scene_name = scene_name[:-4]
        sdf_path = os.path.join(scene_sdf_root, file)
        scene_sdf[scene_name] = np.load(sdf_path)

        json_path = os.path.join(scene_sdf_root, f'{file[:-4]}_info.json')
        if os.path.exists(json_path):
            scene_sdf_json[scene_name] = json.load(open(json_path, 'r'))

    return scene_sdf, scene_sdf_json

def compute_scene_sdf_penetration(human_verts, scene_name, scene_sdf, scene_sdf_json):
    """
    Compute scene-SDF penetration metrics for human vertices.
    Inputs:
        human_verts: vertex sequence [T, N, 3] (Y-up coordinate system)
        scene_name: scene name
        scene_sdf: scene SDF data dict
        scene_sdf_json: scene SDF meta-info dict
    Outputs:
        penetration_percent: average percentage of penetrating points
        penetration_mean: average penetration depth
        penetration_max: maximum penetration depth
        penetration_frame_ratio: ratio of penetrating frames
    """
    sdf_volume = scene_sdf[scene_name]  # [256, 256, 256]
    sdf_info = scene_sdf_json[scene_name]
    centroid = np.array(sdf_info['centroid'])  # [3]
    extents = np.array(sdf_info['extents'])    # [3]

    sdf_volume = torch.from_numpy(sdf_volume).float()
    human_verts = human_verts.float() if torch.is_tensor(human_verts) else torch.from_numpy(human_verts).float()
    device = human_verts.device
    sdf_volume = sdf_volume.to(device)

    T, N = human_verts.shape[:2]

    centroid = torch.tensor(centroid).to(device).float()
    extents = torch.tensor(extents).to(device).float()

    vertices = human_verts.reshape(1, -1, 3)

    # Normalize to [-1, 1]
    vertices_normalized = (vertices - centroid.reshape(1, 1, 3)) / (extents.reshape(1, 1, 3).max() / 2.0)

    sdf_grids = sdf_volume.unsqueeze(0).unsqueeze(0)  # [1, 1, 256, 256, 256]

    # grid_sample expects coordinate order [z, y, x]
    sdf_values = F.grid_sample(
        sdf_grids,
        vertices_normalized[:, :, [2, 1, 0]].view(1, T * N, 1, 1, 3),
        padding_mode='border',
        align_corners=True
    ).reshape(T, N)

    sdf_values = sdf_values * extents.max() / 2.

    penetration_masks = (sdf_values < 0)  # [T, N]
    penetration_percent = penetration_masks.float().mean().item()

    negative_distances = torch.minimum(sdf_values, torch.zeros_like(sdf_values))
    penetration_sum_per_frame = negative_distances.abs().sum(dim=-1)  # [T]
    penetration_s_mean = penetration_sum_per_frame.mean().item()

    penetration_s_max = penetration_sum_per_frame.max().item()

    penetrating_frames = (penetration_masks.sum(dim=-1) > 0)  # [T]
    penetration_frame_ratio = penetrating_frames.float().mean().item()

    return penetration_percent, penetration_s_mean, penetration_s_max, penetration_frame_ratio

def compute_metrics_for_sample(points_all, obj_trans, obj_rot, test_item,
                              obj_rest_verts, obj_sdf, obj_sdf_json, synhsi_dataset,
                              verts, joints, transformed_obj_verts, obj_name, scene_sdf, scene_sdf_json, human_faces):
    """Compute evaluation metrics for a single sample"""
    metrics = {}

    # Hand vertex index cache: read from disk only on first call, reused afterward
    hand_idxs = _get_hand_idxs()

    T = points_all.shape[0]

    # Foot height metric
    floor_height = determine_floor_height_and_contacts(joints.detach().cpu().numpy())
    metrics['feet_height'] = float(floor_height) * 100
    metrics.update(compute_raw_foot_metrics(joints.detach().cpu().numpy()))

    # Foot sliding metric
    sliding = compute_foot_sliding_for_smpl(joints.detach().cpu().numpy(), floor_height)
    metrics['foot_sliding'] = sliding

    # Hand-object penetration metric using hand-vertex SDF collision detection
    hand_verts = verts[:, hand_idxs, :]
    obj_trans_reshaped = obj_trans.reshape(-1, 3)
    obj_rot_mat = obj_rot.reshape(-1, 3, 3)

    hand_pen_loss_omomo, hand_pen_ratio = compute_collision(
        yup_to_zup(hand_verts), obj_sdf[obj_name], obj_sdf_json[obj_name],
        yup_to_zup_rotation_matrix(obj_rot_mat), yup_to_zup(obj_trans_reshaped)
    )
    metrics['hand_pen_loss_omomo'] = hand_pen_loss_omomo
    metrics['hand_pen_mean_depth_cm'] = hand_pen_loss_omomo
    metrics['hand_pen_ratio'] = hand_pen_ratio

    human_pen_loss_coarse_stage, human_pen_ratio = compute_collision(
        yup_to_zup(verts), obj_sdf[obj_name], obj_sdf_json[obj_name],
        yup_to_zup_rotation_matrix(obj_rot_mat), yup_to_zup(obj_trans_reshaped)
    )
    metrics['human_pen_loss_coarse_stage'] = human_pen_loss_coarse_stage * 10475 / 100
    metrics['human_pen_mean_depth_cm'] = human_pen_loss_coarse_stage
    metrics['human_pen_ratio'] = human_pen_ratio

    # Goal-reaching metric
    final_pelvis = joints[-1, 0, :]  # pelvis position of the last frame (joint 0)
    final_pelvis[1] = 0
    final_obj_trans = obj_trans[-1]

    target_pelvis = torch.tensor(test_item['pelvis_goal']).float().to(joints.device)
    target_obj = torch.tensor(test_item['object_goal']).float().to(joints.device)

    pelvis_error = torch.norm(final_pelvis - target_pelvis).item() * 100
    obj_error = torch.norm(final_obj_trans - target_obj).item() * 100

    metrics['xy_points_err'] = pelvis_error
    metrics['end_obj_trans_err'] = obj_error

    # One shared, versioned implementation supplies both the legacy aggregate
    # and the more diagnostic per-hand contact metrics for every backend.
    metrics.update(compute_hand_object_micro_metrics(
        joints, transformed_obj_verts, obj_trans_reshaped, obj_rot_mat,
        contact_threshold=0.05,
    ))

    # Scene-human penetration
    scene_name = test_item['scene_name']
    _, penetration_s_mean, penetration_s_max, penetration_frame_ratio = compute_scene_sdf_penetration(
        verts, scene_name, scene_sdf, scene_sdf_json
    )
    metrics['scene_human_penetration_s_mean'] = penetration_s_mean
    metrics['scene_human_penetration_s_max'] = penetration_s_max
    metrics['scene_human_penetration_frame_ratio'] = penetration_frame_ratio

    # Deterministic downsampling: metric values must not depend on how much RNG
    # a backend consumed during generation.
    T, Nv = transformed_obj_verts.shape[:2]
    if Nv > 10475:
        indices = torch.linspace(
            0, Nv - 1, 10475, device=transformed_obj_verts.device
        ).round().long()
        transformed_obj_verts_sampled = transformed_obj_verts[:, indices, :]
    else:
        transformed_obj_verts_sampled = transformed_obj_verts

    # Scene-object penetration
    _, obj_penetration_s_mean, obj_penetration_s_max, obj_penetration_frame_ratio = compute_scene_sdf_penetration(
        transformed_obj_verts_sampled, scene_name, scene_sdf, scene_sdf_json
    )
    metrics['scene_obj_penetration_s_mean'] = obj_penetration_s_mean
    metrics['scene_obj_penetration_s_max'] = obj_penetration_s_max
    metrics['scene_obj_penetration_frame_ratio'] = obj_penetration_frame_ratio

    return metrics

@hydra.main(version_base=None, config_path="config", config_name=os.environ.get("COARSE_STAGE_SAMPLE_CONFIG", "sample_stage1"))
def main(cfg: DictConfig) -> None:
    cfg.vis = True
    device = cfg.device
    unified_contract = validate_unified_inference_contract(cfg)
    validate_checkpoint_contract(cfg)

    if bool(cfg.get("contract_only", False)):
        model_body = _init_model_safe(cfg, device)
        _validate_loaded_model_state_keys(cfg, model_body)
        _validate_loaded_model_normalization(cfg, model_body)
        sampler_body = hydra.utils.instantiate(cfg.sampler.pelvis)
        print(
            "Unified contract-only PASS: "
            f"backend={cfg.unified_backend}, model={type(model_body).__module__}."
            f"{type(model_body).__name__}, sampler={type(sampler_body).__module__}."
            f"{type(sampler_body).__name__}",
            flush=True,
        )
        return

    random_seed = int(cfg.get('random_seed', 42))
    _seed_everything(random_seed)

    # Per-gender SMPL-X models (batch_size=1), created once and reused across all sequences.
    smplx_model_cache = {}

    # Load object geometry data
    rest_verts_root = os.path.realpath(os.path.abspath(str(cfg.object_root)))
    obj_rest_verts = {}
    obj_vert_normals = {}
    obj_faces = {}
    for file in os.listdir(rest_verts_root):
        if not file.endswith('.ply'):
            continue
        obj_name = file.split('.')[0]
        rest_obj_path = os.path.join(rest_verts_root, file)
        mesh = trimesh.load_mesh(rest_obj_path)
        rest_verts = np.asarray(mesh.vertices)
        obj_rest_verts[obj_name] = torch.from_numpy(zup_to_yup(rest_verts)).float().to(device)
        vert_normals = np.asarray(mesh.vertex_normals)
        obj_vert_normals[obj_name] = torch.from_numpy(zup_to_yup(vert_normals)).float().to(device)
        obj_faces[obj_name] = torch.from_numpy(np.asarray(mesh.faces)).to(device)

    recompute_bps = bool(cfg.get("recompute_transformed_obj_bps", False))
    object_bps_basis = None
    if recompute_bps:
        basis_path = str(cfg.get("object_bps_basis_path", "./bps.pt"))
        object_bps_basis = _load_checkpoint(basis_path)["obj"].clone()
        object_bps_basis = zup_to_yup(object_bps_basis).to(
            device=device, dtype=torch.float32
        )

    generation_only = bool(cfg.get('generation_only', False))

    # SDF assets are only needed for evaluation, not for motion generation.
    obj_sdf = {}
    obj_sdf_json = {}
    if not generation_only:
        if not cfg.get('object_sdf_root', None):
            raise ValueError('object_sdf_root is required when evaluation is enabled')
        object_sdf_root = os.path.realpath(
            os.path.abspath(str(cfg.object_sdf_root))
        )
        for file in os.listdir(object_sdf_root):
            if not file.endswith('.npy'):
                continue
            obj_name = file.split('.')[0]
            sdf_path = os.path.join(object_sdf_root, file)
            obj_sdf[obj_name] = np.load(sdf_path)
            obj_sdf_json[obj_name] = json.load(open(os.path.join(object_sdf_root, f'{file[:-4]}.json'), 'r'))

    scene_sdf, scene_sdf_json = {}, {}
    if not generation_only or bool(cfg.get('save_vis_npz', False)):
        if not cfg.get('scene_sdf_root', None):
            raise ValueError(
                'scene_sdf_root is required for evaluation or visualization'
            )
        scene_sdf_root = os.path.realpath(
            os.path.abspath(str(cfg.scene_sdf_root))
        )
        scene_sdf, scene_sdf_json = load_scene_sdf_data(scene_sdf_root)

    model_name = os.path.splitext(os.path.basename(_resolved_model_checkpoint_path(cfg)))[0]
    base_output_dir = os.path.realpath(os.path.abspath(str(cfg.output_dir)))
    os.makedirs(base_output_dir, exist_ok=True)
    manifest_path = os.path.join(base_output_dir, 'unified_inference_manifest.json')
    unified_manifest = build_unified_manifest(cfg, unified_contract)
    unified_manifest['sampling_records'] = []
    write_unified_manifest(manifest_path, unified_manifest)
    print(f"Unified inference manifest: {manifest_path}", flush=True)

    # Support both the original CoarseStage model and the InterWeave two-stage model.
    model_body = _init_model_safe(cfg, device)
    _validate_loaded_model_state_keys(cfg, model_body)
    _validate_loaded_model_normalization(cfg, model_body)

    json_data_dir = os.path.abspath(cfg.get(
        'test_data_dir',
        os.path.join(ROOT_DIR, 'data', 'hosi_test', 'data'),
    ))
    scene_files = sorted(f for f in os.listdir(json_data_dir) if f.endswith('.json'))
    max_scenes = int(cfg.get('max_scenes', 0))
    if max_scenes > 0:
        scene_files = scene_files[:max_scenes]

    all_scenes_metrics = []
    gen_time_list = []
    fps_list = []
    frames_list = []
    generated_count = 0

    skipped_scenes = 0

    # [Speedup] Dataset is built only once; later scenes only update scene-related data (see set_test_scene)
    synhsi_dataset = None
    sampler_body = None

    for scene_file in tqdm(scene_files, desc="Processing scenes"):
        scene_name = scene_file.split('.')[0]

        print(f"=== Processing scene: {scene_name} ===")

        with open(os.path.join(json_data_dir, scene_file), 'r') as f:
            test_data = json.load(f)

        max_items = int(cfg.get('max_items_per_scene', 0))
        if max_items > 0:
            test_data = test_data[:max_items]
        print(f"Scene {scene_name}: {len(test_data)} test items")

        # [Speedup] First scene builds the full dataset; later scenes only recompute scene-related data
        cfg.dataset.test_scene_name = scene_name
        if synhsi_dataset is None:
            dataset_class = _dataset_class_for_backend(str(cfg.unified_backend))
            synhsi_dataset = dataset_class(**cfg.dataset)
            apply_dataset_normalization(
                synhsi_dataset, cfg.get('dataset_norm_path', None)
            )
        else:
            synhsi_dataset.set_test_scene(scene_name)
        sampler_body = hydra.utils.instantiate(cfg.sampler.pelvis)
        sampler_body.set_dataset_and_model(synhsi_dataset, model_body)

        scene_metrics = []

        for test_idx, test_item in enumerate(tqdm(test_data, desc=f"Processing {scene_name}")):
            print(f"\n=== Test item {test_idx + 1}/{len(test_data)} ===")
            print(f"Scene: {test_item['scene_name']}, Object: {test_item['object_name']}")

            cond = get_guidance_from_json(cfg, test_item)

            data_idx = test_item['data_idx']
            data_dict = synhsi_dataset.__getitem__(data_idx)
            cond['raw_text'] = synhsi_dataset.text[data_idx][0]

            print(f"Text: {cond['raw_text']}, start location: {test_item['start_location']}, "
                  f"pelvis goal: {test_item['pelvis_goal']}, object goal: {test_item['object_goal']}")

            seq_name_dict = {0: data_dict['seq_name']}

            joints = data_dict['joints']
            mat = data_dict['mat']
            object_trans = data_dict['object_trans']
            object_rot_mat = data_dict['object_rot_mat']
            scene_flag = data_dict['scene_flag']
            text_clip_embedding = data_dict['text_clip_embedding']
            obj_bps_data = data_dict['obj_bps_data']
            obj_rot_mat_ref = data_dict['obj_rot_mat_ref']
            object_points = data_dict['object_points']
            end_pi = data_dict['end_pi']
            seq_length = data_dict['seg_len']
            contact_label = torch.from_numpy(data_dict['contact_label']).reshape(1, -1, 4).to(device)
            # Preserve the exact legacy test conditioning and autoregressive
            # sampling path used by the original e160 evaluation. The pre-fix
            # checkpoint's native-Y-up contract is handled only at the final
            # renderer boundary below, so goals and random samples stay
            # directly comparable with the previous run.
            global_rot_6d = data_dict['global_rot_6d'].reshape(1, -1, 22*6).to(device)
            rest_human_offsets = torch.from_numpy(
                data_dict['rest_human_offsets']
            ).to(device)
            betas = torch.from_numpy(data_dict['betas']).to(device)
            transl = torch.from_numpy(data_dict['transl']).to(device)
            gender = data_dict['gender']

            joints = torch.from_numpy(joints).to(device).reshape(1, -1, cfg.dataset.nb_joints*3)
            mat = torch.from_numpy(mat).to(device).reshape(1, 4, 4)
            object_trans = torch.from_numpy(object_trans).to(device).reshape(1, -1, 3)
            object_rot_mat = torch.from_numpy(object_rot_mat).to(device).reshape(1, -1, 9)
            text_clip_embedding = text_clip_embedding.to(device).unsqueeze(0)
            obj_bps_data = obj_bps_data.to(device).unsqueeze(0)
            if bool(cfg.get('zero_text_embedding', False)):
                text_clip_embedding = torch.zeros_like(text_clip_embedding)
            if bool(cfg.get('zero_obj_bps', False)):
                obj_bps_data = torch.zeros_like(obj_bps_data)
            obj_rot_mat_ref = torch.from_numpy(obj_rot_mat_ref).to(device).reshape(1, 3, 3)
            object_points = torch.from_numpy(object_points).reshape(1, -1, 3).to(device)

            cond['text_emb'] = text_clip_embedding

            mat_T = mat[0, :3, :3].T

            points_orig = sampler_body.dataset.denormalize_torch(joints)
            object_trans_orig = sampler_body.dataset.denormalize_torch(object_trans, is_object=True)

            theta = np.arctan2(-cond['pelvis_goal'].cpu().numpy()[2]+cond['start_location'].cpu().numpy()[2],
                                cond['pelvis_goal'].cpu().numpy()[0]-cond['start_location'].cpu().numpy()[0]) + np.pi/2
            rot_matrix = R.from_euler('y', theta).as_matrix()
            MAT = torch.from_numpy(rot_matrix).to(device).float()

            points_orig = points_orig.reshape(cfg.batch_size, cfg.max_window_size, cfg.dataset.nb_joints, 3) @ MAT.t()
            points_orig = points_orig.reshape(cfg.batch_size, cfg.max_window_size, cfg.dataset.nb_joints*3)

            object_trans_orig = object_trans_orig.reshape(cfg.batch_size, cfg.max_window_size, 3) @ MAT.t()
            object_points = object_points.reshape(cfg.batch_size, -1, 3) @ MAT.t()
            object_rot_mat = object_rot_mat.reshape(cfg.batch_size, cfg.max_window_size, 3, 3)

            translation_shift = points_orig[:, [0], :3] - cond['start_location']
            translation_shift[0, 0, 1] = 0.
            points_orig = points_orig.reshape(cfg.batch_size, -1, cfg.dataset.nb_joints, 3)
            points_orig[:, :, :] -= translation_shift
            points_orig = points_orig.reshape(cfg.batch_size, -1, 3*cfg.dataset.nb_joints)
            object_trans_orig[:, :, :] -= translation_shift
            object_points = object_points - translation_shift

            global_jrot_mat = transforms.rotation_6d_to_matrix(global_rot_6d.reshape(-1, 22, 6))
            global_jrot_mat = MAT @ global_jrot_mat
            global_rot_6d = transforms.matrix_to_rotation_6d(global_jrot_mat)

            if cond['is_loco'].any():
                start_loc = cond['start_location'].cpu().numpy()[[0, 2]]
                end_loc = cond['pelvis_goal'].cpu().numpy()[[0, 2]]
                trajectory = get_path(start_loc, end_loc, sampler_body.dataset)
                seg_len = math.ceil(np.sum(np.linalg.norm(trajectory[1:] - trajectory[:-1], axis=1)) / 0.8) + 1
            else:
                trajectory = None

            points_all = []
            global_rot_6d_all = []
            object_trans_all = []
            object_rot_mat_all_rel = []
            object_rot_mat_all = []

            _seq_gen_time = 0
            task_window_seeds = [
                _task_window_seed(random_seed, scene_name, test_idx, window_idx)
                for window_idx in range(seg_len)
            ]
            unified_manifest['sampling_records'].append({
                'scene_name': scene_name,
                'test_idx': int(test_idx),
                'object_name': str(test_item['object_name']),
                'num_windows': int(seg_len),
                'window_seeds': task_window_seeds,
            })
            write_unified_manifest(manifest_path, unified_manifest)

            for step in tqdm(range(seg_len), desc="Sampling windows"):
                print(f"  Window {step + 1}/{seg_len}")
                window_seed = task_window_seeds[step]
                # Reset immediately before all stochastic per-window operations.
                # This makes object subsampling and DDPM noise independent of
                # backend construction and checkpoint loading RNG consumption.
                _seed_everything(window_seed)
                print(f"  Unified window seed: {window_seed}")

                if step == 0:
                    obj_name = seq_name_dict[0].split('_')[1]
                    pred_obj_rot_mat_seg = (MAT @ mat_T @ object_rot_mat[:, 0, :].reshape(1, 3, 3) @ obj_rot_mat_ref).reshape(-1, 3, 3)
                    pred_seq_com_pos_seg = object_trans_orig[:, 0, :].reshape(-1, 3)
                    obj_rest_verts_seg = load_object_geometry_w_rest_geo(pred_obj_rot_mat_seg, pred_seq_com_pos_seg, obj_rest_verts[obj_name])
                    obj_rest_verts_seg = obj_rest_verts_seg.reshape(1, -1, 3)
                    indices = torch.randperm(obj_rest_verts_seg.shape[1])[:1024]
                    object_points = obj_rest_verts_seg[:, indices, :].reshape(1, 1024, 3)

                    mat = get_mat(cfg, points_orig, 0)

                    global_rot_6d = global_rot_6d.reshape(1, cfg.max_window_size, 22, 6)
                    init_global_rot_mat = transforms.rotation_6d_to_matrix(global_rot_6d[:, 0, 0, :]).reshape(1, 3, 3)
                    init_global_orient = transforms.matrix_to_axis_angle(init_global_rot_mat).cpu().numpy()
                    init_global_orient_euler = R.from_rotvec(init_global_orient).as_euler('zxy')
                    shift_euler = np.zeros_like(init_global_orient_euler)
                    shift_euler[:, 2] = -init_global_orient_euler[:, 2]
                    shift_rot_matrix = R.from_euler('zxy', shift_euler).as_matrix()

                    global_jrot_mat = transforms.rotation_6d_to_matrix(global_rot_6d)
                    global_jrot_mat = torch.from_numpy(shift_rot_matrix).float()[:, None, None].to(device) @ global_jrot_mat

                    mat[:, :3, :3] = torch.from_numpy(np.linalg.inv(shift_rot_matrix)).float().to(device)
                    init_joints = points_orig.reshape(cfg.batch_size, cfg.max_window_size, -1, 3)[:, 0, 0, :].float()
                    mat[:, 0, 3] = init_joints[:, 0]
                    mat[:, 2, 3] = init_joints[:, 2]

                    fixed_points = points_orig[:, :cfg.auto_regre_num, :].reshape(cfg.batch_size, cfg.auto_regre_num, cfg.dataset.nb_joints*3)
                    fixed_points = sampler_body.dataset.normalize_torch(transform_points(fixed_points, torch.inverse(mat)))

                    obj_fixed = object_trans_orig[:, :cfg.auto_regre_num].reshape(cfg.batch_size, cfg.auto_regre_num, -1)
                    obj_fixed = sampler_body.dataset.normalize_torch(transform_points(obj_fixed, torch.inverse(mat)), is_object=True)

                    obj_rot_fixed = object_rot_mat[:, :cfg.auto_regre_num].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    contact_fixed = contact_label[:, :cfg.auto_regre_num].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    global_rot_6d = transforms.matrix_to_rotation_6d(global_jrot_mat).reshape(cfg.batch_size, cfg.max_window_size, 22*6)
                    global_rot_6d_fixed = global_rot_6d[:, :cfg.auto_regre_num].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    fixed_points = torch.cat([fixed_points, global_rot_6d_fixed, obj_fixed, obj_rot_fixed, contact_fixed], dim=-1)

                    pi = data_dict['pi']
                else:
                    obj_name = seq_name_dict[0].split('_')[1]
                    pred_obj_rot_mat_seg = (MAT @ mat_T @ object_rot_mat[:, -cfg.auto_regre_num, :].reshape(1, 3, 3) @ obj_rot_mat_ref).reshape(-1, 3, 3)
                    pred_seq_com_pos_seg = obj_trans[:, -cfg.auto_regre_num, :].reshape(-1, 3)
                    obj_rest_verts_seg = load_object_geometry_w_rest_geo(pred_obj_rot_mat_seg, pred_seq_com_pos_seg, obj_rest_verts[obj_name])
                    obj_rest_verts_seg = obj_rest_verts_seg.reshape(1, -1, 3)
                    indices = torch.randperm(obj_rest_verts_seg.shape[1])[:1024]
                    object_points = obj_rest_verts_seg[:, indices, :].reshape(1, 1024, 3)

                    mat = get_mat(cfg, points, -cfg.auto_regre_num)
                    global_rot_6d = global_rot_6d.reshape(1, cfg.max_window_size, 22, 6)

                    init_global_rot_mat = transforms.rotation_6d_to_matrix(global_rot_6d[:, -cfg.auto_regre_num, 0, :]).reshape(1, 3, 3)
                    init_global_orient = transforms.matrix_to_axis_angle(init_global_rot_mat).cpu().numpy()
                    init_global_orient_euler = R.from_rotvec(init_global_orient).as_euler('zxy')
                    shift_euler = np.zeros_like(init_global_orient_euler)
                    shift_euler[:, 2] = -init_global_orient_euler[:, 2]
                    shift_rot_matrix = R.from_euler('zxy', shift_euler).as_matrix()

                    global_jrot_mat = transforms.rotation_6d_to_matrix(global_rot_6d)
                    global_jrot_mat = torch.from_numpy(shift_rot_matrix).float()[:, None, None].to(device) @ global_jrot_mat

                    mat[:, :3, :3] = torch.from_numpy(np.linalg.inv(shift_rot_matrix)).float().to(device)
                    init_joints = points.reshape(cfg.batch_size, cfg.max_window_size, -1, 3)[:, -cfg.auto_regre_num, 0, :].float()
                    mat[:, 0, 3] = init_joints[:, 0]
                    mat[:, 2, 3] = init_joints[:, 2]

                    fixed_points = points[:, -cfg.auto_regre_num:, :].reshape(cfg.batch_size, cfg.auto_regre_num, cfg.dataset.nb_joints*3)
                    fixed_points = sampler_body.dataset.normalize_torch(transform_points(fixed_points, torch.inverse(mat)))

                    obj_fixed = obj_trans[:, -cfg.auto_regre_num:].reshape(cfg.batch_size, cfg.auto_regre_num, -1)
                    obj_fixed = sampler_body.dataset.normalize_torch(transform_points(obj_fixed, torch.inverse(mat)), is_object=True)

                    obj_rot_fixed = object_rot_mat[:, -cfg.auto_regre_num:].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    global_rot_6d = transforms.matrix_to_rotation_6d(global_jrot_mat).reshape(cfg.batch_size, cfg.max_window_size, 22*6)
                    global_rot_6d_fixed = global_rot_6d[:, -cfg.auto_regre_num:].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    fixed_contact_label = contact_label[:, -cfg.auto_regre_num:].reshape(cfg.batch_size, cfg.auto_regre_num, -1)

                    fixed_points = torch.cat([fixed_points, global_rot_6d_fixed, obj_fixed, obj_rot_fixed, fixed_contact_label], dim=-1)

                if recompute_bps:
                    obj_bps_data = recompute_object_bps_deltas(
                        object_bps_basis,
                        obj_rest_verts_seg,
                        pred_seq_com_pos_seg,
                        chunk_size=int(cfg.get("object_bps_chunk_size", 256)),
                    )

                phase = 0
                speed_inter = 3
                pi = torch.tensor([int((step + phase) * (cfg.max_window_size - cfg.auto_regre_num) * speed_inter)]).to(device=cfg.device, dtype=torch.long)
                end_pi = pi + torch.tensor([int(cfg.max_window_size * speed_inter)]).to(device=cfg.device, dtype=torch.long)

                assume_seg_len = seg_len
                seq_length = torch.tensor([int(assume_seg_len * (cfg.max_window_size - cfg.auto_regre_num) * speed_inter + 6)]).to(device=cfg.device, dtype=torch.long)

                human_dict = {
                    'rest_human_offsets': rest_human_offsets,
                    'betas': betas,
                    'transl': transl,
                    'gender': gender
                }

                _seq_start_time = time.time()
                info_dict = sample_step(cfg, step, mat, fixed_points, sampler_body, cond, trajectory, pi, end_pi, seq_length, obj_bps_data, object_points, obj_rest_verts, obj_vert_normals, seq_name_dict, obj_rot_mat_ref, human_dict, MAT @ mat_T)
                _seq_end_time = time.time()
                _seq_gen_time += _seq_end_time - _seq_start_time

                points = info_dict['points_orig'].clone()
                obj_trans = info_dict['obj_trans_orig'].clone()
                object_rot_mat = info_dict['object_rot_mat'].clone()
                contact_label = info_dict['contact_label'].clone()
                global_rot_6d = info_dict['global_rot_6d'].clone()

                object_rot_mat_global = (MAT @ mat_T @ object_rot_mat.reshape(cfg.max_window_size, 3, 3) @ obj_rot_mat_ref).reshape(object_rot_mat.shape)

                if step == seg_len - 1:
                    points_all.append(points.cpu().numpy())
                    object_trans_all.append(obj_trans.cpu().numpy())
                    object_rot_mat_all.append(object_rot_mat_global.cpu().numpy())
                    object_rot_mat_all_rel.append(object_rot_mat.cpu().numpy())
                    global_rot_6d_all.append(global_rot_6d.cpu().numpy())
                else:
                    points_all.append(points.cpu().numpy()[:, :-cfg.auto_regre_num])
                    object_trans_all.append(obj_trans.cpu().numpy()[:, :-cfg.auto_regre_num])
                    object_rot_mat_all.append(object_rot_mat_global.cpu().numpy()[:, :-cfg.auto_regre_num])
                    object_rot_mat_all_rel.append(object_rot_mat.cpu().numpy()[:, :-cfg.auto_regre_num])
                    global_rot_6d_all.append(global_rot_6d.cpu().numpy()[:, :-cfg.auto_regre_num])


            points_all = torch.from_numpy(np.concatenate(points_all, axis=1)).reshape(cfg.batch_size, -1, cfg.dataset.nb_joints, 3)
            object_trans_all = np.concatenate(object_trans_all, axis=1).reshape(-1, 3)
            object_rot_mat_all = np.concatenate(object_rot_mat_all, axis=1).reshape(-1, 9)
            global_rot_6d_all = torch.from_numpy(np.concatenate(global_rot_6d_all, axis=1)).reshape(-1, 22, 6)

            obj_trans, obj_rot_mat = interp_object(object_trans_all, object_rot_mat_all, cfg.interp_s)
            obj_trans, obj_rot_mat = torch.from_numpy(obj_trans).to(device).float(), torch.from_numpy(obj_rot_mat).to(device).reshape(-1, 3, 3).float()

            points_all = interpolate_joints(points_all.reshape(-1, 3*(cfg.dataset.nb_joints)), scale=cfg.interp_s)

            global_rot_mat_all = transforms.rotation_6d_to_matrix(global_rot_6d_all.reshape(-1, 22, 6))
            local_jrot_mat_all = sampler_body.dataset.quat_ik_torch(global_rot_mat_all.reshape(-1, 22, 3, 3))
            local_rot_q_all = transforms.matrix_to_quaternion(local_jrot_mat_all)
            local_rot_q_all = interp_jrot(local_rot_q_all, cfg.interp_s).reshape(-1, 22, 4)
            local_rot_mat_all = transforms.quaternion_to_matrix(local_rot_q_all).reshape(-1, 22, 3, 3)

            if bool(cfg.get('fit_pose_to_joints', False)):
                pose_fit_device = torch.device(cfg.device)
                fit_target = points_all.reshape(-1, 28, 3).to(pose_fit_device)
                local_rot_mat_all, pose_fit_stats = fit_local_rotations_to_joints(
                    sampler_body.dataset,
                    fit_target,
                    local_rot_mat_all.to(pose_fit_device),
                    rest_human_offsets.to(pose_fit_device),
                    steps=int(cfg.get('pose_fit_steps', 200)),
                    lr=float(cfg.get('pose_fit_lr', 0.05)),
                    foot_weight=float(cfg.get('pose_fit_foot_weight', 5.0)),
                    temporal_weight=float(cfg.get('pose_fit_temporal_weight', 1e-3)),
                    prior_weight=float(cfg.get('pose_fit_prior_weight', 1e-4)),
                )
                print(f"Position-to-rotation FK fit: {pose_fit_stats}", flush=True)

            if gender not in smplx_model_cache:
                smplx_model_cache[gender] = create_smplx_model(gender, device, batch_size=1)
            generated_pelvis = points_all.reshape(-1, 28, 3)[:, 0, :].to(device)
            if bool(cfg.get('native_yup_checkpoint_compat', False)):
                # The old unified checkpoint learned native SMPL-X Y-up local
                # rotations. Reconstruct in that native frame, then translate
                # the complete mesh so its pelvis exactly follows the generated
                # position branch. This removes the 90-degree legacy-renderer
                # error without changing sampling or autoregressive state.
                pose_pred = transforms.matrix_to_axis_angle(local_rot_mat_all).reshape(-1, 22, 3).to(device)
                zero_trans = torch.zeros_like(generated_pelvis)
                human_verts, joints = run_smplx_model(
                    pose_pred,
                    zero_trans,
                    betas[None].repeat(zero_trans.shape[0], 1),
                    gender,
                    joints_ind=SMPLX_JOINTS_28,
                    smpl_model=smplx_model_cache[gender],
                )
                human_verts, joints, root_trans = align_smplx_to_generated_pelvis(
                    human_verts, joints, generated_pelvis
                )
            else:
                root_trans = yup_to_zup(generated_pelvis + transl)
                pose_pred = yup_to_zup(
                    transforms.matrix_to_axis_angle(local_rot_mat_all)
                ).reshape(-1, 22, 3).to(device)
                human_verts, joints = run_smplx_model(
                    pose_pred,
                    root_trans,
                    betas[None].repeat(root_trans.shape[0], 1),
                    gender,
                    joints_ind=SMPLX_JOINTS_28,
                    smpl_model=smplx_model_cache[gender],
                )
                human_verts, joints = zup_to_yup(human_verts), zup_to_yup(joints)
            human_faces = smplx_model_cache[gender].faces

            rest_verts = obj_rest_verts[obj_name][None].repeat(obj_rot_mat.shape[0], 1, 1)
            transformed_obj_verts = obj_rot_mat.bmm(rest_verts.transpose(1, 2)) + obj_trans[:, :, None]
            transformed_obj_verts = transformed_obj_verts.transpose(1, 2)  # T X Nv X 3

            if bool(cfg.get('save_motion_params', False)):
                motion_params_dir = os.path.join(base_output_dir, 'motion_params', model_name, scene_name)
                os.makedirs(motion_params_dir, exist_ok=True)
                motion_params = {
                    'seq_name': f"{scene_name}_{test_idx:04d}_{obj_name}",
                    'human_motion': {
                        'pose_pred': pose_pred.detach().cpu().numpy(),
                        'root_trans': root_trans.detach().cpu().numpy(),
                        'betas': betas.detach().cpu().numpy(),
                        'gender': gender,
                        'smplx_param_frame': (
                            'native_y_up_pelvis_aligned'
                            if bool(cfg.get('native_yup_checkpoint_compat', False))
                            else 'legacy_z_up'
                        ),
                    },
                    'object_motion': {
                        'obj_trans': obj_trans.detach().cpu().numpy(),
                        'obj_rot_mat': obj_rot_mat.detach().cpu().numpy(),
                        'obj_name': obj_name,
                    },
                    'condition': {
                        'unified_inference_schema': UNIFIED_INFERENCE_SCHEMA,
                        'metric_suite': METRIC_SUITE_VERSION,
                        'backend': str(cfg.unified_backend),
                        'base_seed': random_seed,
                        'noise_policy': NOISE_POLICY,
                        'scene_name': test_item['scene_name'],
                        'object_name': test_item['object_name'],
                        'raw_text': cond['raw_text'],
                        'start_location': test_item['start_location'],
                        'pelvis_goal': test_item['pelvis_goal'],
                        'object_goal': test_item['object_goal'],
                        'native_yup_checkpoint_compat': bool(
                            cfg.get('native_yup_checkpoint_compat', False)
                        ),
                        'checkpoint_human_rotation_basis': (
                            'native_yup_smplx_global'
                            if bool(cfg.get('native_yup_checkpoint_compat', False))
                            else 'legacy_coarse_stage_smplx_global'
                        ),
                        'render_human_rotation_basis': (
                            'native_yup_smplx_global'
                            if bool(cfg.get('native_yup_checkpoint_compat', False))
                            else 'legacy_coarse_stage_smplx_global'
                        ),
                    },
                }
                param_path = os.path.join(
                    motion_params_dir,
                    f"{scene_name}_{test_idx:04d}_{obj_name}_motion_params.pkl",
                )
                with open(param_path, 'wb') as f:
                    pkl.dump(motion_params, f)
                print(f"  motion_params saved: {param_path}")

            if bool(cfg.get('save_vis_npz', False)):
                sdf = np.asarray(scene_sdf[scene_name])
                sdf_info = scene_sdf_json[scene_name]
                surface_idx = np.argwhere(np.abs(sdf) <= float(cfg.get('vis_sdf_band', 0.02)))
                max_scene_points = int(cfg.get('max_scene_points', 100000))
                if len(surface_idx) > max_scene_points:
                    select = np.linspace(0, len(surface_idx) - 1, max_scene_points, dtype=np.int64)
                    surface_idx = surface_idx[select]
                if len(surface_idx):
                    extents = np.asarray(sdf_info['extents'], dtype=np.float32)
                    centroid = np.asarray(sdf_info['centroid'], dtype=np.float32)
                    lower = centroid - extents / 2.0
                    denom = np.maximum(np.asarray(sdf.shape, dtype=np.float32) - 1.0, 1.0)
                    scene_points = lower + surface_idx.astype(np.float32) / denom * extents
                else:
                    scene_points = np.zeros((0, 3), dtype=np.float32)

                vis_path = os.path.join(
                    base_output_dir,
                    f'{scene_name}_item{test_idx:03d}_{model_name}_viser.npz',
                )
                np.savez_compressed(
                    vis_path,
                    human_vertices=human_verts.detach().cpu().numpy().astype(np.float32),
                    human_faces=np.asarray(human_faces, dtype=np.int32),
                    object_vertices=transformed_obj_verts.detach().cpu().numpy().astype(np.float32),
                    object_faces=obj_faces[obj_name].detach().cpu().numpy().astype(np.int32),
                    scene_points=scene_points.astype(np.float32),
                    joints=joints.detach().cpu().numpy().astype(np.float32),
                    scene_name=np.asarray(scene_name),
                    object_name=np.asarray(obj_name),
                    text=np.asarray(cond['raw_text']),
                )
                print(f'Viser geometry saved to: {vis_path}')

            _num_frames = int(joints.shape[0])
            _seq_fps = _num_frames / _seq_gen_time if _seq_gen_time > 0 else 0.0
            gen_time_list.append(_seq_gen_time)
            fps_list.append(_seq_fps)
            frames_list.append(_num_frames)
            generated_count += 1
            print(f"Sequence generation time: {_seq_gen_time:.4f}s, frames: {_num_frames}, FPS: {_seq_fps:.3f}")

            if bool(cfg.get('generation_only', False)):
                print("Generation-only mode: skipping test-split evaluation metrics.")
                continue

            print("Computing evaluation metrics...")
            metrics = compute_metrics_for_sample(
                points_all, obj_trans, obj_rot_mat,
                test_item, obj_rest_verts, obj_sdf, obj_sdf_json, synhsi_dataset,
                human_verts, joints, transformed_obj_verts, obj_name,
                scene_sdf, scene_sdf_json, human_faces
            )

            completed = (metrics['xy_points_err'] < 10.0 and metrics['end_obj_trans_err'] < 10.0)
            metrics['completed'] = completed
            metrics['scene_name'] = test_item['scene_name']
            metrics['object_name'] = test_item['object_name']
            metrics['test_idx'] = test_idx
            metrics['backend'] = str(cfg.unified_backend)
            metrics['metric_suite'] = METRIC_SUITE_VERSION

            scene_metrics.append(metrics)

            print(f"  feet_height: {metrics['feet_height']:.2f}")
            print(f"  foot_sliding: {metrics['foot_sliding']:.2f}")
            print(f"  hand_pen_loss_omomo: {metrics['hand_pen_loss_omomo']:.2f}")
            print(f"  hand_pen_ratio: {metrics['hand_pen_ratio']:.2f}")
            print(f"  human_pen_loss_coarse_stage: {metrics['human_pen_loss_coarse_stage']:.2f}")
            print(f"  human_pen_ratio: {metrics['human_pen_ratio']:.2f}")
            print(f"  xy_points_err: {metrics['xy_points_err']:.2f}")
            print(f"  end_obj_trans_err: {metrics['end_obj_trans_err']:.2f}")
            print(f"  contact_percent: {metrics['contact_percent']:.2f}")
            print(f"  scene_human_penetration_s_mean: {metrics['scene_human_penetration_s_mean']:.2f}")
            print(f"  scene_human_penetration_s_max: {metrics['scene_human_penetration_s_max']:.2f}")
            print(f"  scene_human_penetration_frame_ratio: {metrics['scene_human_penetration_frame_ratio']:.3f}")
            print(f"  scene_obj_penetration_s_mean: {metrics['scene_obj_penetration_s_mean']:.2f}")
            print(f"  scene_obj_penetration_s_max: {metrics['scene_obj_penetration_s_max']:.2f}")
            print(f"  scene_obj_penetration_frame_ratio: {metrics['scene_obj_penetration_frame_ratio']:.3f}")
            print(f"  completed: {completed}")

        if scene_metrics:
            all_scenes_metrics.extend(scene_metrics)

    if bool(cfg.get('generation_only', False)):
        unified_manifest['status'] = 'complete'
        unified_manifest['completed_at'] = datetime.now(timezone.utc).isoformat()
        unified_manifest['result'] = {
            'generation_only': True,
            'total_samples': generated_count,
            'completed_samples': generated_count,
        }
        write_unified_manifest(manifest_path, unified_manifest)
        print(
            f"Generation-only inference complete: {generated_count} samples saved "
            f"under {base_output_dir}",
            flush=True,
        )
        return

    if all_scenes_metrics:
        print(f"\n=== Overall Evaluation Results ===")

        statistics = {}
        for metric_name in METRIC_NAMES:
            values = [m[metric_name] for m in all_scenes_metrics if metric_name in m and m[metric_name] is not None]
            if values:
                statistics[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values)
                }

        completed_count = sum(1 for m in all_scenes_metrics if m.get('completed', False))
        statistics['completion_rate'] = completed_count / len(all_scenes_metrics)
        statistics['total_samples'] = len(all_scenes_metrics)
        statistics['completed_samples'] = completed_count

        pooled_statistics = {}
        for pooled_name, (numerator_name, denominator_name, _unit) in POOLED_METRIC_SPECS.items():
            numerator = float(sum(float(m[numerator_name]) for m in all_scenes_metrics))
            denominator = float(sum(float(m[denominator_name]) for m in all_scenes_metrics))
            pooled_statistics[pooled_name] = {
                'value': numerator / denominator if denominator > 0.0 else None,
                'numerator_sum': numerator,
                'denominator_sum': denominator,
            }

        generation_metrics = None
        if gen_time_list and fps_list and frames_list:
            generation_metrics = {
                'aits': float(np.mean(gen_time_list)),
                'avg_fps': float(np.mean(fps_list)),
                'avg_frames_per_seq': float(np.mean(frames_list))
            }

        evaluation_results = {
            'model_name': model_name,
            'unified_inference': {
                'schema': UNIFIED_INFERENCE_SCHEMA,
                'metric_suite': METRIC_SUITE_VERSION,
                'evaluation_type': EVALUATION_TYPE,
                'coordinate_contract': unified_contract['coordinate_contract'],
                'backend': str(cfg.unified_backend),
                'checkpoint_sha256': unified_manifest['checkpoint']['sha256'],
                'smoke_test_mode': bool(cfg.smoke_test_mode),
                'timesteps': int(cfg.comparison_timesteps),
            },
            'individual_metrics': all_scenes_metrics,
            'statistics': statistics,
            'pooled_statistics': pooled_statistics,
            'summary': {
                'total_evaluated': len(all_scenes_metrics),
                'completion_rate': statistics['completion_rate'],
                'key_metrics': {
                    'avg_feet_height': statistics.get('feet_height', {}).get('mean', 0),
                    'avg_foot_sliding': statistics.get('foot_sliding', {}).get('mean', 0),
                    'avg_hand_pen_loss_omomo': statistics.get('hand_pen_loss_omomo', {}).get('mean', 0),
                    'avg_hand_pen_ratio': statistics.get('hand_pen_ratio', {}).get('mean', 0),
                    'avg_human_pen_loss_coarse_stage': statistics.get('human_pen_loss_coarse_stage', {}).get('mean', 0),
                    'avg_human_pen_ratio': statistics.get('human_pen_ratio', {}).get('mean', 0),
                    'avg_pelvis_error': statistics.get('xy_points_err', {}).get('mean', 0),
                    'avg_object_error': statistics.get('end_obj_trans_err', {}).get('mean', 0),
                    'avg_contact_percent': statistics.get('contact_percent', {}).get('mean', 0),
                    'avg_scene_human_penetration_s_mean': statistics.get('scene_human_penetration_s_mean', {}).get('mean', 0),
                    'avg_scene_human_penetration_s_max': statistics.get('scene_human_penetration_s_max', {}).get('mean', 0),
                    'avg_scene_human_penetration_frame_ratio': statistics.get('scene_human_penetration_frame_ratio', {}).get('mean', 0),
                    'avg_scene_obj_penetration_s_mean': statistics.get('scene_obj_penetration_s_mean', {}).get('mean', 0),
                    'avg_scene_obj_penetration_s_max': statistics.get('scene_obj_penetration_s_max', {}).get('mean', 0),
                    'avg_scene_obj_penetration_frame_ratio': statistics.get('scene_obj_penetration_frame_ratio', {}).get('mean', 0)
                }
            }
        }

        if generation_metrics is not None:
            evaluation_results['summary']['generation_metrics'] = generation_metrics

        if cfg.save_results_json:
            overall_eval_path = os.path.join(base_output_dir, 'overall_evaluation_summary.json')
            with open(overall_eval_path, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=convert_to_serializable)
            unified_manifest['status'] = 'complete'
            unified_manifest['completed_at'] = datetime.now(timezone.utc).isoformat()
            unified_manifest['result'] = {
                'path': os.path.abspath(overall_eval_path),
                'sha256': _file_sha256(overall_eval_path),
                'total_samples': len(all_scenes_metrics),
                'completed_samples': completed_count,
            }
            write_unified_manifest(manifest_path, unified_manifest)
            print(f"\nAll results saved to: {base_output_dir}")

        print(f"Total evaluated: {len(all_scenes_metrics)} samples")
        print(f"Skipped scenes: {skipped_scenes}")
        print(f"Processed scenes: {len(scene_files) - skipped_scenes}")
        print(f"Task completion rate: {statistics['completion_rate']:.2%}")

        summary = evaluation_results['summary']['key_metrics']
        print(f"\nKey Metrics (Average):")
        print(f"  Feet Height: {summary['avg_feet_height']:.2f}")
        print(f"  Foot Sliding: {summary['avg_foot_sliding']:.2f}")
        print(f"  Hand Penetration Loss: {summary['avg_hand_pen_loss_omomo']:.2f}")
        print(f"  Hand Penetration Ratio: {summary['avg_hand_pen_ratio']:.3f}")
        print(f"  Human Penetration Loss: {summary['avg_human_pen_loss_coarse_stage']:.2f}")
        print(f"  Human Penetration Ratio: {summary['avg_human_pen_ratio']:.3f}")
        print(f"  Pelvis Position Error: {summary['avg_pelvis_error']:.2f}")
        print(f"  Object Position Error: {summary['avg_object_error']:.2f}")
        print(f"  Contact Percentage: {summary['avg_contact_percent']:.2f}")
        print(f"  Scene-Human Penetration Mean: {summary['avg_scene_human_penetration_s_mean']:.2f}")
        print(f"  Scene-Human Penetration Max: {summary['avg_scene_human_penetration_s_max']:.2f}")
        print(f"  Scene-Human Penetration Frame Ratio: {summary['avg_scene_human_penetration_frame_ratio']:.3f}")
        print(f"  Scene-Object Penetration Mean: {summary['avg_scene_obj_penetration_s_mean']:.2f}")
        print(f"  Scene-Object Penetration Max: {summary['avg_scene_obj_penetration_s_max']:.2f}")
        print(f"  Scene-Object Penetration Frame Ratio: {summary['avg_scene_obj_penetration_frame_ratio']:.3f}")

        if gen_time_list and fps_list and frames_list:
            print("\n=== Generation Latency and Rate Statistics (all sequences) ===")
            print(f"AITS (avg inference time per sequence): {generation_metrics['aits']:.4f}s")
            print(f"FPS (avg frame rate): {generation_metrics['avg_fps']:.3f}")
            print(f"Avg frames per sequence: {generation_metrics['avg_frames_per_seq']:.1f}")
    else:
        print("No test items successfully processed!")

if __name__ == "__main__":
    os.environ['HYDRA_FULL_ERROR'] = '1'
    os.environ.setdefault(
        'ROOT_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    )

    OmegaConf.register_new_resolver("times", lambda x, y: int(x) * int(y))
    main()
