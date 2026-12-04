import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from torch.optim import Adam
from utils import *
from constants import *
import os
from torch.utils.tensorboard import SummaryWriter
import datetime
import hashlib
import json
import random
import numpy as np

TRAIN_SOURCE_PATH = os.path.realpath(__file__)

os.environ['ROOT_DIR'] = '..'
os.environ['HYDRA_FULL_ERROR'] = '1'
os.environ['CURRENT_TIME'] = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['NCCL_P2P_DISABLE'] = '0'
os.environ['NCCL_IB_DISABLE'] = '0'

import sys
sys.path.append(os.path.join(os.environ['ROOT_DIR'], 'code'))

# batch fields consumed by the training step (the only tensors moved to GPU each iteration;
# GT / metadata fields returned by the dataset are intentionally left on CPU)
TRAIN_BATCH_KEYS = (
    'joints', 'mat', 'object_trans', 'object_rot_mat', 'scene_flag',
    'text_clip_embedding', 'pelvis_goal', 'scene_goal', 'object_goal',
    'need_scene', 'need_pelvis_dir', 'pi', 'need_pi', 'is_loco', 'is_object',
    'obj_bps_data', 'obj_rot_mat_ref', 'rest_pose_obj_nn_pts', 'rest_pose_obj_normals',
    'transformed_obj_verts', 'object_points',
    'global_rot_6d', 'contact_label', 'rest_human_offsets', 'seg_len', 'end_pi',
)


GEOMETRY_LOSS_WEIGHTS = {
    'loss_hoi_wrist': 'loss_w_hoi_wrist',
    'loss_hoi_surface': 'loss_w_hoi_surface',
    'loss_hoi_penetration': 'loss_w_hoi_penetration',
    'loss_obj_velocity': 'loss_w_obj_velocity',
    'loss_foot_skating': 'loss_w_foot_skating',
}


class DistributedSourceWeightedSampler(Sampler):
    """Deterministic replacement sampler with an explicit source mixture.

    Epoch length is independent of the number of unified windows, making
    update-matched comparisons against legacy CoarseStage meaningful.
    """

    def __init__(
        self, dataset, source_weights, samples_per_epoch, num_replicas, rank,
        seed=0, balance_source_groups=True,
    ):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.balance_source_groups = bool(balance_source_groups)
        self.num_samples = int((int(samples_per_epoch) + self.num_replicas - 1) // self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

        windows = getattr(getattr(dataset, "unified", None), "windows", None)
        if windows is None:
            raise TypeError("source-weighted sampling requires the unified dataset adapter")
        aliases = {"omomo": "omomo_occ", "omomo-occ": "omomo_occ"}
        labels = [aliases.get(str(item["source"]), str(item["source"])) for item in windows]
        groups = [str(item.get("group_id", item["sample_id"])) for item in windows]
        counts = {label: labels.count(label) for label in sorted(set(labels))}
        requested = {str(key): float(value) for key, value in source_weights.items()}
        missing = sorted(set(requested) - set(counts))
        if missing:
            raise ValueError(f"source_sampling_weights contains absent sources: {missing}")
        total_requested = sum(requested.values())
        if total_requested <= 0:
            raise ValueError("source_sampling_weights must have positive total weight")
        requested = {key: value / total_requested for key, value in requested.items()}
        group_sizes = {}
        source_groups = {}
        for label, group in zip(labels, groups):
            group_sizes[(label, group)] = group_sizes.get((label, group), 0) + 1
            source_groups.setdefault(label, set()).add(group)
        if self.balance_source_groups:
            weights = [
                requested.get(label, 0.0)
                / max(1, len(source_groups[label]))
                / group_sizes[(label, group)]
                for label, group in zip(labels, groups)
            ]
        else:
            # Uniform windows within each source, matching legacy CoarseStage's
            # per-window exposure instead of over-weighting short groups.
            weights = [
                requested.get(label, 0.0) / max(1, counts[label])
                for label in labels
            ]
        self.weights = torch.tensor(weights, dtype=torch.double)
        if not torch.any(self.weights > 0):
            raise ValueError("source_sampling_weights selected no training samples")
        self.source_counts = counts
        self.source_group_counts = {
            label: len(groups_for_source)
            for label, groups_for_source in source_groups.items()
        }
        self.source_weights = requested

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=generator
        ).tolist()
        rank_positions = range(self.rank, self.total_size, self.num_replicas)
        # The deterministic global draw position lets the unified adapter
        # choose a fresh BPS reference when replacement sampling repeats the
        # same window within one epoch. DataLoader accepts arbitrary index
        # objects, and this sampler is restricted to that adapter.
        return iter(
            (indices[position], position) for position in rank_positions
        )

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


def _sha256(path):
    path = os.fspath(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_metadata(cfg, dataset, epoch, global_step):
    sampler_cfg = list(cfg.sampler.values())[0]
    diffusion_state_space = str(sampler_cfg.get("state_space", "legacy232"))
    root = os.fspath(getattr(dataset, "root", ""))
    artifact_paths = {
        "norm": os.path.join(root, "norm.npy"),
        "windows_train": os.path.join(root, "windows_train.jsonl"),
        "bps_index": os.path.join(root, "bps", "index.json"),
    }
    native_stats_path = os.fspath(cfg.get("normalization_stats", "") or "")
    if native_stats_path:
        artifact_paths["native229_normalization"] = native_stats_path
    random_frame_bps = bool(cfg.dataset.get("use_random_frame_bps", False))
    if random_frame_bps:
        # The compact sequence index contains the SHA256 of the large
        # full-sequence BPS array, so checkpoints bind the data without
        # re-hashing ~30 GiB at every save interval.
        artifact_paths["bps_sequence_index"] = os.path.join(
            root, "bps", "sequence_index.json"
        )
    overlay_root = os.fspath(cfg.dataset.get("plain_text_overlay", ""))
    if overlay_root:
        artifact_paths.update({
            "plain_text_features": os.path.join(overlay_root, "text_features.npy"),
            "plain_text_index": os.path.join(overlay_root, "text_to_index.json"),
            "plain_text_metadata": os.path.join(overlay_root, "metadata.json"),
        })
    artifacts = {
        name: {"path": path, "sha256": _sha256(path)}
        for name, path in artifact_paths.items() if os.path.isfile(path)
    }
    code_root = os.path.dirname(TRAIN_SOURCE_PATH)
    source_paths = {
        "train": TRAIN_SOURCE_PATH,
        "sampler": os.path.join(code_root, "models", "coarse_diffusion.py"),
        "model": os.path.join(code_root, "models", "stage1_denoiser.py"),
        "adapter": os.path.join(code_root, "datasets", "interweave_coarse_stage_adapter.py"),
        "unified_reader": os.path.join(root, "reader.py"),
    }
    sources = {
        name: {"path": path, "sha256": _sha256(path)}
        for name, path in source_paths.items() if os.path.isfile(path)
    }
    return {
        "format_version": 7,
        "training_objective": str(cfg.sample_type),
        "state_contract": {
            "external_layout": "legacy_coarse_stage_232",
            "internal_layout": "hosi_global18_local211",
            "diffusion_state_space": diffusion_state_space,
            "diffusion_channel": int(sampler_cfg.channel),
            "q_sample_order": (
                "clean_legacy232_to_normalized_native229_then_q_sample"
                if diffusion_state_space == "native229"
                else "q_sample_legacy232_then_model_adapter"
            ),
            "human_global_rotation_basis": str(
                cfg.get(
                    "human_global_rotation_basis",
                    "stage1_compat_unspecified",
                )
            ),
            "smplx_param_frame": str(
                cfg.get("smplx_param_frame", "stage1_compat_unspecified")
            ),
            "render_frame": str(cfg.get("render_frame", "metric_y_up")),
            "is_loco_policy": "text_not_sit_or_lie",
            "object_goal_policy": "terminal_minus_4",
            "progress_policy": "omomo_lingo_window_progress_with_jitter__trumans_action_window_zero",
            "bps_policy": (
                "random_full_source_sequence_precomputed_deterministic_blake2b"
                if random_frame_bps
                else "fixed_window_first_frame_precomputed"
            ),
            "source_sampling_policy": (
                "source_weighted_group_balanced_replacement"
                if bool(cfg.get("balance_source_groups", True))
                else "source_weighted_uniform_window_replacement"
            ),
            "scene_goal_policy": str(
                cfg.dataset.get("scene_goal_policy", "legacy_world_origin")
            ),
            "text_policy": str(
                cfg.dataset.get("omomo_text_policy", "plain_clip_overlay")
            ),
        },
        "exp_name": str(cfg.exp_name),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "dataset_root": root,
        "dataset_artifacts": artifacts,
        "source_artifacts": sources,
        "environment": {
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "cudnn": torch.backends.cudnn.version(),
        },
        # PyTorch 1.13's restricted weights-only unpickler does not support
        # BINFLOAT opcodes. Keep the complete resolved config as JSON text so
        # inference checkpoints remain safely loadable without pickle code.
        "resolved_config_json": json.dumps(
            OmegaConf.to_container(cfg, resolve=True), sort_keys=True
        ),
    }


def get_geometry_terms(loss_dict, reference_loss):
    """Read optional Stage-1 geometry losses without breaking old configs."""
    zero = reference_loss.sum() * 0.0
    return {name: loss_dict.get(name, zero) for name in GEOMETRY_LOSS_WEIGHTS}


def add_weighted_geometry_losses(cfg, loss, geometry_terms):
    for loss_name, config_name in GEOMETRY_LOSS_WEIGHTS.items():
        loss = loss + float(cfg.get(config_name, 0.0)) * geometry_terms[loss_name]
    return loss


def _distributed_all_finite(value):
    """Return False on every rank when any DDP rank reports a non-finite value."""
    flag = torch.tensor(
        int(bool(torch.isfinite(value).all().item())),
        device=value.device,
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _clip_gradient_norm(model, max_norm):
    """Clip a synchronized DDP gradient and return its pre-clip global norm."""
    return torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=float(max_norm),
        error_if_nonfinite=False,
    )

# Keep the original entry point backward compatible while allowing the new
# two-stage model to select its own Hydra configuration.
@hydra.main(version_base=None, config_path="config", config_name=os.environ.get("STAGE1_TRAIN_CONFIG", "train_stage1"))
def train(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = find_free_port()
    world_size = cfg.num_gpus
    print('Usable GPUS: ', torch.cuda.device_count(), flush=True)
    torch.multiprocessing.spawn(train_ddp,
                                args=(world_size, cfg),
                                nprocs=world_size,
                                join=True)

def train_ddp(rank, world_size, cfg):

    OmegaConf.register_new_resolver("times", lambda x, y: int(x) * int(y))

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    cfg.device = f"cuda:{rank}"
    print(f'Training on {device}', flush=True)
    print('Initializing Distributed', flush=True)
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

    # cfg.sample_type selects the training objective:
    #   diffusion   -> standard diffusion training via trainer.p_losses
    #   consistency -> consistency-model distillation via trainer.consistency_loss
    is_consistency = cfg.sample_type == 'consistency'

    if is_consistency:
        teacher_model = init_model(list(cfg.model.values())[0], device=rank, eval=False, load_state_dict=cfg.load_state_dict)
        teacher_model.requires_grad_(False)

        student_model = init_model(list(cfg.model.values())[0], device=rank, eval=False, load_state_dict=cfg.load_state_dict)
        student_model.requires_grad_(False)
        student_model.module.embedding_input.requires_grad_(True)
        student_model.module.embedding_output.requires_grad_(True)
        student_model.module.transformer.requires_grad_(True)
        student_model.module.out.requires_grad_(True)

        target_model = init_model(list(cfg.model.values())[0], device=rank, eval=False, load_state_dict=cfg.load_state_dict)
        target_model.requires_grad_(False)

        model = student_model
        optimizer = Adam(student_model.parameters(), lr=cfg.lr)
    else:
        model = init_model(list(cfg.model.values())[0], device=rank, eval=False, load_state_dict=cfg.load_state_dict)
        optimizer = Adam(model.parameters(), lr=cfg.lr)

    coarse_stage_dataset = hydra.utils.instantiate(cfg.dataset)

    source_weights = cfg.get('source_sampling_weights', None)
    samples_per_epoch = int(cfg.get('samples_per_epoch', 0))
    if source_weights and samples_per_epoch > 0:
        sampler = DistributedSourceWeightedSampler(
            coarse_stage_dataset,
            source_weights=source_weights,
            samples_per_epoch=samples_per_epoch,
            num_replicas=world_size,
            rank=rank,
            seed=int(cfg.get('seed', 0)),
            balance_source_groups=bool(cfg.get('balance_source_groups', True)),
        )
        if rank == 0:
            print(
                f"Source-balanced sampler: target={sampler.source_weights}, "
                f"available_windows={sampler.source_counts}, "
                f"available_groups={sampler.source_group_counts}, "
                f"balance_groups={sampler.balance_source_groups}, "
                f"samples/epoch={samples_per_epoch}",
                flush=True,
            )
    else:
        sampler = DistributedSampler(coarse_stage_dataset)
    persistent_workers = bool(cfg.get('persistent_workers', False)) and int(cfg.num_workers) > 0
    dataloader = DataLoader(coarse_stage_dataset, batch_size=cfg.batch_size, drop_last=True, num_workers=cfg.num_workers,
                            sampler=sampler, pin_memory=True, persistent_workers=persistent_workers)

    trainer = hydra.utils.instantiate(list(cfg.sampler.values())[0])
    trainer.interaction_penetration_tolerance = float(
        cfg.get('interaction_penetration_tolerance', 0.005)
    )
    trainer.foot_contact_velocity_threshold = float(
        cfg.get('foot_contact_velocity_threshold', 0.02)
    )
    trainer.enable_interaction_losses = any(
        float(cfg.get(config_name, 0.0)) != 0.0
        for config_name in GEOMETRY_LOSS_WEIGHTS.values()
    )
    if is_consistency:
        trainer.set_dataset_and_model(coarse_stage_dataset, student_model, teacher_model, target_model)
    else:
        trainer.set_dataset_and_model(coarse_stage_dataset, model)

    if cfg.use_tensorboard and rank == 0:
        writer = SummaryWriter(log_dir=os.path.join(cfg.exp_dir, 'tensorboard_logs'))

    global_step = int(cfg.get('start_global_step', 0))
    for epoch in range(cfg.start_epoch, cfg.epochs):
        print(f'Start epoch {epoch}', flush=True)
        sampler.set_epoch(epoch)
        if hasattr(coarse_stage_dataset, 'set_epoch'):
            coarse_stage_dataset.set_epoch(epoch)

        step = 0
        for batch in dataloader:
            step += 1
            global_step += 1
            optimizer.zero_grad()

            # async H2D copy for the training tensors (DataLoader sets pin_memory=True)
            b = {k: batch[k].to(device, non_blocking=True) for k in TRAIN_BATCH_KEYS}

            joints, mat, object_trans, object_rot_mat, scene_flag = \
                b['joints'], b['mat'], b['object_trans'], b['object_rot_mat'], b['scene_flag']
            text_clip_embedding, pelvis_goal, scene_goal, object_goal = \
                b['text_clip_embedding'], b['pelvis_goal'], b['scene_goal'], b['object_goal']
            need_scene, need_pelvis_dir, pi, need_pi, is_loco, is_object = \
                b['need_scene'], b['need_pelvis_dir'], b['pi'], b['need_pi'], b['is_loco'], b['is_object']
            obj_bps_data, obj_rot_mat_ref, rest_pose_obj_nn_pts, rest_pose_obj_normals, transformed_obj_verts, object_points = \
                b['obj_bps_data'], b['obj_rot_mat_ref'], b['rest_pose_obj_nn_pts'], b['rest_pose_obj_normals'], b['transformed_obj_verts'], b['object_points']
            contact_label, rest_human_offsets, seg_len, end_pi = \
                b['contact_label'], b['rest_human_offsets'], b['seg_len'], b['end_pi']
            # Unified samples expose source/capability masks. Legacy CoarseStage
            # samples fall back to all-valid so old configs remain runnable.
            contact_valid_mask = batch.get(
                'contact_valid_mask', torch.ones_like(batch['contact_label'], dtype=torch.bool)
            ).to(device, non_blocking=True)
            source_default = torch.ones(
                contact_label.shape[0], dtype=torch.float32, device=device
            )
            scene_loss_mask = batch.get('scene_loss_mask', source_default).to(device, non_blocking=True)
            object_loss_mask = batch.get('object_loss_mask', source_default).to(device, non_blocking=True)
            contact_loss_mask = batch.get('contact_loss_mask', source_default).to(device, non_blocking=True)
            hoi_loss_mask = batch.get('hoi_loss_mask', source_default).to(device, non_blocking=True)
            fk_valid_mask = batch.get(
                'fk_valid_mask',
                torch.ones(contact_label.shape[0], 8, dtype=torch.bool),
            ).to(device, non_blocking=True)

            global_rot_6d = b['global_rot_6d'].reshape(b['global_rot_6d'].shape[0], b['global_rot_6d'].shape[1], -1)

            t = torch.randint(0, trainer.timesteps, (cfg.batch_size,), device=device).long()
            aux_loss_max_timestep = int(cfg.get('aux_loss_max_timestep', trainer.timesteps - 1))
            aux_loss_mask = t <= aux_loss_max_timestep
            x_start = torch.cat([joints, global_rot_6d, object_trans, object_rot_mat.reshape(object_rot_mat.shape[0], object_rot_mat.shape[1], -1), contact_label], dim=-1) # 84 + 132 + 3 + 9 + 4
            with torch.no_grad():
                mask, _, _ = get_mask(x_start, -1, p=1., fixed_frame=cfg.auto_regre_num)

            if is_consistency:
                loss_dict = trainer.consistency_loss(x_start, joints, mat, scene_flag, mask, t, text_clip_embedding, pelvis_goal, scene_goal, object_goal, \
                    need_scene, need_pelvis_dir, pi, end_pi, seg_len, need_pi, is_loco, is_object, obj_bps_data, obj_rot_mat_ref, rest_pose_obj_nn_pts, transformed_obj_verts, rest_human_offsets, object_points, rest_pose_obj_normals=rest_pose_obj_normals, contact_valid_mask=contact_valid_mask, scene_loss_mask=scene_loss_mask, object_loss_mask=object_loss_mask, contact_loss_mask=contact_loss_mask, hoi_loss_mask=hoi_loss_mask, fk_valid_mask=fk_valid_mask, aux_loss_mask=aux_loss_mask)

                loss_consistency, loss_object, loss_fk = \
                    loss_dict['loss_consistency'], loss_dict['loss_object'], loss_dict['loss_fk']

                if loss_object is not None:
                    loss = loss_consistency + cfg.loss_w_obj_pts * loss_object + cfg.loss_w_fk * loss_fk
                else:
                    loss = loss_consistency

                geometry_terms = get_geometry_terms(loss_dict, loss_consistency)
                loss = add_weighted_geometry_losses(cfg, loss, geometry_terms)

                if step % int(cfg.get('log_interval', 10)) == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    print(
                        f"Epoch: {epoch}, Step: {step} / {len(dataloader)} "
                        f"Loss: {loss.item():.6f}, "
                        f"Geo(wrist/surface/pen/obj_vel/foot): "
                        f"{geometry_terms['loss_hoi_wrist'].item():.6f}/"
                        f"{geometry_terms['loss_hoi_surface'].item():.6f}/"
                        f"{geometry_terms['loss_hoi_penetration'].item():.6f}/"
                        f"{geometry_terms['loss_obj_velocity'].item():.6f}/"
                        f"{geometry_terms['loss_foot_skating'].item():.6f}, "
                        f"LR: {current_lr:.6f}",
                        flush=True,
                    )
                    if cfg.use_tensorboard and rank == 0:
                        writer.add_scalar('Loss', loss.item(), epoch * len(dataloader) + step)
                        writer.add_scalar('Loss_consistency', loss_consistency.item(), epoch * len(dataloader) + step)
                        if loss_object is not None:
                            writer.add_scalar('Loss_object', loss_object.item(), epoch * len(dataloader) + step)
                            writer.add_scalar('Loss_fk', loss_fk.item(), epoch * len(dataloader) + step)
                        for loss_name, value in geometry_terms.items():
                            writer.add_scalar(f'Loss_geometry/{loss_name}', value.item(), epoch * len(dataloader) + step)
            else:
                loss_dict = trainer.p_losses(x_start, joints, mat, scene_flag, mask, t, text_clip_embedding, pelvis_goal, scene_goal, object_goal, \
                    need_scene, need_pelvis_dir, pi, end_pi, seg_len, need_pi, is_loco, is_object, obj_bps_data, obj_rot_mat_ref, rest_pose_obj_nn_pts, transformed_obj_verts, rest_human_offsets, object_points, rest_pose_obj_normals=rest_pose_obj_normals, contact_valid_mask=contact_valid_mask, scene_loss_mask=scene_loss_mask, object_loss_mask=object_loss_mask, contact_loss_mask=contact_loss_mask, hoi_loss_mask=hoi_loss_mask, fk_valid_mask=fk_valid_mask, aux_loss_mask=aux_loss_mask)

                loss, loss_object, loss_fk = \
                    loss_dict['loss'], loss_dict['loss_object'], loss_dict['loss_fk']
                    
                if loss_object is not None:
                    loss = loss + cfg.loss_w_obj_pts * loss_object + cfg.loss_w_fk * loss_fk

                geometry_terms = get_geometry_terms(loss_dict, loss)
                loss = add_weighted_geometry_losses(cfg, loss, geometry_terms)

                if step % int(cfg.get('log_interval', 10)) == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    print(
                        f"Epoch: {epoch}, Step: {step} / {len(dataloader)} "
                        f"Loss: {loss.item():.6f}, "
                        f"Diff(jpos/jrot/otrans/orot/contact): "
                        f"{loss_dict['loss_diffusion_jpos'].item():.6f}/"
                        f"{loss_dict['loss_diffusion_jrot'].item():.6f}/"
                        f"{loss_dict['loss_diffusion_otrans'].item():.6f}/"
                        f"{loss_dict['loss_diffusion_orot'].item():.6f}/"
                        f"{loss_dict['loss_diffusion_contact'].item():.6f}, "
                        f"Geo(wrist/surface/pen/obj_vel/foot): "
                        f"{geometry_terms['loss_hoi_wrist'].item():.6f}/"
                        f"{geometry_terms['loss_hoi_surface'].item():.6f}/"
                        f"{geometry_terms['loss_hoi_penetration'].item():.6f}/"
                        f"{geometry_terms['loss_obj_velocity'].item():.6f}/"
                        f"{geometry_terms['loss_foot_skating'].item():.6f}, "
                        f"LR: {current_lr:.6f}",
                        flush=True,
                    )
                    if cfg.use_tensorboard and rank == 0:
                        writer.add_scalar('Loss', loss.item(), epoch * len(dataloader) + step)
                        for name in (
                            'loss_diffusion_jpos', 'loss_diffusion_jrot',
                            'loss_diffusion_otrans', 'loss_diffusion_orot',
                            'loss_diffusion_contact',
                        ):
                            writer.add_scalar(
                                f'Loss_diffusion/{name[len("loss_diffusion_"):]}',
                                loss_dict[name].item(), epoch * len(dataloader) + step,
                            )
                        if loss_object is not None:
                            writer.add_scalar('Loss_object', loss_object.item(), epoch * len(dataloader) + step)
                            writer.add_scalar('Loss_fk', loss_fk.item(), epoch * len(dataloader) + step)
                        for loss_name, value in geometry_terms.items():
                            writer.add_scalar(f'Loss_geometry/{loss_name}', value.item(), epoch * len(dataloader) + step)

            skip_nonfinite = bool(cfg.get('skip_nonfinite_gradients', True))
            if not _distributed_all_finite(loss.detach()):
                message = (
                    f"Non-finite loss at epoch={epoch}, step={step}, "
                    f"global_step={global_step}; optimizer update skipped"
                )
                if not skip_nonfinite:
                    raise FloatingPointError(message)
                if rank == 0:
                    print(message, flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            grad_clip_norm = float(cfg.get('grad_clip_norm', 1.0))
            if grad_clip_norm <= 0:
                raise ValueError('grad_clip_norm must be positive')
            total_grad_norm = _clip_gradient_norm(model, grad_clip_norm)
            gradients_finite = _distributed_all_finite(total_grad_norm.detach())
            if gradients_finite:
                optimizer.step()
            else:
                message = (
                    f"Non-finite gradient norm at epoch={epoch}, step={step}, "
                    f"global_step={global_step}; optimizer update skipped"
                )
                if not skip_nonfinite:
                    raise FloatingPointError(message)
                if rank == 0:
                    print(message, flush=True)
                optimizer.zero_grad(set_to_none=True)

            gradient_log_interval = int(cfg.get('gradient_log_interval', 1))
            if rank == 0 and step % gradient_log_interval == 0:
                grad_norm_value = float(total_grad_norm.detach().cpu())
                was_clipped = float(grad_norm_value > grad_clip_norm)
                if cfg.use_tensorboard:
                    writer.add_scalar('Stability/grad_norm_preclip', grad_norm_value, global_step)
                    writer.add_scalar('Stability/grad_was_clipped', was_clipped, global_step)
                    writer.add_scalar('Stability/update_skipped', float(not gradients_finite), global_step)
                    writer.add_scalar('Stability/loss_total', loss.item(), global_step)
                    if loss_object is not None:
                        writer.add_scalar('Stability/loss_object', loss_object.item(), global_step)
                        writer.add_scalar('Stability/loss_fk', loss_fk.item(), global_step)
                gradient_console_interval = int(
                    cfg.get('gradient_console_interval', cfg.get('log_interval', 10))
                )
                if step % gradient_console_interval == 0:
                    print(
                        f"Gradient epoch={epoch}, step={step}, global_step={global_step}: "
                        f"norm={grad_norm_value:.6f}, clip={grad_clip_norm:.6f}, "
                        f"clipped={bool(was_clipped)}, update={gradients_finite}",
                        flush=True,
                    )

            max_steps_per_epoch = int(cfg.get('max_steps_per_epoch', 0))
            if max_steps_per_epoch > 0 and step >= max_steps_per_epoch:
                if rank == 0:
                    print(
                        f"Reached max_steps_per_epoch={max_steps_per_epoch}; "
                        "ending smoke epoch.",
                        flush=True,
                    )
                break

        if rank == 0:
            ckpt_folder = os.path.join(cfg.exp_dir, 'checkpoints')
            os.makedirs(ckpt_folder, exist_ok=True)
            metadata = _checkpoint_metadata(
                cfg, coarse_stage_dataset, epoch=epoch, global_step=global_step
            )
            state_dict = model.module.state_dict()
            rng_state = {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            }
            if epoch % cfg.ckpt_interval == 0:
                print(f'Saving model checkpoint at epoch {epoch}', flush=True)
                torch.save(
                    {
                        "state_dict": state_dict,
                        "metadata": metadata,
                        "epoch": int(epoch),
                        "global_step": int(global_step),
                    },
                    os.path.join(
                        ckpt_folder, f"{cfg.exp_name}_epoch{epoch:03d}.pth"
                    ),
                )

            # Atomically refresh a full optimizer recovery point every epoch
            # and retain the immediately previous epoch as a rollback slot.
            latest_path = os.path.join(ckpt_folder, "latest_training_state.pth")
            previous_path = os.path.join(ckpt_folder, "previous_training_state.pth")
            latest_tmp = latest_path + ".tmp"
            torch.save(
                {
                    "state_dict": state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metadata": metadata,
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "rng_state": rng_state,
                },
                latest_tmp,
            )
            if os.path.isfile(latest_path):
                os.replace(latest_path, previous_path)
            os.replace(latest_tmp, latest_path)
            print(
                f"Saved full recovery checkpoint at epoch {epoch}, "
                f"global_step {global_step}",
                flush=True,
            )

        torch.distributed.barrier()

        print('Clearing cache', flush=True)
        torch.cuda.empty_cache()


def get_mask(x_start, ind, p, fixed_frame=0, mask_y=True):
    '''
    get mask for the input sequence of pre frames and final goal frame
    '''
    mask_frame = torch.zeros_like(x_start).to(dtype=torch.bool, device=x_start.device)
    mask_goal = torch.zeros_like(x_start).to(dtype=torch.bool, device=x_start.device)

    # goal mask
    if ind != -1:
        rand_batch = torch.rand(x_start.shape[0]).to(x_start.device) < p
        mask_goal[rand_batch, -1, ind * 3: ind * 3 + 3] = True
        if not mask_y:
            mask_goal[rand_batch, -1, ind * 3 + 1] = False

    # prefix frame mask
    if fixed_frame > 0:
        rand_batch = torch.rand(x_start.shape[0]).to(x_start.device) < p
        mask_frame[rand_batch, :fixed_frame, :] = True
    mask = torch.logical_or(mask_frame, mask_goal)
    return mask, mask_frame, mask_goal


if __name__ == '__main__':
    train()
