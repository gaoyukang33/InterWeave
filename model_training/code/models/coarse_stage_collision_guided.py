"""Opt-in sampling-time object/scene collision guidance for legacy V2 DDPM.

This experimental sampler leaves the trained denoiser unchanged.  It applies a
small, clipped gradient to object translation channels during the final DDPM
steps, using the dataset's existing nearest-free-voxel lookup as the target.
"""

import torch
import torch.nn.functional as F

from models.coarse_stage import Sampler as BaseSampler
from utils import transform_points


class CollisionGuidedSampler(BaseSampler):
    def __init__(self, *args, **kwargs):
        self.collision_guidance_enabled = bool(
            kwargs.pop("collision_guidance_enabled", False)
        )
        self.collision_guidance_steps = int(
            kwargs.pop("collision_guidance_steps", 50)
        )
        self.collision_guidance_scale = float(
            kwargs.pop("collision_guidance_scale", 0.05)
        )
        self.collision_guidance_weight = float(
            kwargs.pop("collision_guidance_weight", 1000.0)
        )
        self.collision_guidance_max_grad_norm = float(
            kwargs.pop("collision_guidance_max_grad_norm", 1.0)
        )
        self.collision_guidance_max_object_vertices = int(
            kwargs.pop("collision_guidance_max_object_vertices", 2048)
        )
        super().__init__(*args, **kwargs)

    def _sample_rest_vertices(self, vertices, device, dtype):
        vertices = torch.as_tensor(vertices, device=device, dtype=dtype)
        limit = self.collision_guidance_max_object_vertices
        if limit > 0 and vertices.shape[0] > limit:
            indices = torch.linspace(
                0, vertices.shape[0] - 1, steps=limit, device=device
            ).long()
            vertices = vertices.index_select(0, indices)
        return vertices

    def _object_scene_guidance(
        self,
        pred_x0,
        mat,
        scene_flag,
        is_object,
        obj_rot_mat_ref,
        obj_rest_verts,
        seq_name_dict,
        obj_rot_mat_prefix,
        timestep_index,
    ):
        if not self.collision_guidance_enabled:
            return None
        if timestep_index >= self.collision_guidance_steps:
            return None
        if not bool(is_object.any()):
            return None

        with torch.enable_grad():
            x_start = pred_x0.detach().requires_grad_(True)
            legacy_x_start = self._decode_state(x_start)
            object_translation = legacy_x_start[:, :, 216:219]
            object_translation = transform_points(
                self.dataset.denormalize_torch(
                    object_translation, is_object=True
                ),
                mat,
            )
            object_rotation = legacy_x_start[:, :, 219:228].reshape(
                self.batch_size, self.dataset.max_window_size, 3, 3
            )
            if self.dataset.vis and obj_rot_mat_prefix is not None:
                object_rotation = (
                    obj_rot_mat_prefix
                    @ object_rotation
                    @ obj_rot_mat_ref
                )
            else:
                object_rotation = object_rotation @ obj_rot_mat_ref

            losses = []
            penetrating_points = 0
            queried_points = 0
            for batch_index in range(self.batch_size):
                if not bool(is_object[batch_index]):
                    continue
                object_name = seq_name_dict[batch_index].split("_")[1]
                rest_vertices = self._sample_rest_vertices(
                    obj_rest_verts[object_name],
                    x_start.device,
                    x_start.dtype,
                )
                vertices = torch.matmul(
                    object_rotation[batch_index], rest_vertices.transpose(0, 1)
                ).transpose(-2, -1)
                vertices = vertices + object_translation[batch_index].unsqueeze(-2)
                vertices = vertices.unsqueeze(0)
                penetrating, nearest_free = self.dataset.get_nearest_free_voxel(
                    vertices, scene_flag[batch_index : batch_index + 1]
                )
                penetrating_points += int(penetrating.sum().item())
                queried_points += int(penetrating.numel())
                losses.append(F.mse_loss(vertices, nearest_free.detach()))

            if not losses:
                return None
            loss = torch.stack(losses).mean() * self.collision_guidance_weight
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite object-scene guidance loss at t={timestep_index}"
                )
            gradient = torch.autograd.grad(-loss, x_start)[0]

        # First ablation is deliberately translation-only: modifying raw 3x3
        # rotation channels can break orthogonality and confound the comparison.
        translation_gradient = torch.zeros_like(gradient)
        translation_gradient[:, :, 216:219] = gradient[:, :, 216:219]
        flat = translation_gradient.reshape(translation_gradient.shape[0], -1)
        grad_norm = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
        max_norm = self.collision_guidance_max_grad_norm
        if max_norm > 0:
            clip = (max_norm / grad_norm.clamp(min=1e-12)).clamp(max=1.0)
            translation_gradient = translation_gradient * clip.view(-1, 1, 1)

        if timestep_index in {self.collision_guidance_steps - 1, 0}:
            ratio = penetrating_points / max(queried_points, 1)
            print(
                "[object-scene-guidance] "
                f"t={timestep_index} loss={loss.item():.6f} "
                f"penetrating_ratio={ratio:.6f} "
                f"raw_grad_norm={grad_norm.max().item():.6f}",
                flush=True,
            )
        return translation_gradient * self.collision_guidance_scale

    @torch.no_grad()
    def p_sample(
        self,
        model,
        x0,
        x,
        fixed_points,
        mat,
        scene_flag,
        t,
        t_index,
        text_emb,
        pelvis_goal,
        scene_goal,
        object_goal,
        need_scene,
        need_pelvis_dir,
        pi,
        end_pi,
        seq_length,
        need_pi,
        is_loco,
        is_object,
        obj_bps_data,
        object_points,
        obj_rot_mat_ref,
        obj_rest_verts,
        seq_name_dict,
        obj_rot_mat_prefix=None,
        object_only=False,
    ):
        sample, occ, pred_x0 = super().p_sample(
            model,
            x0,
            x,
            fixed_points,
            mat,
            scene_flag,
            t,
            t_index,
            text_emb,
            pelvis_goal,
            scene_goal,
            object_goal,
            need_scene,
            need_pelvis_dir,
            pi,
            end_pi,
            seq_length,
            need_pi,
            is_loco,
            is_object,
            obj_bps_data,
            object_points,
            obj_rot_mat_ref,
            obj_rest_verts,
            seq_name_dict,
            obj_rot_mat_prefix,
            object_only,
        )
        correction = self._object_scene_guidance(
            pred_x0=pred_x0,
            mat=mat,
            scene_flag=scene_flag,
            is_object=is_object,
            obj_rot_mat_ref=obj_rot_mat_ref,
            obj_rest_verts=obj_rest_verts,
            seq_name_dict=seq_name_dict,
            obj_rot_mat_prefix=obj_rot_mat_prefix,
            timestep_index=t_index,
        )
        if correction is not None:
            sample = sample + correction
        return sample, occ, pred_x0
