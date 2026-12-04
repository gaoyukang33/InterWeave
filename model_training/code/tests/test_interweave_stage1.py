import unittest

import torch
import pytorch3d.transforms as transforms

from models.motion_state import (
    GLOBAL_DIM,
    INTERNAL_DIM,
    LEGACY_DIM,
    HOSIStateAdapter,
    TwoStageHOSIDenoiser,
)
from models.coarse_stage import transform_reference_object_points


def make_legacy(batch=2, frames=16):
    root_rot = transforms.random_rotations(batch * frames).reshape(batch, frames, 3, 3)
    local_rot = transforms.random_rotations(batch * frames * 21).reshape(batch, frames, 21, 3, 3)
    parents = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
    global_rots = [root_rot]
    for joint in range(1, 22):
        global_rots.append(global_rots[parents[joint]] @ local_rot[..., joint - 1, :, :])
    global_rot = torch.stack(global_rots, dim=-3)

    joints = torch.randn(batch, frames, 28, 3)
    object_translation = torch.randn(batch, frames, 3)
    object_rotation = transforms.random_rotations(batch * frames).reshape(batch, frames, 3, 3)
    contacts = torch.randint(0, 2, (batch, frames, 4)).float()
    return torch.cat(
        (
            joints.flatten(-2),
            transforms.matrix_to_rotation_6d(global_rot).flatten(-2),
            object_translation,
            object_rotation.flatten(-2),
            contacts,
        ),
        dim=-1,
    )


class AdapterTest(unittest.TestCase):
    def test_round_trip(self):
        adapter = HOSIStateAdapter()
        legacy = make_legacy()
        internal = adapter.legacy_to_internal(legacy)
        reconstructed = adapter.internal_to_legacy(internal)
        self.assertEqual(internal.shape[-1], INTERNAL_DIM)
        self.assertEqual(reconstructed.shape[-1], LEGACY_DIM)
        self.assertTrue(torch.allclose(legacy, reconstructed, atol=2e-4, rtol=2e-4))

    def test_bridge_shape_and_finite(self):
        adapter = HOSIStateAdapter()
        internal = adapter.legacy_to_internal(make_legacy())
        bridge = adapter.global_to_local_bridge(internal[..., :GLOBAL_DIM])
        self.assertEqual(bridge.shape, (2, 16, 14))
        self.assertTrue(torch.isfinite(bridge).all())

    def test_bridge_uses_metric_translation_with_separate_stats(self):
        adapter = HOSIStateAdapter()
        frames = 3
        identity6d = transforms.matrix_to_rotation_6d(torch.eye(3))
        human_min = torch.tensor([-2.0, -1.0, -4.0])
        human_max = torch.tensor([2.0, 3.0, 4.0])
        object_min = torch.tensor([-5.0, 0.0, -2.0])
        object_max = torch.tensor([1.0, 6.0, 8.0])
        point = torch.tensor([0.5, 1.0, -0.5])
        human_norm = 2.0 * (point - human_min) / (human_max - human_min) - 1.0
        object_norm = 2.0 * (point - object_min) / (object_max - object_min) - 1.0
        global_state = torch.cat(
            (human_norm, identity6d, object_norm, identity6d)
        )[None, None].repeat(1, frames, 1)
        bridge = adapter.global_to_local_bridge(
            global_state,
            human_min=human_min,
            human_max=human_max,
            object_min=object_min,
            object_max=object_max,
            is_object=torch.ones(1, dtype=torch.bool),
        )
        self.assertTrue(torch.allclose(bridge[..., 5:8], torch.zeros(1, frames, 3), atol=1e-6))

    def test_bridge_reconstructs_object_reference_rotation(self):
        adapter = HOSIStateAdapter()
        identity6d = transforms.matrix_to_rotation_6d(torch.eye(3))
        global_state = torch.cat(
            (torch.zeros(3), identity6d, torch.zeros(3), identity6d)
        )[None, None].repeat(1, 2, 1)
        reference = transforms.axis_angle_to_matrix(torch.tensor([[0.0, 0.7, 0.0]]))
        canonical = transforms.axis_angle_to_matrix(torch.tensor([[0.0, -0.2, 0.0]]))
        bridge = adapter.global_to_local_bridge(
            global_state,
            obj_rot_mat_ref=reference,
            world_to_canonical=canonical,
            is_object=torch.ones(1, dtype=torch.bool),
        )
        actual = transforms.rotation_6d_to_matrix(bridge[..., 8:14])
        expected = (canonical @ reference)[:, None].expand_as(actual)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_temporal_object_rotation_is_about_reference_origin(self):
        origin = torch.tensor([[10.0, 0.5, -7.0]])
        local_points = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
        world_points = local_points + origin[:, None]
        rotations = transforms.axis_angle_to_matrix(
            torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        )[None]
        translations = torch.stack((origin, origin + torch.tensor([[2.0, 0.0, 1.0]])), dim=1)
        moved = transform_reference_object_points(world_points, rotations, translations)
        self.assertTrue(torch.allclose(moved.mean(dim=2), translations, atol=1e-6))


class ModelTest(unittest.TestCase):
    def _conditions(self, batch, frames):
        return dict(
            cond=None,
            timesteps=torch.randint(0, 500, (batch,)),
            text_emb=torch.zeros(batch, 1, 768),
            pelvis_goal=torch.zeros(batch, 3),
            scene_goal=torch.zeros(batch, 3),
            is_loco=torch.ones(batch, dtype=torch.bool),
            need_scene=torch.zeros(batch, dtype=torch.bool),
            need_pelvis_dir=torch.ones(batch, dtype=torch.bool),
            pi=torch.zeros(batch),
            end_pi=torch.ones(batch),
            seq_length=torch.full((batch,), frames),
            need_pi=torch.zeros(batch, dtype=torch.bool),
            object_goal=torch.zeros(batch, 3),
            is_object=torch.ones(batch, dtype=torch.bool),
            obj_bps_data=torch.zeros(batch, 1024, 3),
            occ_list=None,
            occ_pos=None,
        )

    def _model(self):
        return TwoStageHOSIDenoiser(
            dim_model=64,
            num_heads=4,
            num_layers=1,
            dropout_p=0.0,
            nb_voxels=(32, 32, 32),
            temp_voxel_num=3,
            load_scene=False,
            load_language=False,
            load_scene_goal=False,
            load_pelvis_goal=False,
            load_object_goal=False,
            scene_type="occ_temp",
        )

    def test_legacy_forward_shape(self):
        batch, frames = 2, 16
        model = self._model()
        output = model(make_legacy(batch, frames), **self._conditions(batch, frames))
        self.assertEqual(output.shape, (batch, frames, LEGACY_DIM))
        self.assertTrue(torch.isfinite(output).all())

    def test_local_loss_does_not_update_global_transformer(self):
        batch, frames = 2, 16
        model = self._model()
        internal = model(
            make_legacy(batch, frames),
            return_internal=True,
            **self._conditions(batch, frames),
        )
        internal[..., GLOBAL_DIM:].sum().backward()
        global_grads = [parameter.grad for parameter in model.global_model.transformer.parameters()]
        local_grads = [parameter.grad for parameter in model.local_model.transformer.parameters()]
        # torch.cat may materialize zero-valued gradient tensors for the unused
        # global slice. The required invariant is zero gradient norm, not None.
        self.assertTrue(
            all(grad is None or torch.count_nonzero(grad).item() == 0 for grad in global_grads)
        )
        self.assertTrue(any(grad is not None for grad in local_grads))

    def test_decoded_local_loss_does_not_update_global_transformer(self):
        batch, frames = 2, 16
        model = self._model()
        output = model(make_legacy(batch, frames), **self._conditions(batch, frames))
        # Exact decoded channels used by position/rotation/contact training,
        # excluding the global root and object-owned channels.
        local_loss = (
            output[..., 3:84].square().mean()
            + output[..., 90:216].square().mean()
            + output[..., 228:232].square().mean()
        )
        local_loss.backward()
        global_grads = [parameter.grad for parameter in model.global_model.transformer.parameters()]
        local_grads = [parameter.grad for parameter in model.local_model.transformer.parameters()]
        self.assertTrue(
            all(grad is None or torch.count_nonzero(grad).item() == 0 for grad in global_grads)
        )
        self.assertTrue(any(grad is not None and torch.count_nonzero(grad).item() > 0 for grad in local_grads))


if __name__ == "__main__":
    unittest.main()
