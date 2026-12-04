#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.stage2_core import (
    ANCHOR_CHANNELS,
    HAND_PROXY_JOINTS,
    INTERNAL_DIM,
    UPPER_POSITION_JOINTS,
    UPPER_ROTATION_JOINTS,
    GeometrySensorBuilder,
    UpperBodyObjectContactRefiner,
    _bounded_axis_angle,
    _yaw_matrix,
)


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3).expand(*shape, 3, 3)
    return transforms.matrix_to_rotation_6d(matrix)


def metric_state(batch=2, frames=8):
    state = torch.zeros(batch, frames, INTERNAL_DIM)
    state[..., 0:3] = torch.randn(batch, frames, 3) * 0.05
    state[..., 3:9] = identity_6d(batch, frames)
    state[..., 9:12] = torch.tensor([0.35, 1.0, 0.1])
    state[..., 12:18] = identity_6d(batch, frames)
    local_joints = torch.randn(batch, frames, 27, 3) * 0.05
    local_joints[..., 19:23, :] += torch.tensor([0.25, 1.1, 0.0])
    state[..., 18:99] = local_joints.flatten(-2)
    state[..., 99:225] = identity_6d(batch, frames, 21).flatten(-2)
    return state


def object_geometry(batch=2, points=32):
    rest = torch.randn(batch, points, 3) * 0.08
    normals = torch.nn.functional.normalize(rest, dim=-1)
    return rest, normals


class Stage2ModelTest(unittest.TestCase):
    def _model(self, require_scene=False):
        return UpperBodyObjectContactRefiner(
            dim_model=64,
            num_heads=4,
            coarse_layers=1,
            proximity_layers=1,
            dropout_p=0.0,
            max_frames=16,
            ambient_points=16,
            proximity_points=8,
            require_scene_points=require_scene,
        )

    def test_forward_contract_and_finite(self):
        state = metric_state()
        rest, normals = object_geometry()
        scene = torch.randn(2, 48, 3) * 0.3
        result = self._model()(
            state,
            rest,
            object_rest_normals=normals,
            scene_points=scene,
            seq_lengths=torch.tensor([8, 6]),
            object_mask=torch.ones(2, dtype=torch.bool),
            return_intermediates=True,
        )
        self.assertEqual(result["refined_state"].shape, state.shape)
        self.assertEqual(result["coarse_state"].shape, state.shape)
        self.assertTrue(torch.isfinite(result["refined_state"]).all())

    def test_anchor_prefix_padding_and_object_goal_are_hard_kept(self):
        state = metric_state()
        rest, normals = object_geometry()
        model = self._model()
        # Make every residual head non-zero so preservation is actually tested.
        for refinement_pass in (model.coarse_pass, model.proximity_pass):
            for head in (
                refinement_pass.upper_head,
                refinement_pass.object_head,
                refinement_pass.contact_head,
            ):
                torch.nn.init.constant_(head.bias, 0.5)
        lengths = torch.tensor([8, 6])
        result = model(
            state,
            rest,
            object_rest_normals=normals,
            seq_lengths=lengths,
            object_mask=torch.ones(2, dtype=torch.bool),
            return_intermediates=True,
        )["refined_state"]
        torch.testing.assert_close(result[..., list(ANCHOR_CHANNELS)], state[..., list(ANCHOR_CHANNELS)])
        torch.testing.assert_close(result[:, :2], state[:, :2])
        torch.testing.assert_close(result[1, 6:], state[1, 6:])
        torch.testing.assert_close(result[0, 7, 9:18], state[0, 7, 9:18])
        torch.testing.assert_close(result[1, 5, 9:18], state[1, 5, 9:18])

    def test_optional_root_se2_is_bounded_ramped_and_preserves_lower_local_pose(self):
        state = metric_state()
        tilted_root = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(torch.tensor([0.2, 0.3, -0.1]))
        )
        state[..., 3:9] = tilted_root
        rest, normals = object_geometry()
        model = UpperBodyObjectContactRefiner(
            dim_model=64,
            num_heads=4,
            coarse_layers=1,
            proximity_layers=1,
            dropout_p=0.0,
            max_frames=16,
            ambient_points=16,
            proximity_points=8,
            enable_root_se2=True,
            max_root_translation_delta=0.10,
            max_root_yaw_delta=10.0,
            root_ramp_frames=6,
        )
        torch.nn.init.zeros_(model.coarse_pass.root_head.weight)
        model.coarse_pass.root_head.bias.data.copy_(
            torch.tensor([100.0, -100.0, 100.0, 100.0])
        )
        lengths = torch.tensor([8, 6])
        result = model(
            state,
            rest,
            object_rest_normals=normals,
            seq_lengths=lengths,
            object_mask=torch.tensor([True, False]),
            return_intermediates=True,
        )
        refined = result["refined_state"]
        delta = refined[..., (0, 2)] - state[..., (0, 2)]
        self.assertLessEqual(delta.abs().max().item(), 0.100001)
        torch.testing.assert_close(refined[..., 1], state[..., 1])
        self.assertTrue(torch.equal(refined[:, :2, :9], state[:, :2, :9]))
        self.assertTrue(torch.equal(refined[1, :, :9], state[1, :, :9]))
        torch.testing.assert_close(refined[0, 0:8, 0] - state[0, 0:8, 0],
                                   torch.tensor([0.0, 0.0, 1/60, 2/60, 3/60, 4/60, 5/60, 0.1]),
                                   atol=1e-5, rtol=0.0)

        lower_joints = (1, 2, 4, 5, 7, 8, 10, 11)
        lower_channels = []
        for joint in lower_joints:
            lower_channels.extend(range(18 + (joint - 1) * 3, 18 + joint * 3))
            lower_channels.extend(range(99 + (joint - 1) * 6, 99 + joint * 6))
        torch.testing.assert_close(
            refined[..., lower_channels], state[..., lower_channels]
        )

        base_rotation = transforms.rotation_6d_to_matrix(state[0, 2:, 3:9])
        refined_rotation = transforms.rotation_6d_to_matrix(refined[0, 2:, 3:9])
        base_tilt = _yaw_matrix(base_rotation).transpose(-1, -2) @ base_rotation
        refined_tilt = _yaw_matrix(refined_rotation).transpose(-1, -2) @ refined_rotation
        torch.testing.assert_close(refined_tilt, base_tilt, atol=1e-5, rtol=1e-5)
        yaw_relative = _yaw_matrix(base_rotation).transpose(-1, -2) @ _yaw_matrix(refined_rotation)
        yaw_angle = torch.acos(
            ((yaw_relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5)
            .clamp(-1.0, 1.0)
        )
        self.assertLessEqual(yaw_angle.max().item(), torch.deg2rad(torch.tensor(10.0001)).item())
        self.assertIn("root_se2_delta", result["coarse_residuals"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA autocast regression test")
    def test_root_se2_cuda_autocast_preserves_state_dtype(self):
        state = metric_state(batch=1).cuda()
        rest, normals = object_geometry(batch=1)
        model = UpperBodyObjectContactRefiner(
            dim_model=32,
            num_heads=4,
            coarse_layers=1,
            proximity_layers=1,
            dropout_p=0.0,
            max_frames=16,
            ambient_points=8,
            proximity_points=4,
            enable_root_se2=True,
        ).cuda()
        with torch.cuda.amp.autocast(enabled=True):
            refined = model(
                state,
                rest.cuda(),
                object_rest_normals=normals.cuda(),
            )
        self.assertEqual(refined.dtype, state.dtype)
        self.assertTrue(torch.isfinite(refined).all())

    def test_each_pass_respects_metric_object_bounds(self):
        state = metric_state()
        rest, normals = object_geometry()
        model = self._model()
        for refinement_pass in (model.coarse_pass, model.proximity_pass):
            torch.nn.init.constant_(refinement_pass.object_head.bias, 100.0)
        result = model(
            state,
            rest,
            object_rest_normals=normals,
            return_intermediates=True,
        )
        coarse_delta = result["coarse_state"][..., 9:12] - state[..., 9:12]
        fine_delta = result["refined_state"][..., 9:12] - result["coarse_state"][..., 9:12]
        self.assertLessEqual(coarse_delta.abs().max().item(), 0.050001)
        self.assertLessEqual(fine_delta.abs().max().item(), 0.020001)

    def test_hand_proxy_mapping_excludes_eye_joints(self):
        self.assertEqual(HAND_PROXY_JOINTS, ((24, 25), (26, 27)))
        self.assertNotIn(22, UPPER_POSITION_JOINTS)
        self.assertNotIn(23, UPPER_POSITION_JOINTS)

    def test_bounded_axis_angle_has_gradient_at_zero(self):
        raw = torch.zeros(4, 3, requires_grad=True)
        target = torch.full_like(raw, 0.05)
        loss = (_bounded_axis_angle(raw, 0.3) - target).square().mean()
        loss.backward()
        self.assertGreater(raw.grad.abs().sum().item(), 0.0)

    def test_rotation_heads_and_kinematic_positions_receive_gradient(self):
        state = metric_state(batch=1)
        rest, normals = object_geometry(batch=1)
        model = self._model()
        output = model(
            state, rest, object_rest_normals=normals, return_intermediates=True
        )["refined_state"]
        geometry = GeometrySensorBuilder(num_points=1, radius=1.0)
        hand_points = geometry.hand_proxy_points(
            geometry.joint_positions_world(output)
        )
        target = hand_points.detach() + 0.02
        loss = (hand_points - target).square().mean()
        loss.backward()
        self.assertGreater(model.coarse_pass.upper_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.proximity_pass.upper_head.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(model.coarse_pass.upper_head.out_features, len(UPPER_ROTATION_JOINTS) * 3)

    def test_two_pass_heads_both_receive_gradient_at_identity_initialization(self):
        state = metric_state()
        rest, normals = object_geometry()
        model = self._model()
        output = model(state, rest, object_rest_normals=normals)
        target = state.clone()
        target[..., 9] += 0.03
        loss = (output[..., 9:12] - target[..., 9:12]).square().mean()
        loss.backward()
        self.assertGreater(model.coarse_pass.object_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.proximity_pass.object_head.weight.grad.abs().sum().item(), 0.0)

    def test_sensor_is_recomputed_after_pose_change(self):
        state = metric_state(batch=1)
        rest, normals = object_geometry(batch=1)
        builder = GeometrySensorBuilder(num_points=8, radius=2.0)
        first = builder(state, rest, normals)["hand_features"]
        moved = state.clone()
        moved[..., 9] += 0.25
        second = builder(moved, rest, normals)["hand_features"]
        self.assertFalse(torch.allclose(first, second))

    def test_hand_surface_anchors_follow_wrist_pose(self):
        offsets = torch.tensor(
            [
                [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]],
                [[-0.01, 0.0, 0.0], [0.0, -0.02, 0.0]],
            ]
        )
        builder = GeometrySensorBuilder(
            num_points=1, radius=1.0, hand_surface_offsets=offsets
        )
        state = metric_state(batch=1, frames=2)
        joints = builder.joint_positions_world(state)
        rotations = builder.joint_rotations_world(state)
        surface = builder.hand_surface_points(joints, rotations)
        expected = joints[..., [20, 21], :].unsqueeze(-2) + offsets
        torch.testing.assert_close(surface, expected)
        self.assertNotIn("hand_surface_offsets", builder.state_dict())
        self.assertNotIn("hand_surface_offsets", dict(builder.named_buffers()))

    def test_required_hand_surface_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            UpperBodyObjectContactRefiner(
                dim_model=64,
                num_heads=4,
                coarse_layers=1,
                proximity_layers=1,
                require_hand_surface_anchors=True,
            )

    def test_required_scene_geometry_fails_closed(self):
        state = metric_state()
        rest, normals = object_geometry()
        with self.assertRaises(ValueError):
            self._model(require_scene=True)(state, rest, object_rest_normals=normals)

    def test_native229_contract_fails_closed(self):
        state = torch.zeros(2, 8, 232)
        rest, normals = object_geometry()
        with self.assertRaises(ValueError):
            self._model()(state, rest, object_rest_normals=normals)


if __name__ == "__main__":
    unittest.main()
