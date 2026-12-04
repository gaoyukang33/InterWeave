#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
from torch import nn
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage2_light_geometry import Stage2LIGHTGeometryLoss


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3).expand(
        *shape, 3, 3
    )
    return transforms.matrix_to_rotation_6d(matrix)


class SyntheticHandGeometry(nn.Module):
    def forward(self, state, hand_rot6d, betas, genders):
        center = state[..., :3] + 0.01 * hand_rot6d[..., :3]
        return center[:, :, None, None].expand(-1, -1, 2, 8, -1)


def geometry_loss():
    loss = Stage2LIGHTGeometryLoss.__new__(Stage2LIGHTGeometryLoss)
    nn.Module.__init__(loss)
    loss.geometry = SyntheticHandGeometry()
    loss.weights = {
        "hand_vertex": 1.0,
        "contact_gap": 5.0,
        "penetration": 2.0,
        "grasp_stability": 0.5,
        "scene_penetration": 2.0,
    }
    loss.contact_target_distance = 0.005
    loss.contact_topk_fraction = 0.25
    loss.cdist_chunk = 8
    return loss


class Stage2LIGHTGeometryTest(unittest.TestCase):
    def test_contact_distance_uses_surface_patch_not_single_vertex(self):
        loss = geometry_loss()
        hands = torch.zeros(1, 1, 2, 4, 3)
        hands[..., 1, 0] = 1.0
        hands[..., 2, 0] = 2.0
        hands[..., 3, 0] = 3.0
        objects = torch.zeros(1, 1, 1, 3)
        loss.contact_topk_fraction = 0.5
        distance = loss._nearest_distance(hands, objects)
        torch.testing.assert_close(distance, torch.full((1, 1, 2), 0.5))

    def test_exact_target_is_zero_even_with_baseline_penetration(self):
        loss = geometry_loss()
        state = torch.zeros(1, 4, 229)
        state[..., 3:9] = identity_6d(1, 4)
        state[..., 12:18] = identity_6d(1, 4)
        state[..., 99:225] = identity_6d(1, 4, 21).flatten(-2)
        state[..., 225:227] = 1.0
        hand = identity_6d(1, 4, 30).reshape(1, 4, 180)
        predicted_state = state.clone().requires_grad_(True)
        predicted_hand = hand.clone().requires_grad_(True)
        sdf = torch.full((1, 5, 5, 5), -0.1)
        centroid = torch.zeros(1, 3)
        extents = torch.full((1, 3), 2.0)
        result = loss(
            predicted_state,
            predicted_hand,
            state,
            hand,
            torch.zeros(1, 16),
            ["female"],
            torch.zeros(1, 16, 3),
            torch.eye(3)[None],
            torch.eye(4)[None],
            torch.ones(1, 4, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, 4, 4, dtype=torch.bool),
            sdf,
            centroid,
            extents,
            None,
            sdf,
            centroid,
            extents,
            None,
        )
        self.assertEqual(float(result["geometry_loss"]), 0.0)
        result["geometry_loss"].backward()
        self.assertEqual(float(predicted_state.grad.abs().sum()), 0.0)
        self.assertEqual(float(predicted_hand.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
