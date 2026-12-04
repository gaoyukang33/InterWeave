#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
from pytorch3d import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.fullbody_diffusion import MODALITIES
from models.contact_backbone import (
    CORRECTION_DIMS,
    HAND_DIM,
    LOWER_ROTATION_CHANNELS,
    InterWeaveStage2ContactRepair,
)
from stage2_contact_repair_losses import (
    PersistentContactLoss,
    persistent_anchor_targets,
)


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3)
    matrix = matrix.expand(*shape, 3, 3)
    return transforms.matrix_to_rotation_6d(matrix)


def make_state(batch=2, frames=6):
    state = torch.zeros(batch, frames, 229)
    state[..., 3:9] = identity_6d(batch, frames)
    state[..., 12:18] = identity_6d(batch, frames)
    state[..., 99:225] = identity_6d(batch, frames, 21).flatten(-2)
    base_positions = torch.randn(batch, 1, 81) * 0.1
    state[..., 18:99] = base_positions.expand(-1, frames, -1)
    return state


class Stage2ContactRepairTest(unittest.TestCase):
    def model(self):
        return InterWeaveStage2ContactRepair(
            dim_model=64, num_heads=4, num_layers=2, ff_dim=128,
            dropout=0.0,
        )

    def inputs(self, batch=2, frames=6, points=24):
        stage1 = make_state(batch, frames)
        hand = identity_6d(batch, frames, 30).reshape(batch, frames, HAND_DIM)
        clean = self.model().clean_targets(stage1, stage1, hand)
        surface = torch.randn(batch, points, 3) * 0.2
        normals = torch.nn.functional.normalize(
            torch.randn_like(surface), dim=-1
        )
        return stage1, hand, clean, surface, normals

    def test_forward_contract_contains_persistent_contact_state(self):
        model = self.model()
        stage1, hand, clean, surface, normals = self.inputs()
        output = model(
            *(clean[name] for name in MODALITIES), stage1,
            {name: torch.arange(2) for name in MODALITIES},
            valid_mask=torch.tensor([[1] * 6, [1] * 5 + [0]], dtype=torch.bool),
            object_points=surface, object_normals=normals,
            object_mask=torch.ones(2, dtype=torch.bool),
            scene_points=torch.randn(2, 32, 3), betas=torch.randn(2, 16),
            coarse_hand_rot6d=hand,
        )
        for name in MODALITIES:
            self.assertEqual(output[f"pred_{name}_x0"].shape, clean[name].shape)
        self.assertEqual(output["contact_logits"].shape, (2, 6, 2))
        self.assertEqual(output["stick_logits"].shape, (2, 6, 2))
        self.assertEqual(output["contact_anchor_logits"].shape, (2, 6, 2, 24))
        self.assertEqual(output["contact_anchor_local"].shape, (2, 6, 2, 3))
        self.assertTrue(all(torch.isfinite(value).all() for value in output.values()))

    def test_clean_target_and_assembly_preserve_stable_subspace(self):
        model = self.model()
        stage1, hand, clean, _, _ = self.inputs(batch=1)
        self.assertEqual(float(clean["root"].abs().max()), 0.0)
        self.assertEqual(float(clean["lower"].abs().max()), 0.0)
        prediction = {
            f"pred_{name}_x0": torch.randn_like(clean[name]) * 0.1
            for name in MODALITIES
        }
        prediction["pred_hand_x0"] = hand
        prediction["gate_logits"] = torch.full((1, 6, 5), 100.0)
        prediction["contact_logits"] = torch.zeros(1, 6, 2)
        result = model.assemble_prediction(stage1, prediction, base_hand=hand)
        refined = result["refined_state"]
        torch.testing.assert_close(refined[..., 0:9], stage1[..., 0:9])
        torch.testing.assert_close(
            refined[..., list(LOWER_ROTATION_CHANNELS)],
            stage1[..., list(LOWER_ROTATION_CHANNELS)],
        )
        rebuilt = model._rebuild_body_positions(stage1, refined)
        torch.testing.assert_close(refined[..., 18:99], rebuilt)
        object_delta = torch.linalg.vector_norm(
            refined[..., 9:12] - stage1[..., 9:12], dim=-1
        )
        self.assertLessEqual(float(object_delta.max()), 0.050001)

    def test_anchor_target_is_constant_inside_contact_episode(self):
        points = torch.tensor([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]])
        wrists = torch.zeros(1, 6, 2, 3)
        wrists[0, 1:4, 0, 0] = torch.tensor([0.08, 0.12, 0.09])
        wrists[0, 5, 0, 0] = 0.2
        mask = torch.zeros(1, 6, 2, dtype=torch.bool)
        mask[0, 1:4, 0] = True
        mask[0, 5, 0] = True
        target = persistent_anchor_targets(wrists, points, mask)
        self.assertTrue(torch.equal(target[0, 1:4, 0], torch.ones(3, dtype=torch.long)))
        self.assertEqual(int(target[0, 5, 0]), 2)

    def test_persistent_contact_loss_is_finite_and_differentiable(self):
        model = self.model()
        stage1, hand, clean, surface, normals = self.inputs(batch=1)
        target = stage1.clone()
        target[:, 2:5, 225:227] = 1.0
        output = model(
            *(clean[name] for name in MODALITIES), stage1,
            {name: torch.zeros(1, dtype=torch.long) for name in MODALITIES},
            valid_mask=torch.ones(1, 6, dtype=torch.bool),
            object_points=surface, object_normals=normals,
            object_mask=torch.ones(1, dtype=torch.bool),
            scene_points=torch.randn(1, 32, 3), betas=torch.zeros(1, 16),
            coarse_hand_rot6d=hand,
        )
        assembled = model.assemble_prediction(stage1, output, base_hand=hand)
        terms = PersistentContactLoss()(
            output, assembled["refined_state"], target, surface, normals,
            torch.ones(1, 6, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
            torch.ones(1, 6, 4, dtype=torch.bool),
            torch.ones(1, 6, 4),
        )
        self.assertTrue(torch.isfinite(terms["persistent_contact_loss"]))
        terms["persistent_contact_loss"].backward()
        gradient = model.contact_encoder.anchor_query.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())


if __name__ == "__main__":
    unittest.main()

