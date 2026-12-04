#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.interweave_multimodal_diffusion import MultimodalGaussianDiffusion
from models.hand_decoder import (
    ANCHOR_CHANNELS, HAND_DIM, NATIVE_DIM, UPPER_ROTATION_CHANNELS,
    InterWeaveStage2LIGHT,
)


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3).expand(*shape, 3, 3)
    return transforms.matrix_to_rotation_6d(matrix)


def state(batch=2, frames=8):
    value = torch.zeros(batch, frames, NATIVE_DIM)
    value[..., 3:9] = identity_6d(batch, frames)
    value[..., 12:18] = identity_6d(batch, frames)
    value[..., 99:225] = identity_6d(batch, frames, 21).flatten(-2)
    value[..., 18:99] = torch.randn(batch, frames, 81) * 0.1
    return value


class Stage2LIGHTTest(unittest.TestCase):
    def model(self):
        return InterWeaveStage2LIGHT(dim_model=64, num_heads=4, num_layers=2, ff_dim=128, dropout=0.0)

    def test_forward_contract_and_independent_timesteps(self):
        model = self.model()
        stage1 = state()
        clean_hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        clean = model.clean_targets(stage1, clean_hand)
        output = model(
            clean["upper"], clean["object"], clean["hand"], stage1,
            {"upper": torch.tensor([10, 20]), "object": torch.tensor([4, 7]), "hand": torch.tensor([300, 499])},
            valid_mask=torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool),
            object_points=torch.randn(2, 32, 3), scene_points=torch.randn(2, 48, 3), betas=torch.randn(2, 16),
        )
        self.assertEqual(output["pred_upper_x0"].shape, clean["upper"].shape)
        self.assertEqual(output["pred_object_x0"].shape, clean["object"].shape)
        self.assertEqual(output["pred_hand_x0"].shape, clean["hand"].shape)
        self.assertEqual(output["contact_logits"].shape, (2, 8, 2))
        self.assertTrue(all(torch.isfinite(x).all() for x in output.values()))

    def test_assembly_hard_preserves_anchor_prefix_padding_and_final_object(self):
        model = self.model()
        stage1 = state()
        prediction = {
            "pred_upper_x0": torch.randn(2, 8, len(UPPER_ROTATION_CHANNELS)),
            "pred_object_x0": torch.randn(2, 8, 9),
            "pred_hand_x0": torch.randn(2, 8, HAND_DIM),
            "contact_logits": torch.randn(2, 8, 2),
        }
        valid = torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool)
        result = model.assemble_prediction(stage1, prediction, valid_mask=valid)
        refined = result["refined_state"]
        torch.testing.assert_close(refined[..., list(ANCHOR_CHANNELS)], stage1[..., list(ANCHOR_CHANNELS)])
        torch.testing.assert_close(refined[:, :2], stage1[:, :2])
        torch.testing.assert_close(refined[1, 6:], stage1[1, 6:])
        torch.testing.assert_close(refined[0, 7, 9:18], stage1[0, 7, 9:18])
        torch.testing.assert_close(refined[1, 5, 9:18], stage1[1, 5, 9:18])
        torch.testing.assert_close(refined[..., 227:229], stage1[..., 227:229])

    def test_asymmetric_timestep_ranges(self):
        diffusion = MultimodalGaussianDiffusion(
            independent_probability=0.0, asymmetric_probability=1.0
        )
        levels = diffusion.sample_training_timesteps(4096, torch.device("cpu"))
        self.assertTrue(((levels["upper"] >= 50) & (levels["upper"] <= 200)).all())
        self.assertTrue(((levels["object"] >= 25) & (levels["object"] <= 125)).all())
        self.assertTrue(((levels["hand"] >= 250) & (levels["hand"] <= 499)).all())

    def test_q_sample_and_final_ddim_step(self):
        diffusion = MultimodalGaussianDiffusion()
        x0 = torch.randn(2, 8, 9)
        noise = torch.randn_like(x0)
        timestep = torch.tensor([100, 200])
        xt = diffusion.q_sample(x0, timestep, noise)
        recovered = diffusion.ddim_step(xt, x0, timestep, torch.full_like(timestep, -1))
        torch.testing.assert_close(recovered, x0, atol=1e-5, rtol=1e-5)

    def test_complete_ddim_sampling_contract(self):
        model = self.model().eval()
        diffusion = MultimodalGaussianDiffusion(
            steps=8, upper_range=(1, 3), object_range=(0, 2), hand_range=(4, 7)
        )
        stage1 = state(batch=1, frames=4)
        noise = {
            "upper": torch.randn(1, 4, len(UPPER_ROTATION_CHANNELS)),
            "object": torch.randn(1, 4, 9),
            "hand": torch.randn(1, 4, HAND_DIM),
        }
        output = model.sample_ddim(
            diffusion,
            stage1,
            sampling_steps=4,
            valid_mask=torch.ones(1, 4, dtype=torch.bool),
            initial_noise=noise,
        )
        self.assertEqual(output["pred_upper_x0"].shape, noise["upper"].shape)
        self.assertEqual(output["pred_object_x0"].shape, noise["object"].shape)
        self.assertEqual(output["pred_hand_x0"].shape, noise["hand"].shape)
        self.assertEqual(output["contact_logits"].shape, (1, 4, 2))
        self.assertTrue(all(torch.isfinite(value).all() for value in output.values()))


if __name__ == "__main__":
    unittest.main()
