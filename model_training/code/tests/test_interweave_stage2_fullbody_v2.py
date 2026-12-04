#!/usr/bin/env python3

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from pytorch3d import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.fullbody_diffusion import FullbodyGaussianDiffusion, MODALITIES
from models.fullbody_backbone import (
    CORRECTION_DIMS, HAND_DIM, LOWER_ROTATION_CHANNELS, NATIVE_DIM,
    UPPER_ROTATION_CHANNELS, InterWeaveStage2Fullbody, neutral_hand_rot6d_like,
)
from models.stage2_fullbody_normalizer import STATS_SCHEMA, Stage2FullbodyNormalizer
from stage2_fullbody_v2_losses import Stage2FullbodyCoreLoss, quality_gate_targets


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3).expand(*shape, 3, 3)
    return transforms.matrix_to_rotation_6d(matrix)


def make_state(batch=2, frames=8):
    value = torch.zeros(batch, frames, NATIVE_DIM)
    value[..., 3:9] = identity_6d(batch, frames)
    value[..., 12:18] = identity_6d(batch, frames)
    value[..., 99:225] = identity_6d(batch, frames, 21).flatten(-2)
    value[..., 18:99] = torch.randn(batch, frames, 81) * 0.1
    return value


class Stage2FullbodyTest(unittest.TestCase):
    def model(self):
        return InterWeaveStage2Fullbody(
            dim_model=64, num_heads=4, num_layers=2, ff_dim=128, dropout=0.0
        )

    def test_clean_targets_are_relative_corrections(self):
        model = self.model()
        stage1 = make_state()
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        clean = model.clean_targets(stage1, stage1.clone(), hand)
        for name in ("root", "lower", "upper", "object"):
            torch.testing.assert_close(clean[name], torch.zeros_like(clean[name]), atol=1e-6, rtol=0)
        torch.testing.assert_close(clean["hand"], hand)

    def test_forward_contract_and_independent_timesteps(self):
        model = self.model()
        stage1 = make_state()
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        clean = model.clean_targets(stage1, stage1, hand)
        timesteps = {
            "root": torch.tensor([10, 20]), "lower": torch.tensor([30, 40]),
            "upper": torch.tensor([50, 60]), "object": torch.tensor([70, 80]),
            "hand": torch.tensor([300, 499]),
        }
        output = model(
            *(clean[name] for name in MODALITIES), stage1, timesteps,
            valid_mask=torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool),
            object_points=torch.randn(2, 32, 3), scene_points=torch.randn(2, 48, 3),
            betas=torch.randn(2, 16),
        )
        for name in MODALITIES:
            self.assertEqual(output[f"pred_{name}_x0"].shape, clean[name].shape)
        self.assertEqual(output["gate_logits"].shape, (2, 8, 5))
        self.assertEqual(output["contact_logits"].shape, (2, 8, 2))
        self.assertTrue(all(torch.isfinite(value).all() for value in output.values()))

    def test_interaction_conditioning_forward_is_finite(self):
        model = InterWeaveStage2Fullbody(
            dim_model=64, num_heads=4, num_layers=2, ff_dim=128, dropout=0.0,
            interaction_conditioning=True,
        )
        stage1 = make_state(batch=2, frames=8)
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        clean = model.clean_targets(stage1, stage1, hand)
        output = model(
            *(clean[name] for name in MODALITIES), stage1,
            {name: torch.zeros(2, dtype=torch.long) for name in MODALITIES},
            valid_mask=torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool),
            object_points=torch.randn(2, 32, 3), scene_points=torch.randn(2, 48, 3),
            betas=torch.randn(2, 16),
        )
        self.assertTrue(all(torch.isfinite(value).all() for value in output.values()))
        self.assertEqual(output["gate_logits"].shape, (2, 8, 5))

    def test_assembly_opens_full_body_but_preserves_contract_frames(self):
        model = self.model()
        stage1 = make_state()
        prediction = {
            "pred_root_x0": torch.full((2, 8, 6), 0.1),
            "pred_lower_x0": torch.full((2, 8, CORRECTION_DIMS["lower"]), 0.1),
            "pred_upper_x0": torch.full((2, 8, CORRECTION_DIMS["upper"]), -0.1),
            "pred_object_x0": torch.full((2, 8, 6), 0.1),
            "pred_hand_x0": identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM),
            "gate_logits": torch.full((2, 8, 5), 100.0),
            "contact_logits": torch.ones(2, 8, 2),
        }
        valid = torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool)
        result = model.assemble_prediction(stage1, prediction, valid_mask=valid)
        refined = result["refined_state"]
        torch.testing.assert_close(refined[:, :2], stage1[:, :2])
        torch.testing.assert_close(refined[1, 6:], stage1[1, 6:])
        torch.testing.assert_close(refined[0, 7, 9:18], stage1[0, 7, 9:18])
        torch.testing.assert_close(refined[1, 5, 9:18], stage1[1, 5, 9:18])
        torch.testing.assert_close(refined[..., 227:229], stage1[..., 227:229])
        self.assertFalse(torch.allclose(refined[0, 3, 0:9], stage1[0, 3, 0:9]))
        self.assertFalse(torch.allclose(
            refined[0, 3, list(LOWER_ROTATION_CHANNELS)],
            stage1[0, 3, list(LOWER_ROTATION_CHANNELS)],
        ))
        self.assertFalse(torch.allclose(
            refined[0, 3, list(UPPER_ROTATION_CHANNELS)],
            stage1[0, 3, list(UPPER_ROTATION_CHANNELS)],
        ))
        self.assertTrue(torch.isfinite(refined).all())

    def test_oracle_corrections_reconstruct_nonzero_target(self):
        model = self.model()
        stage1 = make_state(batch=1, frames=6)
        target = stage1.clone()
        target[..., 0:3] += torch.tensor([0.2, -0.1, 0.05])
        target[..., 9:12] += torch.tensor([-0.1, 0.05, 0.15])
        target[..., 3:9] = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(torch.full((1, 6, 3), 0.08))
        )
        target[..., 12:18] = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(torch.full((1, 6, 3), -0.06))
        )
        for channels, joints, scale in (
            (LOWER_ROTATION_CHANNELS, len(LOWER_ROTATION_CHANNELS) // 6, 0.04),
            (UPPER_ROTATION_CHANNELS, len(UPPER_ROTATION_CHANNELS) // 6, -0.03),
        ):
            index = torch.as_tensor(channels)
            rotation = transforms.matrix_to_rotation_6d(
                transforms.axis_angle_to_matrix(torch.full((1, 6, joints, 3), scale))
            ).flatten(-2)
            target = target.index_copy(-1, index, rotation)
        target[..., 18:99] += torch.randn_like(target[..., 18:99]) * 0.02
        hand = identity_6d(1, 6, 30).reshape(1, 6, HAND_DIM)
        clean = model.clean_targets(stage1, target, hand)
        prediction = {f"pred_{name}_x0": clean[name] for name in MODALITIES}
        prediction["gate_logits"] = torch.full((1, 6, 5), 100.0)
        prediction["contact_logits"] = torch.zeros(1, 6, 2)
        result = model.assemble_prediction(stage1, prediction, base_hand=hand)
        refined = result["refined_state"]
        torch.testing.assert_close(refined[:, 2:, 0:9], target[:, 2:, 0:9], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(refined[:, 2:-1, 9:18], target[:, 2:-1, 9:18], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(refined[:, 2:, 18:225], target[:, 2:, 18:225], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(refined[:, -1, 9:18], stage1[:, -1, 9:18])
        torch.testing.assert_close(result["hand_rot6d"], hand)

    def test_assembly_is_differentiable(self):
        model = self.model()
        stage1 = make_state(batch=1, frames=4)
        prediction = {
            f"pred_{name}_x0": (torch.randn(1, 4, CORRECTION_DIMS[name]) * 0.05).requires_grad_()
            for name in MODALITIES
        }
        prediction["gate_logits"] = (torch.randn(1, 4, 5) * 0.05).requires_grad_()
        prediction["contact_logits"] = (torch.randn(1, 4, 2) * 0.05).requires_grad_()
        result = model.assemble_prediction(
            stage1, prediction, valid_mask=torch.ones(1, 4, dtype=torch.bool)
        )
        loss = result["refined_state"].square().mean() + result["hand_rot6d"].square().mean()
        loss.backward()
        for value in prediction.values():
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()), 0.0)

    def test_soft_gate_scales_translation_correction(self):
        model = self.model()
        stage1 = make_state(batch=1, frames=4)
        prediction = {
            f"pred_{name}_x0": torch.zeros(1, 4, CORRECTION_DIMS[name]) for name in MODALITIES
        }
        prediction["pred_root_x0"][..., 0] = 2.0
        prediction["pred_object_x0"][..., 0] = 4.0
        prediction["pred_hand_x0"] = identity_6d(1, 4, 30).reshape(1, 4, HAND_DIM)
        prediction["gate_logits"] = torch.zeros(1, 4, 5)
        prediction["contact_logits"] = torch.zeros(1, 4, 2)
        refined = model.assemble_prediction(stage1, prediction)["refined_state"]
        self.assertAlmostEqual(float(refined[0, 2, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(refined[0, 2, 9]), 2.0, places=5)

    def test_hand_gate_interpolates_on_so3(self):
        model = self.model()
        stage1 = make_state(batch=1, frames=4)
        target_rotation = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(
                torch.tensor([0.0, 0.0, torch.pi / 2]).expand(1, 4, 30, 3)
            )
        ).flatten(-2)
        prediction = {
            f"pred_{name}_x0": torch.zeros(1, 4, CORRECTION_DIMS[name])
            for name in MODALITIES
        }
        prediction["pred_hand_x0"] = target_rotation
        prediction["gate_logits"] = torch.full((1, 4, 5), -100.0)
        prediction["gate_logits"][..., 4] = 0.0
        prediction["contact_logits"] = torch.zeros(1, 4, 2)
        hand = model.assemble_prediction(stage1, prediction)["hand_rot6d"]
        matrix = transforms.rotation_6d_to_matrix(hand[0, 2].reshape(30, 6))
        angle = torch.linalg.vector_norm(
            transforms.matrix_to_axis_angle(matrix), dim=-1
        )
        torch.testing.assert_close(
            angle, torch.full_like(angle, torch.pi / 4), atol=1e-5, rtol=1e-5
        )

    def test_quality_targets_close_for_good_coarse_and_open_for_error(self):
        model = self.model()
        stage1 = make_state()
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        clean = model.clean_targets(stage1, stage1.clone(), hand)
        base_hand = neutral_hand_rot6d_like(hand)
        quality = quality_gate_targets(clean, base_hand)
        self.assertLess(float(quality["root"].max()), 0.02)
        self.assertLess(float(quality["lower"].max()), 0.02)
        degraded = dict(clean)
        degraded["root"] = clean["root"].clone()
        degraded["root"][..., 0] = 0.1
        degraded_quality = quality_gate_targets(degraded, base_hand)
        self.assertGreater(float(degraded_quality["root"].min()), 0.9)

    def test_modality_specific_snr_and_ddim(self):
        diffusion = FullbodyGaussianDiffusion(steps=8, asymmetric_ranges={
            "root": (0, 1), "lower": (1, 2), "upper": (2, 3),
            "object": (3, 4), "hand": (4, 7),
        })
        self.assertGreater(float(diffusion.alpha_bar("root")[3]), float(diffusion.alpha_bar("hand")[3]))
        x0 = torch.randn(2, 4, 6)
        noise = torch.randn_like(x0)
        timestep = torch.tensor([2, 5])
        xt = diffusion.q_sample("root", x0, timestep, noise)
        recovered = diffusion.ddim_step("root", xt, x0, timestep, torch.full_like(timestep, -1))
        torch.testing.assert_close(recovered, x0, atol=1e-5, rtol=1e-5)

    def test_perfect_core_prediction_is_finite(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            torch.save({
                "schema": STATS_SCHEMA,
                "split": "train",
                "stats_mask": {
                    "preserve_prefix_frames": 2,
                    "exclude_final_object_frame": True,
                },
                "training_frames": {name: 12 for name in MODALITIES},
                "modalities": {
                    name: {"mean": torch.zeros(dim), "std": torch.ones(dim)}
                    for name, dim in CORRECTION_DIMS.items()
                },
            }, handle.name)
            normalizer = Stage2FullbodyNormalizer(handle.name)
        model = self.model()
        stage1 = make_state()
        target = stage1.clone()
        target[..., 0] += 0.1
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        metric = model.clean_targets(stage1, target, hand)
        clean = normalizer.normalize_dict(metric)
        prediction = {f"pred_{name}_x0": clean[name] for name in MODALITIES}
        prediction.update({
            "gate_logits": torch.full((2, 8, 5), 100.0),
            "contact_logits": torch.zeros(2, 8, 2),
        })
        terms = Stage2FullbodyCoreLoss(normalizer)(
            prediction, clean, metric, target[..., 225:229],
            torch.ones(2, 8, dtype=torch.bool), object_mask=torch.ones(2, dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(terms["loss"]))
        for name in MODALITIES:
            self.assertLess(float(terms[f"{name}_x0"]), 1e-8)


if __name__ == "__main__":
    unittest.main()
