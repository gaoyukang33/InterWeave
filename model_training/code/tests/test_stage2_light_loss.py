#!/usr/bin/env python3

from pathlib import Path
import sys
import tempfile
import unittest

import torch
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.hand_decoder import HAND_DIM, NATIVE_DIM, UPPER_ROTATION_CHANNELS, InterWeaveStage2LIGHT
from models.stage2_light_normalizer import Stage2LIGHTNormalizer, STATS_SCHEMA
from stage2_light_losses import Stage2LIGHTCoreLoss


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3).expand(*shape, 3, 3)
    return transforms.matrix_to_rotation_6d(matrix)


class Stage2LIGHTLossTest(unittest.TestCase):
    def test_perfect_x0_prediction_is_finite(self):
        dims = {"upper": len(UPPER_ROTATION_CHANNELS), "object": 9, "hand": HAND_DIM}
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            torch.save({"schema": STATS_SCHEMA, "split": "train", "modalities": {
                name: {"mean": torch.zeros(dim), "std": torch.ones(dim)} for name, dim in dims.items()
            }}, handle.name)
            normalizer = Stage2LIGHTNormalizer(handle.name)
        model = InterWeaveStage2LIGHT(dim_model=32, num_heads=4, num_layers=1, ff_dim=64)
        target = torch.zeros(2, 8, NATIVE_DIM)
        target[..., 3:9] = identity_6d(2, 8)
        target[..., 12:18] = identity_6d(2, 8)
        target[..., 99:225] = identity_6d(2, 8, 21).flatten(-2)
        hand = identity_6d(2, 8, 30).reshape(2, 8, HAND_DIM)
        metric = model.clean_targets(target, hand)
        clean = normalizer.normalize_dict(metric)
        prediction = {
            "pred_upper_x0": clean["upper"], "pred_object_x0": clean["object"],
            "pred_hand_x0": clean["hand"], "contact_logits": torch.zeros(2, 8, 2),
        }
        terms = Stage2LIGHTCoreLoss(normalizer)(
            prediction, clean, metric, target[..., 225:229],
            torch.ones(2, 8, dtype=torch.bool), object_mask=torch.ones(2, dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(terms["loss"]))
        self.assertLess(terms["upper_x0"].item(), 1e-8)
        self.assertLess(terms["hand_x0"].item(), 1e-8)


if __name__ == "__main__":
    unittest.main()
