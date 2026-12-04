#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_stage1 import DistributedSourceWeightedSampler


class _Unified:
    windows = [
        {"source": "omomo_occ", "group_id": "a", "sample_id": "0"},
        {"source": "omomo_occ", "group_id": "a", "sample_id": "1"},
        {"source": "omomo_occ", "group_id": "b", "sample_id": "2"},
    ]


class _Dataset:
    unified = _Unified()


class SourceWeightedSamplerTest(unittest.TestCase):
    def test_uniform_window_policy(self):
        sampler = DistributedSourceWeightedSampler(
            _Dataset(), {"omomo_occ": 1.0}, 3, 1, 0,
            balance_source_groups=False,
        )
        torch.testing.assert_close(
            sampler.weights,
            torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.double),
        )

    def test_historical_group_balanced_policy(self):
        sampler = DistributedSourceWeightedSampler(
            _Dataset(), {"omomo_occ": 1.0}, 3, 1, 0,
            balance_source_groups=True,
        )
        torch.testing.assert_close(
            sampler.weights,
            torch.tensor([1 / 4, 1 / 4, 1 / 2], dtype=torch.double),
        )


if __name__ == "__main__":
    unittest.main()
