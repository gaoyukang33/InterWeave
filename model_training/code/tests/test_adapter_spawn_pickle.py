#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.interweave_coarse_stage_adapter import InterWeaveCoarseStageAdapter


class AdapterSpawnPickleTest(unittest.TestCase):
    def test_large_bps_mapping_is_not_serialized(self):
        adapter = object.__new__(InterWeaveCoarseStageAdapter)
        adapter.__dict__.update(
            use_random_frame_bps=True,
            _sequence_bps_data=np.zeros((8, 1024, 3), dtype=np.float32),
            _sequence_bps_entries={"motion.npz": {"offset": 0, "length": 8}},
            sentinel="preserved",
        )

        state = adapter.__getstate__()

        self.assertIsNone(state["_sequence_bps_data"])
        self.assertIsNone(state["_sequence_bps_entries"])
        self.assertEqual(state["sentinel"], "preserved")

    def test_spawn_child_reopens_read_only_store(self):
        adapter = object.__new__(InterWeaveCoarseStageAdapter)
        state = {
            "use_random_frame_bps": True,
            "_sequence_bps_data": None,
            "_sequence_bps_entries": None,
        }
        with mock.patch.object(
            InterWeaveCoarseStageAdapter, "_load_sequence_bps_store"
        ) as reopen:
            adapter.__setstate__(state)
        reopen.assert_called_once_with()

    def test_fixed_bps_child_does_not_open_sequence_store(self):
        adapter = object.__new__(InterWeaveCoarseStageAdapter)
        state = {
            "use_random_frame_bps": False,
            "_sequence_bps_data": None,
            "_sequence_bps_entries": None,
        }
        with mock.patch.object(
            InterWeaveCoarseStageAdapter, "_load_sequence_bps_store"
        ) as reopen:
            adapter.__setstate__(state)
        reopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
