#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
from pytorch3d import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infer_stage2 import (
    _canonicalize,
    _compose_axis_angle,
    _decanonicalize,
    _interpolate_state,
    _pack_world,
    _relative_axis_angle,
)
from models.motion_state import HOSIStateAdapter


class Stage2LongInferenceTest(unittest.TestCase):
    def test_canonical_roundtrip_preserves_all_contact_channels(self):
        frames = 5
        legacy = torch.zeros(frames, 232)
        legacy[:, :84] = torch.linspace(-0.5, 0.5, frames * 84).reshape(frames, 84)
        identity_6d = transforms.matrix_to_rotation_6d(torch.eye(3))
        legacy[:, 84:216] = identity_6d.repeat(22)
        legacy[:, 216:219] = torch.linspace(-0.2, 0.2, frames * 3).reshape(frames, 3)
        legacy[:, 219:228] = torch.eye(3).flatten()
        legacy[:, 228:232] = torch.tensor(
            [[-1.0, 1.0, -0.5, 0.5], [1.0, -1.0, 0.5, -0.5],
             [-0.2, 0.2, -0.8, 0.8], [0.4, -0.4, 1.0, -1.0],
             [0.0, 0.0, 0.25, -0.25]]
        )
        adapter = HOSIStateAdapter()
        state = adapter.legacy_to_internal(legacy)
        local, _, origin, heading, object_reference = _canonicalize(
            state, torch.zeros(8, 3)
        )
        restored = _decanonicalize(local, origin, heading, object_reference)
        actual = adapter.internal_to_legacy(restored)[:, 228:232]
        torch.testing.assert_close(actual, legacy[:, 228:232], atol=1e-6, rtol=0.0)

    def test_so3_correction_roundtrip(self):
        generator = torch.Generator().manual_seed(7)
        base_axis = torch.randn(64, 3, generator=generator) * 0.8
        target_axis = torch.randn(64, 3, generator=generator) * 0.8
        base = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(base_axis)
        )
        target = transforms.matrix_to_rotation_6d(
            transforms.axis_angle_to_matrix(target_axis)
        )
        restored = _compose_axis_angle(base, _relative_axis_angle(base, target))
        torch.testing.assert_close(
            transforms.rotation_6d_to_matrix(restored),
            transforms.rotation_6d_to_matrix(target),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_temporal_interpolation_preserves_contact_signal(self):
        frames = 3
        joints = torch.zeros(frames, 28, 3)
        rotations = torch.eye(3).reshape(1, 1, 3, 3).repeat(frames, 22, 1, 1)
        object_translation = torch.zeros(frames, 3)
        object_rotation = torch.eye(3).reshape(1, 3, 3).repeat(frames, 1, 1)
        contacts = torch.tensor(
            [[-1.0, 1.0, -0.5, 0.5], [1.0, -1.0, 0.5, -0.5],
             [0.0, 0.25, 1.0, -1.0]]
        )
        state = _pack_world(
            joints, rotations, object_translation, object_rotation, contacts
        )
        hands = transforms.matrix_to_rotation_6d(torch.eye(3)).repeat(frames, 30)
        interpolated, _ = _interpolate_state(state, hands, 3)
        actual = HOSIStateAdapter().internal_to_legacy(interpolated)[:, 228:232]
        torch.testing.assert_close(actual[0], contacts[0], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(
            actual[1], contacts[0] * (2.0 / 3.0) + contacts[1] / 3.0,
            atol=1e-6, rtol=0.0,
        )
        torch.testing.assert_close(actual[-1], contacts[-1], atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
