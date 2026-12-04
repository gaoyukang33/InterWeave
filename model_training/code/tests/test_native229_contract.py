#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
from torch import nn
import pytorch3d.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.motion_state import HOSIStateAdapter
from models.coarse_stage import Sampler


def clean_legacy_state(batch=2, frames=4):
    joints = torch.randn(batch, frames, 28, 3) * 0.2
    body_aa = torch.randn(batch, frames, 22, 3) * 0.4
    body_6d = transforms.matrix_to_rotation_6d(
        transforms.axis_angle_to_matrix(body_aa)
    )
    object_translation = torch.randn(batch, frames, 3) * 0.2
    object_matrix = transforms.axis_angle_to_matrix(
        torch.randn(batch, frames, 3) * 0.4
    )
    contacts = torch.randint(0, 2, (batch, frames, 4)).float()
    return torch.cat(
        (
            joints.flatten(-2), body_6d.flatten(-2), object_translation,
            object_matrix.flatten(-2), contacts,
        ),
        dim=-1,
    )


class MockNativeModel(nn.Module):
    diffusion_state_space = "native229"

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.adapter = HOSIStateAdapter()

    def encode_legacy(self, state):
        return self.adapter.legacy_to_internal(state)

    def decode_internal(self, state):
        return self.adapter.internal_to_legacy(state, detach_global_for_local=True)

    def forward(self, x, *args, **kwargs):
        if x.shape[-1] != 229:
            raise AssertionError(f"model received {x.shape[-1]}D")
        return torch.zeros_like(x) + self.anchor


class DatasetStub:
    load_scene = False
    use_object_keypoints = False
    nb_voxels = [32, 32, 32]
    max_window_size = 4


class Native229ContractTest(unittest.TestCase):
    def test_clean_adapter_round_trip(self):
        adapter = HOSIStateAdapter()
        legacy = clean_legacy_state()
        restored = adapter.internal_to_legacy(adapter.legacy_to_internal(legacy))
        torch.testing.assert_close(restored, legacy, atol=2e-5, rtol=2e-5)

    def _sampler(self, timesteps=4):
        sampler = Sampler(
            device="cpu", mask_ind=-1, emb_f=0, batch_size=2,
            channel=229, state_space="native229", auto_regre_num=2,
            timesteps=timesteps, ddim_timesteps=1, cm_timesteps=1,
            scene_type=None, temp_voxel_num=0, w=1, is_mix=False,
        )
        sampler.set_dataset_and_model(DatasetStub(), MockNativeModel())
        return sampler

    def test_native_training_noise_and_loss(self):
        sampler = self._sampler()
        legacy = clean_legacy_state()
        mask = torch.zeros_like(legacy, dtype=torch.bool)
        mask[:, :2] = True
        batch, frames = legacy.shape[:2]
        result = sampler.p_losses(
            legacy, legacy[..., :84], torch.eye(4).repeat(batch, 1, 1),
            torch.zeros(batch, dtype=torch.long), mask,
            torch.tensor([0, 3]), None, None, None, None, None, None,
            None, None, None, None, None, torch.ones(batch, dtype=torch.bool),
            torch.ones(batch, dtype=torch.bool), None,
            torch.eye(3).repeat(batch, 1, 1), None, None, None, None,
            contact_valid_mask=torch.ones(batch, frames, 4, dtype=torch.bool),
            object_loss_mask=torch.ones(batch), contact_loss_mask=torch.ones(batch),
        )
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertEqual(sampler.channel, 229)

    def test_ddpm_loop_returns_legacy_output(self):
        sampler = self._sampler(timesteps=2)
        legacy = clean_legacy_state()
        batch = legacy.shape[0]
        outputs, occs = sampler.p_sample_loop(
            legacy[:, :2], torch.eye(4).repeat(batch, 1, 1),
            torch.zeros(batch, dtype=torch.long), None, None, None, None,
            None, None, None, None, None, None, None, None,
            torch.ones(batch, dtype=torch.bool), torch.ones(batch, dtype=torch.bool),
            None, None, torch.eye(3).repeat(batch, 1, 1), {}, ["dummy"] * batch,
        )
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[-1].shape[-1], 232)
        self.assertEqual(occs, [])

    def test_channel_contract_fails_closed(self):
        with self.assertRaises(ValueError):
            Sampler(
                device="cpu", mask_ind=-1, emb_f=0, batch_size=1,
                channel=232, state_space="native229", auto_regre_num=2,
                timesteps=4, ddim_timesteps=1, cm_timesteps=1,
            )


if __name__ == "__main__":
    unittest.main()
