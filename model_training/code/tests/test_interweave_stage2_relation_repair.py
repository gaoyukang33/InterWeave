#!/usr/bin/env python3

from pathlib import Path
import sys
import unittest

import torch
from pytorch3d import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.fullbody_diffusion import (
    MODALITIES,
    FullbodyGaussianDiffusion,
)
from models.fullbody_backbone import (
    CORRECTION_DIMS,
    HAND_DIM,
    LOWER_ROTATION_CHANNELS,
)
from models.relation_backbone import (
    HAND_SITES,
    RELATION_FEATURES,
    InterWeaveStage2RelationRepair,
    dense_relation_field,
    world_to_object_sites,
)
from stage2_relation_repair_losses import (
    MANO_CONTACT_SITE_INDICES,
    RelationMotionClosureLoss,
    select_contact_sites,
)
from datasets.stage2_rollout import Stage2RolloutDataset
from infer_stage2 import (
    _estimate_stage1_contacts,
    _noise,
)


HAS_LICENSED_BODY_ASSETS = (Path(__file__).resolve().parents[1] / "assets").is_dir()


def identity_6d(*shape):
    matrix = torch.eye(3).reshape(*([1] * len(shape)), 3, 3)
    return transforms.matrix_to_rotation_6d(
        matrix.expand(*shape, 3, 3)
    )


def make_state(batch=2, frames=6):
    state = torch.zeros(batch, frames, 229)
    state[..., 3:9] = identity_6d(batch, frames)
    state[..., 12:18] = identity_6d(batch, frames)
    state[..., 99:225] = identity_6d(batch, frames, 21).flatten(-2)
    state[..., 18:99] = torch.randn(batch, 1, 81).expand(-1, frames, -1) * 0.1
    return state


class Stage2RelationRepairTest(unittest.TestCase):
    def model(self, points=8):
        return InterWeaveStage2RelationRepair(
            dim_model=64,
            num_heads=4,
            num_layers=2,
            ff_dim=128,
            dropout=0.0,
            relation_points=points,
        )

    def inputs(self, batch=2, frames=6, points=8):
        stage1 = make_state(batch, frames)
        hand = identity_6d(batch, frames, 30).reshape(batch, frames, HAND_DIM)
        clean = self.model(points).clean_targets(stage1, stage1, hand)
        surface = torch.randn(batch, points, 3) * 0.2
        normals = torch.nn.functional.normalize(torch.randn_like(surface), dim=-1)
        relation = torch.randn(
            batch, frames, HAND_SITES, points, RELATION_FEATURES
        )
        return stage1, hand, clean, surface, normals, relation

    def test_forward_has_joint_relation_state_and_no_stable_motion_tokens(self):
        model = self.model()
        stage1, hand, clean, surface, normals, relation = self.inputs()
        relation.requires_grad_(True)
        levels = {name: torch.arange(2) for name in MODALITIES}
        levels["relation"] = levels["hand"]
        output = model(
            *(clean[name] for name in MODALITIES),
            relation,
            stage1,
            levels,
            valid_mask=torch.tensor([[1] * 6, [1] * 5 + [0]], dtype=torch.bool),
            object_points=surface,
            object_normals=normals,
            object_mask=torch.ones(2, dtype=torch.bool),
            scene_points=torch.randn(2, 16, 3),
            betas=torch.randn(2, 16),
            coarse_hand_rot6d=hand,
            coarse_relation=torch.zeros_like(relation),
        )
        for name in MODALITIES:
            self.assertEqual(output[f"pred_{name}_x0"].shape, clean[name].shape)
        self.assertEqual(output["pred_relation_x0"].shape, relation.shape)
        self.assertEqual(output["site_contact_logits"].shape, (2, 6, HAND_SITES))
        self.assertFalse(hasattr(model, "root_input"))
        self.assertFalse(hasattr(model, "lower_input"))
        output["pred_hand_x0"].sum().backward()
        self.assertIsNotNone(relation.grad)
        self.assertGreater(float(relation.grad.abs().sum()), 0.0)

    def test_dense_relation_is_rigid_object_frame_invariant(self):
        state = make_state(batch=1, frames=3)
        points = torch.randn(1, 8, 3) * 0.2
        normals = torch.nn.functional.normalize(torch.randn_like(points), dim=-1)
        local_sites = torch.randn(1, 3, HAND_SITES, 3) * 0.1
        sites = local_sites + state[..., 9:12].unsqueeze(-2)
        first = dense_relation_field(sites, state, points, normals)
        translation = torch.tensor([0.3, -0.2, 0.1])
        moved_state = state.clone()
        moved_state[..., 9:12] += translation
        moved_sites = sites + translation
        second = dense_relation_field(moved_sites, moved_state, points, normals)
        torch.testing.assert_close(first, second)

    def test_object_reference_rotation_matches_geometry_contract(self):
        state = make_state(batch=1, frames=2)
        angle = torch.tensor(torch.pi / 2)
        c, s = torch.cos(angle), torch.sin(angle)
        reference = torch.tensor(
            [[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]]
        )
        heading = torch.tensor(
            [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]]
        )
        canonical_to_world = torch.eye(4).unsqueeze(0)
        canonical_to_world[:, :3, :3] = heading
        sites = torch.randn(1, 2, HAND_SITES, 3)
        actual = world_to_object_sites(
            sites,
            state,
            object_rotation_reference=reference,
            canonical_to_world=canonical_to_world,
        )
        raw_rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
        effective = (
            heading.transpose(-1, -2)[:, None]
            @ raw_rotation
            @ reference[:, None]
        )
        expected = torch.einsum(
            "btij,btsj->btsi",
            effective.transpose(-1, -2),
            sites - state[..., 9:12].unsqueeze(-2),
        )
        torch.testing.assert_close(actual, expected)

    def test_surface_permutation_is_invariant_for_motion_and_equivariant_for_relation(self):
        model = self.model().eval()
        stage1, hand, clean, surface, normals, relation = self.inputs(batch=1)
        levels = {
            name: torch.zeros(1, dtype=torch.long)
            for name in (*MODALITIES, "relation")
        }
        kwargs = {
            "valid_mask": torch.ones(1, 6, dtype=torch.bool),
            "object_mask": torch.ones(1, dtype=torch.bool),
            "scene_points": torch.randn(1, 16, 3),
            "betas": torch.zeros(1, 16),
            "coarse_hand_rot6d": hand,
        }
        with torch.no_grad():
            first = model(
                *(clean[name] for name in MODALITIES),
                relation,
                stage1,
                levels,
                object_points=surface,
                object_normals=normals,
                coarse_relation=torch.zeros_like(relation),
                **kwargs,
            )
            permutation = torch.tensor([3, 0, 7, 1, 5, 2, 6, 4])
            second = model(
                *(clean[name] for name in MODALITIES),
                relation.index_select(3, permutation),
                stage1,
                levels,
                object_points=surface.index_select(1, permutation),
                object_normals=normals.index_select(1, permutation),
                coarse_relation=torch.zeros_like(relation).index_select(
                    3, permutation
                ),
                **kwargs,
            )
        for name in ("upper", "object", "hand"):
            torch.testing.assert_close(
                first[f"pred_{name}_x0"],
                second[f"pred_{name}_x0"],
                atol=2e-5,
                rtol=2e-5,
            )
        torch.testing.assert_close(
            first["pred_relation_x0"].index_select(3, permutation),
            second["pred_relation_x0"],
            atol=2e-5,
            rtol=2e-5,
        )

    def test_assembly_preserves_stage1_root_and_lower_body(self):
        model = self.model()
        stage1, hand, clean, _, _, relation = self.inputs(batch=1)
        prediction = {
            f"pred_{name}_x0": torch.randn_like(clean[name]) for name in MODALITIES
        }
        prediction.update(
            {
                "pred_hand_x0": hand,
                "pred_relation_x0": relation,
                "gate_logits": torch.tensor(
                    [-12.0, -12.0, 12.0, 12.0, 12.0]
                ).reshape(1, 1, 5).expand(1, 6, 5),
                "contact_logits": torch.zeros(1, 6, 2),
            }
        )
        result = model.assemble_prediction(stage1, prediction, base_hand=hand)
        refined = result["refined_state"]
        torch.testing.assert_close(refined[..., :9], stage1[..., :9])
        torch.testing.assert_close(
            refined[..., list(LOWER_ROTATION_CHANNELS)],
            stage1[..., list(LOWER_ROTATION_CHANNELS)],
        )

    def test_short_ddim_jointly_samples_relation_without_drift(self):
        model = self.model()
        stage1, hand, _, surface, normals, relation = self.inputs(batch=1)
        prediction = model.sample_ddim(
            FullbodyGaussianDiffusion(),
            stage1,
            sampling_steps=2,
            valid_mask=torch.ones(1, 6, dtype=torch.bool),
            object_points=surface,
            object_normals=normals,
            object_mask=torch.ones(1, dtype=torch.bool),
            scene_points=torch.randn(1, 16, 3),
            betas=torch.zeros(1, 16),
            coarse_hand_rot6d=hand,
            coarse_relation=torch.zeros_like(relation),
        )
        self.assertEqual(prediction["pred_relation_x0"].shape, relation.shape)
        self.assertTrue(
            all(torch.isfinite(value).all() for value in prediction.values())
        )
        self.assertEqual(float(prediction["pred_root_x0"].abs().max()), 0.0)
        self.assertEqual(float(prediction["pred_lower_x0"].abs().max()), 0.0)

    def test_contact_sites_are_actual_mano_vertices(self):
        self.assertEqual(
            MANO_CONTACT_SITE_INDICES,
            (268, 317, 444, 673, 556, 745),
        )
        vertices = torch.zeros(1, 2, 2, 778, 3)
        for index in MANO_CONTACT_SITE_INDICES:
            vertices[..., index, :] = float(index)
        sites = select_contact_sites(vertices)
        self.assertEqual(sites.shape, (1, 2, HAND_SITES, 3))
        expected = torch.tensor(MANO_CONTACT_SITE_INDICES, dtype=sites.dtype)
        torch.testing.assert_close(sites[0, 0, :6, 0], expected)
        torch.testing.assert_close(sites[0, 0, 6:, 0], expected)

    def test_stable_fps_is_deterministic_and_spread(self):
        points = torch.stack(
            (torch.linspace(-1, 1, 32), torch.zeros(32), torch.zeros(32)),
            dim=-1,
        )
        first = Stage2RolloutDataset._farthest_point_indices(points, 8)
        second = Stage2RolloutDataset._farthest_point_indices(points, 8)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.unique().numel(), 8)
        self.assertIn(0, first.tolist())
        self.assertIn(31, first.tolist())

    def test_stable_fps_cache_is_shared_by_object(self):
        dataset = object.__new__(Stage2RolloutDataset)
        dataset.stable_object_sampling = True
        dataset.records = [
            {"object_name": "shared_object"},
            {"object_name": "shared_object"},
        ]
        dataset._stable_object_index_cache = {}
        points = torch.randn(64, 3)
        first = dataset._object_indices(points, 8, 0, 0)
        second = dataset._object_indices(points.clone(), 8, 1, 1)
        torch.testing.assert_close(first, second)
        self.assertEqual(len(dataset._stable_object_index_cache), 1)

    @unittest.skipUnless(HAS_LICENSED_BODY_ASSETS, "requires licensed SMPL-X assets")
    def test_continuous_contact_losses_are_active_and_differentiable(self):
        target_state = make_state(batch=1, frames=4)
        target_state[..., 225:227] = 1.0
        predicted_state = target_state.clone()
        object_points = torch.zeros(1, 8, 3)
        object_points[0, 1:, 0] = torch.linspace(0.2, 0.8, 7)
        object_normals = torch.zeros_like(object_points)
        object_normals[..., 2] = 1.0
        target_sites = torch.full((1, 4, HAND_SITES, 3), 0.1)
        target_sites[..., 0, :] = 0.0
        target_sites[..., 6, :] = 0.0
        drift = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1, 1) * 0.03
        predicted_sites = (target_sites + drift).requires_grad_()
        clean_relation = dense_relation_field(
            target_sites, target_state, object_points, object_normals
        )
        predicted_relation = torch.zeros_like(
            clean_relation, requires_grad=True
        )
        prediction = {
            "pred_relation_x0": predicted_relation,
            "site_contact_logits": torch.zeros(1, 4, HAND_SITES),
        }
        loss_module = RelationMotionClosureLoss()
        terms = loss_module(
            prediction,
            clean_relation,
            predicted_state,
            identity_6d(1, 4, 30).reshape(1, 4, HAND_DIM),
            target_state,
            identity_6d(1, 4, 30).reshape(1, 4, HAND_DIM),
            torch.zeros(1, 16),
            ["male"],
            object_points,
            object_normals,
            torch.ones(1, 4, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, 4, 4, dtype=torch.bool),
            torch.ones(1, 4, 4),
            predicted_sites=predicted_sites,
            target_sites=target_sites,
        )
        self.assertGreater(float(terms["contact_gap"]), 0.0)
        self.assertGreater(float(terms["tangent_slip"]), 0.0)
        self.assertGreater(float(terms["contact_stick"]), 0.0)
        self.assertGreater(
            float(terms["contact_topology_positive_weight"]), 1.0
        )
        self.assertGreater(
            float(terms["contact_topology_positive_fraction"]), 0.0
        )
        terms["relation_motion_loss"].backward()
        self.assertGreater(float(predicted_sites.grad.abs().sum()), 0.0)
        self.assertGreater(float(predicted_relation.grad.abs().sum()), 0.0)

    @unittest.skipUnless(HAS_LICENSED_BODY_ASSETS, "requires licensed SMPL-X assets")
    def test_invalid_contact_annotations_do_not_become_negatives(self):
        state = make_state(batch=1, frames=2)
        points = torch.zeros(1, 8, 3)
        normals = torch.zeros_like(points)
        normals[..., 2] = 1.0
        sites = torch.zeros(1, 2, HAND_SITES, 3)
        clean_relation = dense_relation_field(sites, state, points, normals)
        prediction = {
            "pred_relation_x0": clean_relation.clone(),
            "site_contact_logits": torch.full((1, 2, HAND_SITES), 10.0),
        }
        terms = RelationMotionClosureLoss()(
            prediction,
            clean_relation,
            state,
            identity_6d(1, 2, 30).reshape(1, 2, HAND_DIM),
            state,
            identity_6d(1, 2, 30).reshape(1, 2, HAND_DIM),
            torch.zeros(1, 16),
            ["male"],
            points,
            normals,
            torch.ones(1, 2, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, 2, 4, dtype=torch.bool),
            torch.ones(1, 2, 4),
            predicted_sites=sites,
            target_sites=sites,
        )
        self.assertEqual(float(terms["contact_topology"]), 0.0)
        self.assertEqual(float(terms["contact_topology_precision"]), 0.0)
        self.assertEqual(float(terms["contact_topology_recall"]), 0.0)
        self.assertEqual(float(terms["contact_topology_f1"]), 0.0)

    def test_long_noise_is_global_and_deterministic(self):
        first = _noise("sample", 24, torch.device("cpu"), torch.float32, 8)
        second = _noise("sample", 24, torch.device("cpu"), torch.float32, 8)
        for name in (*MODALITIES, "relation"):
            torch.testing.assert_close(first[name], second[name])
            window_zero = first[name][:, :16]
            window_one = first[name][:, 7:23]
            torch.testing.assert_close(
                window_zero[:, 7:16],
                window_one[:, :9],
            )
        self.assertEqual(float(first["root"].abs().max()), 0.0)
        self.assertEqual(float(first["lower"].abs().max()), 0.0)

    def test_contact_estimation_has_hysteresis(self):
        state = make_state(batch=1, frames=6)[0]
        state[:, 18:99] = 0.0
        state[:, 9] = torch.tensor([0.0, 0.30, 0.40, 0.45, 0.40, 0.35])
        contact, distance = _estimate_stage1_contacts(
            state,
            torch.zeros(1, 3),
        )
        expected = torch.tensor([1, 1, 1, 0, 0, 1], dtype=state.dtype)
        torch.testing.assert_close(contact[:, 0], expected)
        torch.testing.assert_close(contact[:, 1], expected)
        torch.testing.assert_close(distance[:, 0], state[:, 9].abs())


if __name__ == "__main__":
    unittest.main()
