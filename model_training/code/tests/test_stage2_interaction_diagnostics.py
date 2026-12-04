import importlib.util
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).parents[1] / "tools" / "diagnose_stage2_interaction.py"
SPEC = importlib.util.spec_from_file_location("stage2_interaction_diagnostics", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_persistent_contact_anchor_and_context():
    relative = torch.zeros(1, 8, 2, 3)
    relative[0, 2:5, 0, 0] = torch.tensor([0.10, 0.20, 0.30])
    contact = torch.zeros(1, 8, 2, dtype=torch.bool)
    contact[0, 2:5, 0] = True
    valid = torch.ones(1, 8, dtype=torch.bool)

    anchor, contact_mask, support = MODULE.persistent_contact_anchors(
        relative, contact, valid, context_frames=1
    )

    assert torch.equal(contact_mask, contact)
    assert support[0, 1:6, 0].all()
    assert not support[0, 0, 0]
    assert not support[0, 6, 0]
    assert torch.allclose(anchor[0, 1:6, 0, 0], torch.full((5,), 0.20))


def test_binary_auc_is_one_for_perfect_ranking():
    scores = torch.tensor([0.1, 0.9, 0.2, 0.8])
    targets = torch.tensor([0, 1, 0, 1])
    assert MODULE.binary_auc(scores, targets) == 1.0


def test_binary_auc_ties_are_half_and_permutation_invariant():
    scores = torch.ones(6)
    targets = torch.tensor([0, 1, 0, 1, 0, 1])
    permuted = torch.tensor([5, 0, 3, 2, 1, 4])
    assert MODULE.binary_auc(scores, targets) == 0.5
    assert MODULE.binary_auc(scores[permuted], targets[permuted]) == 0.5


def test_masked_contact_macro_auc_handles_per_hand_priors():
    scores = torch.tensor([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    targets = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]])
    mask = torch.ones_like(targets, dtype=torch.bool)
    metrics = MODULE.masked_binary_metrics(
        scores, targets, mask, scores_are_logits=False
    )
    assert metrics["contact_auroc_macro"] == 0.5


def test_regression_vector_error_uses_hand_mask():
    target = torch.zeros(2, 6)
    prediction = torch.zeros_like(target)
    prediction[0, :3] = 1.0
    mask = torch.tensor([[True, False], [False, False]])
    error = MODULE.regression_vector_error(prediction, target, mask)
    assert abs(error - 3.0 ** 0.5) < 1e-6
