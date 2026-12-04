from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from datasets.interweave_coarse_stage_adapter import InterWeaveCoarseStageAdapter


def _adapter(tmp_path: Path, rotations: np.ndarray):
    relative = "sequences/omomo_occ/example.npz"
    sequence_path = tmp_path / relative
    sequence_path.parent.mkdir(parents=True)
    np.savez(sequence_path, object_rotmat=rotations.astype(np.float32))
    adapter = object.__new__(InterWeaveCoarseStageAdapter)
    adapter.root = tmp_path
    adapter.seed = 17
    adapter.unified = SimpleNamespace(
        epoch=3,
        windows=[
            {
                "sequence_path": relative,
                "sequence_id": "example",
                "start": 1,
                "end": 7,
                "step": 2,
            }
        ],
    )
    adapter._sequence_bps_entries = {
        relative: {"offset": 0, "length": len(rotations)}
    }
    adapter._sequence_bps_data = np.arange(
        len(rotations) * 1024 * 3, dtype=np.float32
    ).reshape(len(rotations), 1024, 3)
    return adapter


def test_random_bps_reference_is_deterministic_and_full_sequence(tmp_path):
    rotations = Rotation.from_euler(
        "y", np.linspace(0.0, 0.7, 8)
    ).as_matrix().astype(np.float32)
    adapter = _adapter(tmp_path, rotations)
    first = adapter._bps_reference_frame(0, "example", len(rotations))
    second = adapter._bps_reference_frame(0, "example", len(rotations))
    assert first == second
    assert 0 <= first < len(rotations)
    # The candidate range is the complete eight-frame source, not the sampled
    # window indices [1,3,5]. Verify this directly over several epochs.
    selected = set()
    for epoch in range(32):
        adapter.unified.epoch = epoch
        selected.add(adapter._bps_reference_frame(0, "example", len(rotations)))
    assert selected - {1, 3, 5}


def test_replacement_draws_receive_independent_deterministic_references(tmp_path):
    rotations = np.repeat(np.eye(3, dtype=np.float32)[None], 97, axis=0)
    adapter = _adapter(tmp_path, rotations)
    first_pass = [
        adapter._bps_reference_frame(0, "example", len(rotations), draw_id=draw)
        for draw in range(16)
    ]
    second_pass = [
        adapter._bps_reference_frame(0, "example", len(rotations), draw_id=draw)
        for draw in range(16)
    ]
    assert first_pass == second_pass
    assert len(set(first_pass)) > 1


def test_bps_and_object_rotation_share_the_same_reference(tmp_path):
    rotations = Rotation.from_euler(
        "y", np.linspace(0.0, 0.7, 8)
    ).as_matrix().astype(np.float32)
    adapter = _adapter(tmp_path, rotations)
    reference_frame = adapter._bps_reference_frame(0, "example", len(rotations))
    sample = {"is_object": np.bool_(True)}
    adapter._apply_random_bps_reference(sample, 0)
    expected_reference = rotations[reference_frame]
    np.testing.assert_array_equal(
        sample["obj_bps_data"][0], adapter._sequence_bps_data[reference_frame]
    )
    np.testing.assert_allclose(sample["obj_rot_mat_ref"], expected_reference)
    np.testing.assert_allclose(
        sample["object_rot_mat"],
        rotations[1:7:2] @ expected_reference.T,
        atol=1e-6,
    )
    assert int(sample["bps_reference_frame"]) == reference_frame


def test_non_object_sample_keeps_zero_reference_marker(tmp_path):
    rotations = np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0)
    adapter = _adapter(tmp_path, rotations)
    sample = {"is_object": np.bool_(False)}
    adapter._apply_random_bps_reference(sample, 0)
    assert int(sample["bps_reference_frame"]) == -1
