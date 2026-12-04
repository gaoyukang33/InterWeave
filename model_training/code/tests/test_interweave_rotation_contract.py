import numpy as np
from scipy.spatial.transform import Rotation

from datasets.interweave_coarse_stage_adapter import (
    COARSE_STAGE_LEGACY_ROTATION_FRAME,
    _matrix_to_rotation_6d,
    _rotation_6d_to_matrix,
    legacy_heading_recanonicalization,
    to_coarse_stage_legacy_rotation_contract,
)


def test_legacy_rotation_contract_matches_fixed_right_basis_change():
    rotations = Rotation.from_euler(
        "xyz",
        [[0.0, 0.0, 0.0], [0.3, -0.2, 0.7], [-0.6, 0.1, -1.2]],
    ).as_matrix().astype(np.float32)
    rotation_6d = _matrix_to_rotation_6d(rotations)

    converted = to_coarse_stage_legacy_rotation_contract(rotation_6d)
    converted_matrices = _rotation_6d_to_matrix(converted)

    np.testing.assert_allclose(
        converted_matrices,
        rotations @ COARSE_STAGE_LEGACY_ROTATION_FRAME,
        atol=2e-6,
        rtol=0.0,
    )


def test_legacy_rotation_and_offset_conversion_preserves_fk_geometry():
    parents = np.asarray([-1, 0, 0, 1], dtype=np.int64)
    rotations = Rotation.from_euler(
        "xyz",
        [
            [0.1, 0.2, -0.3],
            [0.4, -0.2, 0.1],
            [-0.1, 0.5, 0.2],
            [0.3, 0.1, -0.4],
        ],
    ).as_matrix().astype(np.float32)
    offsets = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.2, -0.1], [-0.2, 0.1, 0.3], [0.3, -0.1, 0.2]],
        dtype=np.float32,
    )

    converted_6d, converted_offsets = to_coarse_stage_legacy_rotation_contract(
        _matrix_to_rotation_6d(rotations), offsets
    )
    converted_rotations = _rotation_6d_to_matrix(converted_6d)

    for joint in range(1, len(parents)):
        parent = parents[joint]
        native_delta = rotations[parent] @ offsets[joint]
        converted_delta = converted_rotations[parent] @ converted_offsets[joint]
        np.testing.assert_allclose(converted_delta, native_delta, atol=2e-6, rtol=0.0)


def test_native_up_axis_maps_to_legacy_coarse_stage_axis():
    identity_6d = _matrix_to_rotation_6d(np.eye(3, dtype=np.float32))
    converted = _rotation_6d_to_matrix(
        to_coarse_stage_legacy_rotation_contract(identity_6d)
    )

    # Native local +Y is the vertical axis.  In the historical CoarseStage state,
    # the equivalent vertical direction is carried by local -Z.
    np.testing.assert_allclose(converted[:, 2], [0.0, -1.0, 0.0], atol=1e-7)


def test_residual_recanonicalization_matches_legacy_first_ordering():
    """Guard the reader/adapter operation order that caused flying bodies."""
    world_angles = np.asarray(
        [
            [[0.15, -0.10, 2.20], [0.4, 0.2, -0.3]],
            [[-0.20, 0.25, 2.35], [-0.1, 0.5, 0.7]],
            [[0.30, -0.35, 2.05], [0.6, -0.2, 0.1]],
        ],
        dtype=np.float32,
    )
    world = Rotation.from_euler(
        "zxy", world_angles.reshape(-1, 3)
    ).as_matrix().reshape(3, 2, 3, 3).astype(np.float32)

    # Exact historical CoarseStage order: fixed basis first, legacy yaw second.
    legacy_world = world @ COARSE_STAGE_LEGACY_ROTATION_FRAME
    legacy_yaw = Rotation.from_matrix(legacy_world[0, 0]).as_euler("zxy")[2]
    legacy_shift = Rotation.from_euler(
        "zxy", [0.0, 0.0, -legacy_yaw]
    ).as_matrix().astype(np.float32)
    expected = legacy_shift[None, None] @ legacy_world

    # Unified reader order followed by the adapter's residual correction.
    native_yaw = Rotation.from_matrix(world[0, 0]).as_euler("zxy")[2]
    native_shift = Rotation.from_euler(
        "zxy", [0.0, 0.0, -native_yaw]
    ).as_matrix().astype(np.float32)
    native_canonical = native_shift[None, None] @ world
    converted = to_coarse_stage_legacy_rotation_contract(
        _matrix_to_rotation_6d(native_canonical)
    )
    residual_shift, corrected_6d = legacy_heading_recanonicalization(converted)
    corrected = _rotation_6d_to_matrix(corrected_6d)

    np.testing.assert_allclose(corrected, expected, atol=3e-6, rtol=0.0)
    corrected_root_yaw = Rotation.from_matrix(corrected[0, 0]).as_euler("zxy")[2]
    np.testing.assert_allclose(corrected_root_yaw, 0.0, atol=2e-6, rtol=0.0)

    # The same residual yaw must preserve canonical-to-world point roundtrip.
    points = np.asarray([[0.2, 0.8, -0.4], [-0.5, 1.1, 0.7]], dtype=np.float32)
    origin = np.asarray([1.2, 0.0, -2.3], dtype=np.float32)
    old_world = points @ native_shift + origin
    corrected_points = points @ residual_shift.T
    corrected_mat_rotation = native_shift.T @ residual_shift.T
    new_world = corrected_points @ corrected_mat_rotation.T + origin
    np.testing.assert_allclose(new_world, old_world, atol=2e-6, rtol=0.0)
