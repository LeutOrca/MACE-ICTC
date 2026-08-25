from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _module():
    path = Path(__file__).parents[2] / "scripts" / "select_md22_frames_v2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frame_descriptor_is_translation_and_rotation_invariant():
    module = _module()
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
    )
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    original = module.frame_descriptor(positions, energy_kcal_mol=-8.0, histogram_bins=8)
    transformed = module.frame_descriptor(
        positions @ rotation.T + [7.0, -3.0, 2.0],
        energy_kcal_mol=-8.0,
        histogram_bins=8,
    )

    np.testing.assert_allclose(original, transformed, atol=1.0e-12, rtol=0.0)
    assert original.shape == (12,)
    assert original[0] == pytest.approx(-2.0)
    assert original[4:].sum() == pytest.approx(1.0)


def test_deterministic_fps_is_input_order_independent_and_enforces_gap():
    module = _module()
    frame_indices = np.array([10, 20, 30, 40, 50])
    descriptors = np.array([[0.0], [1.0], [2.0], [8.0], [9.0]])

    selected = module.deterministic_fps(
        descriptors,
        frame_indices,
        count=3,
        system="AT-AT",
        min_frame_gap=15,
        initial_frame=30,
    )
    permutation = np.array([4, 2, 0, 3, 1])
    permuted = module.deterministic_fps(
        descriptors[permutation],
        frame_indices[permutation],
        count=3,
        system="AT-AT",
        min_frame_gap=15,
        initial_frame=30,
    )

    assert selected == permuted
    assert selected[0] == 30
    assert len(selected) == 3
    assert min(abs(left - right) for i, left in enumerate(selected) for right in selected[i + 1 :]) >= 15


def test_continuous_blocks_cover_every_frame_once():
    module = _module()

    blocks = module.continuous_blocks(num_frames=23, num_blocks=5)

    assert blocks[0][0] == 0
    assert blocks[-1][1] == 23
    assert all(left_end == right_start for (_, left_end), (right_start, _) in zip(blocks, blocks[1:]))
    assert sum(end - start for start, end in blocks) == 23


def test_kabsch_rmsd_removes_rigid_translation_and_rotation():
    module = _module()
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [-0.2, 1.4, 0.3], [0.1, -0.4, 1.7]]
    )
    angle = 0.37
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transformed = positions @ rotation.T + [4.0, -2.0, 7.0]

    assert module.kabsch_rmsd(positions, transformed) < 1.0e-12
    displaced = transformed.copy()
    displaced[0, 0] += 0.1
    assert module.kabsch_rmsd(positions, displaced) > 1.0e-3


def test_assign_block_splits_is_disjoint_and_balances_scalar_means():
    module = _module()
    block_ids = np.arange(5)
    # The two extremes should not be placed together in the same small split.
    block_descriptors = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])

    assignment, diagnostics = module.assign_block_splits(
        block_ids,
        block_descriptors,
        system="AT-AT",
        train_blocks=3,
        validation_blocks=1,
        test_blocks=1,
    )

    assert set(assignment) == set(block_ids)
    assert list(assignment.values()).count("train") == 3
    assert list(assignment.values()).count("validation") == 1
    assert list(assignment.values()).count("test") == 1
    assert diagnostics["max_standardized_mean_difference"] <= 2.0


def test_exclusion_mask_removes_numerical_frames_and_neighbour_window():
    module = _module()

    mask = module.production_eligibility_mask(
        np.arange(20), numerical_frames=[5, 15], exclusion_window=2
    )

    assert np.flatnonzero(mask).tolist() == [0, 1, 2, 8, 9, 10, 11, 12, 18, 19]


def test_cross_split_near_duplicate_reports_the_ordered_pair():
    module = _module()
    reference = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    positions = {
        3: reference,
        8: reference + [2.0, 3.0, 4.0],
        11: reference + np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    }
    splits = {3: "train", 8: "validation", 11: "test"}

    result = module.cross_split_min_rmsd(positions, splits)

    assert result["left_frame"] == 3
    assert result["right_frame"] == 8
    assert result["rmsd_A"] < 1.0e-12
