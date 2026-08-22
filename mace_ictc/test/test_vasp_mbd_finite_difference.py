from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from ase import Atoms
import pytest


def _module():
    path = Path(__file__).parents[2] / "scripts" / "vasp_mbd_finite_difference.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_interlayer_displacement_changes_only_relative_layer_height():
    module = _module()
    positions = np.zeros((64, 3), dtype=float)
    positions[:32, 2] = np.linspace(0.05, 0.09, 32)
    positions[32:, 2] = np.linspace(4.55, 4.59, 32)
    atoms = Atoms("C64", positions=positions, cell=[10.0, 10.0, 30.0], pbc=True)

    displaced, metadata = module.displace_interlayer_distance(atoms, 0.01)

    lower = positions[:, 2] <= np.median(positions[:, 2])
    upper = ~lower
    np.testing.assert_allclose(displaced.cell.array, atoms.cell.array)
    np.testing.assert_allclose(displaced.positions[:, :2], positions[:, :2])
    np.testing.assert_allclose(displaced.positions[lower, 2], positions[lower, 2] - 0.005)
    np.testing.assert_allclose(displaced.positions[upper, 2], positions[upper, 2] + 0.005)
    assert metadata["atoms_per_layer"] == 32
    assert metadata["center_shift_A"] == 0.0
    assert metadata["distance_change_A"] == 0.01


def test_finite_difference_force_uses_total_layer_force_not_per_atom_mean():
    module = _module()
    minus = {"valid": True, "delta_energy_eV": -0.02, "atomic_numbers": [6] * 64}
    center = {
        "valid": True,
        "delta_energy_eV": 0.0,
        "atomic_numbers": [6] * 64,
        "normal_antisymmetric_delta_fz_eV_A": -0.0625,
    }
    plus = {"valid": True, "delta_energy_eV": 0.02, "atomic_numbers": [6] * 64}

    report = module.evaluate_finite_difference(
        minus, center, plus, step_A=0.01, maximum_relative_error=0.02
    )

    assert report["finite_difference_force_eV_A"] == -2.0
    assert report["center_layer_force_eV_A"] == -2.0
    assert report["atoms_per_layer"] == 32
    assert report["relative_error"] == 0.0
    assert report["pass"] is True


def test_finite_difference_gate_fails_above_two_percent():
    module = _module()
    minus = {"valid": True, "delta_energy_eV": -0.02, "atomic_numbers": [6] * 64}
    center = {
        "valid": True,
        "delta_energy_eV": 0.0,
        "atomic_numbers": [6] * 64,
        "normal_antisymmetric_delta_fz_eV_A": -0.05,
    }
    plus = {"valid": True, "delta_energy_eV": 0.02, "atomic_numbers": [6] * 64}

    report = module.evaluate_finite_difference(
        minus, center, plus, step_A=0.01, maximum_relative_error=0.02
    )

    assert report["relative_error"] == pytest.approx(0.2)
    assert report["pass"] is False
