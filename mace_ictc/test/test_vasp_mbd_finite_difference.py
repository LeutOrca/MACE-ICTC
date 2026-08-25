from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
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


def test_prepared_pair_hashes_the_serialized_poscar_geometry(tmp_path):
    module = _module()
    base_pair_dir = tmp_path / "base" / "runs" / "graphene" / "k01"
    atoms = Atoms(
        "C4",
        positions=[
            [0.123456789012345, 0.234567890123456, 10.123456789012345],
            [2.123456789012345, 2.234567890123456, 10.223456789012345],
            [0.623456789012345, 0.734567890123456, 14.623456789012345],
            [2.623456789012345, 2.734567890123456, 14.723456789012345],
        ],
        cell=[[9.86, 0.0, 0.0], [-4.93, 8.538048943, 0.0], [0.0, 0.0, 25.0]],
        pbc=True,
    )
    for method in module.METHODS:
        run_dir = base_pair_dir / method
        run_dir.mkdir(parents=True)
        write(
            run_dir / "POSCAR",
            atoms,
            format="vasp",
            direct=True,
            sort=False,
            vasp5=True,
        )
        (run_dir / "INCAR").write_text("PREC = Accurate\n")
        (run_dir / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
        (run_dir / "POTCAR").write_text("synthetic test fixture\n")

    record, _ = module._prepare_case(
        base_pair_dir,
        tmp_path / "prepared",
        {"name": "graphene", "kmesh": [1, 1, 1]},
        distance_change_A=-0.01,
        label="dm0.01",
        pair_index=1,
    )
    serialized_poscar = (
        tmp_path / "prepared" / "runs" / "graphene_dm0.01" / "k01" / "pbe" / "POSCAR"
    )
    serialized = read(serialized_poscar)
    serialized_hash = module.periodic_geometry_sha256(
        serialized.positions,
        serialized.numbers,
        serialized.cell.array,
        serialized.pbc,
    )
    pair_record = json.loads((serialized_poscar.parent / "PAIR.json").read_text())

    assert record["periodic_geometry_sha256"] == serialized_hash
    assert pair_record["periodic_geometry_sha256"] == serialized_hash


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
