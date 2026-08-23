from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _TrainingUnitCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": 23.06054783061903,
            "forces": np.full((len(atoms), 3), 23.06054783061903),
        }


def test_unit_wrapper_converts_kcal_mol_outputs_to_ase_ev():
    module = _script_module("generate_graphene_short_trajectories.py")
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]])
    atoms.calc = module.KcalMolToEVCalculator(_TrainingUnitCalculator())

    assert atoms.get_potential_energy() == pytest.approx(1.0)
    assert atoms.get_forces() == pytest.approx(np.ones((2, 3)))


def test_recenter_layers_preserves_internal_corrugation():
    module = _script_module("generate_graphene_short_trajectories.py")
    atoms = Atoms(
        "C4",
        positions=[[0, 0, 0.1], [1, 0, -0.1], [0, 0, 3.6], [1, 0, 3.4]],
        cell=[10, 10, 20],
        pbc=True,
    )
    lower = np.asarray([True, True, False, False])
    upper = ~lower
    lower_internal = atoms.positions[lower, 2] - atoms.positions[lower, 2].mean()
    upper_internal = atoms.positions[upper, 2] - atoms.positions[upper, 2].mean()

    module.recenter_layers(atoms, lower, upper, lower_target_z=8.0, upper_target_z=11.35)

    assert atoms.positions[lower, 2].mean() == pytest.approx(8.0)
    assert atoms.positions[upper, 2].mean() == pytest.approx(11.35)
    assert atoms.positions[lower, 2] - 8.0 == pytest.approx(lower_internal)
    assert atoms.positions[upper, 2] - 11.35 == pytest.approx(upper_internal)


def _frames(temp: int, seed: int, count: int = 50):
    frames = []
    for index in range(count):
        atoms = Atoms(
            "C4",
            positions=[
                [0.0 + index * 1e-5, temp * 1e-7, 8.0],
                [1.42, 0.0, 8.0],
                [0.0, 0.0, 11.35],
                [1.42, 0.0, 11.35],
            ],
            cell=[10.0, 10.0, 33.35],
            pbc=True,
        )
        atoms.info.update(
            temperature_target_K=temp,
            temperature_instantaneous_K=float(temp),
            trajectory_seed=seed,
            trajectory_step=20,
            trajectory_burst_index=index,
            trajectory_burst_seed=seed + index,
            family_id=f"short-range-nvt-bursts-{temp}K-seed{seed}",
            max_abs_force_eV_A=1.0,
            force_label_available=False,
            stress_label_available=False,
        )
        frames.append(atoms)
    return frames


def test_trajectory_gate_requires_three_unique_50_frame_families():
    module = _script_module("evaluate_graphene_short_trajectories.py")
    result = module.audit_trajectory_families(
        {100: _frames(100, 10001), 300: _frames(300, 30001), 500: _frames(500, 50001)},
        expected_num_atoms=4,
    )

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["total_frames"] == 150
    assert result["unique_geometry_count"] == 150
    assert result["sampling_contract"] == "50 independent 20-step NVT bursts"


def test_trajectory_gate_fails_closed_on_duplicate_geometry():
    module = _script_module("evaluate_graphene_short_trajectories.py")
    families = {100: _frames(100, 10001), 300: _frames(300, 30001), 500: _frames(500, 50001)}
    families[300][0].positions[:] = families[100][0].positions

    result = module.audit_trajectory_families(families, expected_num_atoms=4)

    assert result["artifact_valid"] is False
    assert result["pass"] is False
