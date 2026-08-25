from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from ase import Atoms


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _thermal_frames(module):
    families = {}
    for temperature, seed in ((100, 10001), (300, 30001), (500, 50001)):
        frames = []
        for index in range(50):
            atoms = module.build_bilayer(repeat=4, stacking="AB", distance_A=3.35)
            atoms.positions[index % len(atoms), 0] += (temperature * 50 + index + 1) * 1.0e-8
            atoms.info.update(
                temperature_target_K=temperature,
                trajectory_seed=seed,
                trajectory_burst_index=index,
                trajectory_burst_seed=seed + index,
                family_id=f"short-range-nvt-bursts-{temperature}K-seed{seed}",
                force_label_available=False,
                stress_label_available=False,
            )
            frames.append(atoms)
        families[temperature] = frames
    return families


def test_production_geometry_matrix_has_exact_frozen_family_counts():
    module = _script_module("prepare_vasp_mbd_graphene_production.py")
    records = module.build_production_geometry_records(_thermal_frames(module))

    assert len(records) == 225
    assert len({row["geometry_hash"] for row in records}) == 225
    assert module.family_counts(records) == {
        "distance_stacking": 27,
        "strain": 4,
        "corrugation": 4,
        "multilayer": 4,
        "size_slide": 6,
        "thermal": 150,
        "ood": 30,
    }
    assert {row["split"] for row in records} == {"train", "validation", "test"}
    assert all(np.all(row["atoms"].numbers == 6) for row in records)
    assert all(row["atoms"].cell.array[2, 2] - np.ptp(row["atoms"].positions[:, 2]) >= 29.999999 for row in records)


def test_commensurate_twist_uses_one_shared_periodic_cell():
    module = _script_module("prepare_vasp_mbd_graphene_production.py")
    atoms, metadata = module.build_commensurate_twist(m=2, n=1, distance_A=3.35)

    assert len(atoms) == 28
    assert atoms.pbc.all()
    assert metadata["commensurate"] is True
    assert metadata["twist_angle_deg"] > 20.0
    assert metadata["num_atoms_per_layer"] == 14


def test_production_matrix_fails_closed_on_incomplete_thermal_family():
    module = _script_module("prepare_vasp_mbd_graphene_production.py")
    families = _thermal_frames(module)
    families[500].pop()

    try:
        module.build_production_geometry_records(families)
    except ValueError as error:
        assert "50 thermal frames" in str(error)
    else:
        raise AssertionError("incomplete thermal family was accepted")
