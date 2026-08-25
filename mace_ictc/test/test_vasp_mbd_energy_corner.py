from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from ase.io import read


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_run(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "INCAR").write_text("""PREC = Accurate
ENCUT = 400
EDIFF = 1e-6
ISMEAR = 0
SIGMA = 0.1
IVDW = 202
NSW = 0
IBRION = -1
LREAL = .FALSE.
VDW_SR = 0.83
LSCSGRAD = .FALSE.
LVDWEXPANSION = .TRUE.
ITIM = -1
""")
    (source / "KPOINTS").write_text("Graphene\n0\nGamma\n4 4 1\n0 0 0\n")
    (source / "POTCAR").write_text("PAW_PBE C 08Apr2002\n ENMAX = 400.000 eV\n")
    (source / "POSCAR").write_text("""graphene
1.0
9.86 0.0 0.0
-4.93 8.538972 0.0
0.0 0.0 34.5
C
4
Cartesian
0.0 0.0 15.0
1.2325 0.711584 15.0
0.821667 1.423162 19.5
2.054167 2.134746 19.5
""")
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    atoms = read(source / "POSCAR")
    metadata = {
        "schema": "mace-ictc-vasp-mbd-energy-input-v1",
        "name": "graphene-v030",
        "label_kind": "mbd_energy_component",
        "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
        "reference_backend": "VASP k-space MBD@rsSCS",
        "boundary_condition": "periodic-3d",
        "expected_vasp_version": "6.4.1",
        "periodic_geometry_sha256": periodic_geometry_sha256(
            atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
        ),
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "lreal": False,
        "num_atoms": len(atoms),
        "input_sha256": {
            name: _sha256(source / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
    }
    (source / "RUN.json").write_text(json.dumps(metadata))
    return source


def _incar_values(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip().strip(".").upper()
    return values


def test_prepare_corner_series_builds_selected_and_reference_pairs(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_corner.py")
    output = tmp_path / "prepared"

    prepared = module.prepare_corner_series(
        _source_run(tmp_path),
        output,
        corners_A=[3.0, 3.35, 10.0],
        source_commit="a" * 40,
    )

    assert len(prepared["tasks"]) == 6
    assert prepared["corners_A"] == [3.0, 3.35, 10.0]
    for task in prepared["tasks"]:
        run = Path(task["run_dir"])
        atoms = read(run / "POSCAR")
        meta = json.loads((run / "RUN.json").read_text())
        values = _incar_values(run / "INCAR")
        assert len(atoms) == 64
        assert np.ptp(atoms.positions[:, 2]) == pytest.approx(task["interlayer_distance_A"], abs=1e-9)
        assert atoms.cell.array[2, 2] - np.ptp(atoms.positions[:, 2]) == pytest.approx(task["vacuum_gap_A"], abs=1e-9)
        assert meta["scope"] == "energy-only-corner-joint-convergence"
        assert meta["corner_profile"] == task["profile"]
        assert meta["interlayer_distance_A"] == pytest.approx(task["interlayer_distance_A"])
        assert meta["num_atoms"] == 64
        if task["profile"] == "selected":
            assert task["kmesh"] == [4, 4, 1]
            assert float(values["SIGMA"]) == pytest.approx(0.1)
            assert float(values["ENCUT"]) == pytest.approx(400.0)
            assert float(values["EDIFF"]) == pytest.approx(1e-6)
            assert task["vacuum_gap_A"] == pytest.approx(30.0)
        else:
            assert task["kmesh"] == [5, 5, 1]
            assert float(values["SIGMA"]) == pytest.approx(0.03)
            assert float(values["ENCUT"]) == pytest.approx(520.0)
            assert float(values["EDIFF"]) == pytest.approx(1e-7)
            assert task["vacuum_gap_A"] == pytest.approx(40.0)


def test_prepare_corner_series_refuses_wrong_corner_contract(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_corner.py")
    with pytest.raises(ValueError, match="exactly 3.0,3.35,10.0"):
        module.prepare_corner_series(
            _source_run(tmp_path),
            tmp_path / "prepared",
            corners_A=[3.0, 10.0],
            source_commit="a" * 40,
        )


def _record(distance_A: float, profile: str, energy_eV: float) -> dict:
    prep = _script_module("prepare_vasp_mbd_energy_corner.py")
    vacuum = 30.0 if profile == "selected" else 40.0
    atoms = prep.build_ideal_ab_supercell(
        repeat=4,
        lattice_A=2.465,
        interlayer_distance_A=distance_A,
        vacuum_gap_A=vacuum,
    )
    selected = profile == "selected"
    return {
        "valid": True,
        "kmesh": [4, 4, 1] if selected else [5, 5, 1],
        "ismear": 0,
        "sigma_eV": 0.10 if selected else 0.03,
        "encut_eV": 400.0 if selected else 520.0,
        "ediff_eV": 1.0e-6 if selected else 1.0e-7,
        "lreal": False,
        "num_atoms": 64,
        "atomic_numbers": atoms.numbers.tolist(),
        "positions_A": atoms.positions.tolist(),
        "cell_A": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
        "periodic_geometry_sha256": f"{round(distance_A * 100):04d}{1 if selected else 2:060d}",
        "mbd_energy_eV": energy_eV,
        "force_label_available": False,
        "stress_label_available": False,
    }


def test_corner_gate_compares_selected_to_joint_reference():
    module = _script_module("evaluate_vasp_mbd_energy_corner.py")
    records = []
    for distance, ref_energy, delta in [
        (3.0, -8.0, 0.0064),
        (3.35, -7.0, 0.0040),
        (10.0, -0.5, 0.0020),
    ]:
        records.extend([
            _record(distance, "selected", ref_energy + delta),
            _record(distance, "reference", ref_energy),
        ])

    result = module.evaluate_corner_pairs(records, expected_corners_A=[3.0, 3.35, 10.0])

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert len(result["corners"]) == 3
    assert all(row["within_tolerance"] for row in result["corners"])


def test_corner_gate_fails_closed_on_geometry_mismatch():
    module = _script_module("evaluate_vasp_mbd_energy_corner.py")
    records = []
    for distance in [3.0, 3.35, 10.0]:
        records.extend([
            _record(distance, "selected", -1.0),
            _record(distance, "reference", -1.0),
        ])
    records[0]["positions_A"][0][0] += 0.1

    result = module.evaluate_corner_pairs(records, expected_corners_A=[3.0, 3.35, 10.0])

    assert result["artifact_valid"] is False
    assert result["pass"] is False
