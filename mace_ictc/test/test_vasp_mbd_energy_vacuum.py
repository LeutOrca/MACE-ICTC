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
NELM = 200
ISMEAR = 0
SIGMA = 0.1
IVDW = 202
NSW = 0
IBRION = -1
ISIF = 2
LREAL = .FALSE.
VDW_SR = 0.83
LSCSGRAD = .FALSE.
LVDWEXPANSION = .TRUE.
ITIM = -1
""")
    (source / "KPOINTS").write_text(
        "Graphene Gamma-centered 4x4x1\n0\nGamma\n4 4 1\n0 0 0\n"
    )
    (source / "POTCAR").write_text("""PAW_PBE C 08Apr2002
   ENMAX  =  400.000; ENMIN  =  300.000 eV
""")
    (source / "POSCAR").write_text("""graphene
1.0
2.0 0.0 0.0
1.0 1.8 0.0
0.0 0.0 20.0
C
2
Cartesian
0.0 0.0 8.0
1.0 1.0 12.0
""")
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    atoms = read(source / "POSCAR")
    metadata = {
        "schema": "mace-ictc-vasp-mbd-energy-input-v1",
        "name": "tiny-graphene-d6",
        "scope": "energy-only-ediff-convergence",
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
        "num_atoms": 2,
        "input_sha256": {
            name: _sha256(source / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
    }
    (source / "RUN.json").write_text(json.dumps(metadata))
    return source


def test_prepare_vacuum_series_changes_only_c_and_fractional_z(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_vacuum.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"

    prepared = module.prepare_vacuum_series(
        source,
        output,
        vacuum_gaps_A=[15.0, 20.0, 25.0, 30.0, 40.0],
        source_commit="a" * 40,
    )

    assert prepared["source_slab_extent_A"] == pytest.approx(4.0)
    source_atoms = read(source / "POSCAR")
    expected_heights = [19.0, 24.0, 29.0, 34.0, 44.0]
    for task, expected_height in zip(prepared["tasks"], expected_heights):
        run = Path(task["run_dir"])
        atoms = read(run / "POSCAR")
        assert np.array_equal(atoms.numbers, source_atoms.numbers)
        assert atoms.positions == pytest.approx(source_atoms.positions, abs=1.0e-9)
        assert atoms.cell.array[:2] == pytest.approx(source_atoms.cell.array[:2], abs=1.0e-12)
        assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, expected_height])
        assert task["cell_height_A"] == pytest.approx(expected_height)
        assert task["vacuum_gap_A"] == pytest.approx(expected_height - 4.0)
        for name in ("INCAR", "KPOINTS", "POTCAR"):
            assert (run / name).read_bytes() == (source / name).read_bytes()
        metadata = json.loads((run / "RUN.json").read_text())
        assert metadata["scope"] == "energy-only-vacuum-convergence"
        assert metadata["kmesh"] == [4, 4, 1]
        assert metadata["encut_eV"] == pytest.approx(400.0)
        assert metadata["ediff_eV"] == pytest.approx(1.0e-6)
        assert metadata["lreal"] is False


def test_prepare_vacuum_series_refuses_wrong_contract(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_vacuum.py")
    source = _source_run(tmp_path)

    with pytest.raises(ValueError, match="exactly 15,20,25,30,40"):
        module.prepare_vacuum_series(
            source,
            tmp_path / "prepared",
            vacuum_gaps_A=[20.0, 30.0, 40.0],
            source_commit="a" * 40,
        )


def _record(vacuum_A: float, energy_eV: float) -> dict:
    slab_extent_A = 4.0
    return {
        "valid": True,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "lreal": False,
        "num_atoms": 64,
        "atomic_numbers": [6] * 64,
        "positions_A": [[float(index), 0.0, 0.0 if index < 32 else slab_extent_A] for index in range(64)],
        "cell_A": [[100.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, vacuum_A + slab_extent_A]],
        "pbc": [True, True, True],
        "periodic_geometry_sha256": f"{round(vacuum_A):064x}",
        "mbd_energy_eV": energy_eV,
        "force_label_available": False,
        "stress_label_available": False,
    }


def test_vacuum_convergence_selects_smallest_stable_tail():
    module = _script_module("evaluate_vasp_mbd_energy_vacuum.py")
    records = [
        _record(15.0, -6.4400),
        _record(20.0, -6.4064),
        _record(25.0, -6.4032),
        _record(30.0, -6.4010),
        _record(40.0, -6.4000),
    ]

    result = module.select_converged_vacuum(
        records, expected_vacuum_gaps_A=[15.0, 20.0, 25.0, 30.0, 40.0]
    )

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["selected_vacuum_gap_A"] == pytest.approx(20.0)
    assert result["effective_tolerance_eV_per_atom"] == pytest.approx(2.0e-4)


def test_vacuum_convergence_fails_closed_on_changed_slab_positions():
    module = _script_module("evaluate_vasp_mbd_energy_vacuum.py")
    records = [_record(value, -6.4) for value in [15.0, 20.0, 25.0, 30.0, 40.0]]
    records[2]["positions_A"][0][2] = 0.1

    result = module.select_converged_vacuum(
        records, expected_vacuum_gaps_A=[15.0, 20.0, 25.0, 30.0, 40.0]
    )

    assert result["artifact_valid"] is False
    assert result["pass"] is False
    assert result["selected_vacuum_gap_A"] is None
