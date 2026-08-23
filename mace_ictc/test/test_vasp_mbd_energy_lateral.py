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
    (source / "KPOINTS").write_text(
        "Graphene Gamma-centered 4x4x1\n0\nGamma\n4 4 1\n0 0 0\n"
    )
    (source / "POTCAR").write_text("""PAW_PBE C 08Apr2002
   ENMAX  =  400.000; ENMIN  =  300.000 eV
""")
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


def test_prepare_lateral_series_builds_exact_tiled_ab_cells(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_lateral.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"

    prepared = module.prepare_lateral_series(
        source,
        output,
        repeats=[1, 2, 4],
        primitive_lattice_A=2.465,
        interlayer_distance_A=4.5,
        vacuum_gap_A=30.0,
        source_commit="a" * 40,
    )

    assert prepared["expected_repeats"] == [1, 2, 4]
    assert prepared["kmesh_by_repeat"] == {"1": [16, 16, 1], "2": [8, 8, 1], "4": [4, 4, 1]}
    assert prepared["num_atoms_by_repeat"] == {"1": 4, "2": 16, "4": 64}
    primitive = read(Path(prepared["tasks"][0]["run_dir"]) / "POSCAR")
    for task, repeat, count, kmesh in zip(
        prepared["tasks"], [1, 2, 4], [4, 16, 64], [[16, 16, 1], [8, 8, 1], [4, 4, 1]]
    ):
        run = Path(task["run_dir"])
        atoms = read(run / "POSCAR")
        assert len(atoms) == count
        assert task["repeat"] == repeat
        assert task["kmesh"] == kmesh
        assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, 34.5], abs=1.0e-9)
        assert float(atoms.positions[:, 2].max() - atoms.positions[:, 2].min()) == pytest.approx(4.5)
        assert (run / "INCAR").read_bytes() == (source / "INCAR").read_bytes()
        assert (run / "POTCAR").read_bytes() == (source / "POTCAR").read_bytes()
        lines = (run / "KPOINTS").read_text().splitlines()
        assert [int(value) for value in lines[3].split()] == kmesh
        metadata = json.loads((run / "RUN.json").read_text())
        assert metadata["scope"] == "energy-only-lateral-size-convergence"
        assert metadata["num_atoms"] == count
        assert metadata["lateral_repeat"] == repeat
        assert metadata["kmesh"] == kmesh
        assert metadata["vacuum_gap_A"] == pytest.approx(30.0)
        assert metadata["ideal_ab_tiling"] is True
        expected = primitive.repeat((repeat, repeat, 1))
        assert atoms.numbers.tolist() == expected.numbers.tolist()
        assert atoms.positions == pytest.approx(expected.positions, abs=1.0e-8)
        assert atoms.cell.array == pytest.approx(expected.cell.array, abs=1.0e-8)


def test_prepare_lateral_series_refuses_wrong_contract(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_lateral.py")
    source = _source_run(tmp_path)

    with pytest.raises(ValueError, match="exactly 1,2,4"):
        module.prepare_lateral_series(
            source,
            tmp_path / "prepared",
            repeats=[1, 4],
            primitive_lattice_A=2.465,
            interlayer_distance_A=4.5,
            vacuum_gap_A=30.0,
            source_commit="a" * 40,
        )


def _record(repeat: int, energy_eV: float) -> dict:
    a = 2.465
    a1 = np.asarray([a, 0.0, 0.0])
    a2 = np.asarray([-0.5 * a, np.sqrt(3.0) * 0.5 * a, 0.0])
    basis_b = (a1 + 2.0 * a2) / 3.0
    shift = basis_b
    basis = np.asarray(
        [
            [0.0, 0.0, 15.0],
            [basis_b[0], basis_b[1], 15.0],
            [shift[0], shift[1], 19.5],
            [shift[0] + basis_b[0] - a2[0], shift[1] + basis_b[1] - a2[1], 19.5],
        ]
    )
    positions = []
    for i in range(repeat):
        for j in range(repeat):
            positions.extend((basis + i * a1 + j * a2).tolist())
    count = 4 * repeat * repeat
    return {
        "valid": True,
        "kmesh": [16 // repeat, 16 // repeat, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "lreal": False,
        "num_atoms": count,
        "atomic_numbers": [6] * count,
        "positions_A": positions,
        "cell_A": [(repeat * a1).tolist(), (repeat * a2).tolist(), [0.0, 0.0, 34.5]],
        "pbc": [True, True, True],
        "periodic_geometry_sha256": f"{repeat:064x}",
        "mbd_energy_eV": energy_eV,
        "force_label_available": False,
        "stress_label_available": False,
    }


def test_lateral_convergence_selects_smallest_stable_tail():
    module = _script_module("evaluate_vasp_mbd_energy_lateral.py")
    records = [
        _record(1, -0.3988),
        _record(2, -1.5984),
        _record(4, -6.4000),
    ]

    result = module.select_converged_lateral_size(records, expected_repeats=[1, 2, 4])

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["selected_repeat"] == 2
    assert result["effective_tolerance_eV_per_atom"] == pytest.approx(2.0e-4)


def test_lateral_convergence_fails_closed_on_non_tiled_geometry():
    module = _script_module("evaluate_vasp_mbd_energy_lateral.py")
    records = [_record(1, -0.4), _record(2, -1.6), _record(4, -6.4)]
    records[1]["positions_A"][0][0] += 0.1

    result = module.select_converged_lateral_size(records, expected_repeats=[1, 2, 4])

    assert result["artifact_valid"] is False
    assert result["pass"] is False
    assert result["selected_repeat"] is None
