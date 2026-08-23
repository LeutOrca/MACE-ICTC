from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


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
ENCUT = 500
EDIFF = 1e-7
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
0.0 2.0 0.0
0.0 0.0 20.0
C
2
Cartesian
0.0 0.0 8.0
1.0 1.0 12.0
""")
    from ase.io import read
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    atoms = read(source / "POSCAR")
    metadata = {
        "schema": "mace-ictc-vasp-mbd-energy-input-v1",
        "name": "tiny-graphene-s010",
        "scope": "energy-only-smearing-convergence",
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
        "num_atoms": 2,
        "input_sha256": {
            name: _sha256(source / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
    }
    (source / "RUN.json").write_text(json.dumps(metadata))
    return source


def test_prepare_encut_series_uses_potcar_enmax_factors(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_encut.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"

    prepared = module.prepare_encut_series(
        source,
        output,
        factors=[1.0, 1.2, 1.3],
        source_commit="a" * 40,
    )

    assert prepared["potcar_enmax_eV"] == pytest.approx(400.0)
    assert [task["encut_eV"] for task in prepared["tasks"]] == [400.0, 480.0, 520.0]
    for tag, encut, factor in (
        ("e400", 400.0, 1.0),
        ("e480", 480.0, 1.2),
        ("e520", 520.0, 1.3),
    ):
        run = output / "runs" / tag
        for name in ("POSCAR", "KPOINTS", "POTCAR"):
            assert (run / name).read_bytes() == (source / name).read_bytes()
        changed = [
            (left, right)
            for left, right in zip(
                (source / "INCAR").read_text().splitlines(),
                (run / "INCAR").read_text().splitlines(),
            )
            if left != right
        ]
        assert changed == [("ENCUT = 500", f"ENCUT = {encut:g}")]
        metadata = json.loads((run / "RUN.json").read_text())
        assert metadata["scope"] == "energy-only-encut-convergence"
        assert metadata["kmesh"] == [4, 4, 1]
        assert metadata["ismear"] == 0
        assert metadata["sigma_eV"] == pytest.approx(0.10)
        assert metadata["encut_eV"] == pytest.approx(encut)
        assert metadata["potcar_enmax_eV"] == pytest.approx(400.0)
        assert metadata["encut_factor"] == pytest.approx(factor)


def test_prepare_encut_series_refuses_wrong_factor_contract(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_encut.py")
    source = _source_run(tmp_path)

    with pytest.raises(ValueError, match="exactly 1.0,1.2,1.3"):
        module.prepare_encut_series(
            source,
            tmp_path / "prepared",
            factors=[1.0, 1.2],
            source_commit="a" * 40,
        )


def test_encut_convergence_selects_smallest_stable_cutoff_tail():
    module = _script_module("evaluate_vasp_mbd_energy_encut.py")
    common = {
        "valid": True,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "num_atoms": 64,
        "periodic_geometry_sha256": "a" * 64,
        "force_label_available": False,
        "stress_label_available": False,
    }
    records = [
        {**common, "encut_eV": 400.0, "mbd_energy_eV": -6.4300},
        {**common, "encut_eV": 480.0, "mbd_energy_eV": -6.4064},
        {**common, "encut_eV": 520.0, "mbd_energy_eV": -6.4000},
    ]

    result = module.select_converged_encut(
        records, expected_encuts_eV=[400.0, 480.0, 520.0]
    )

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["selected_encut_eV"] == pytest.approx(480.0)
    assert result["effective_tolerance_eV_per_atom"] == pytest.approx(2.0e-4)


def test_encut_convergence_fails_closed_on_missing_record():
    module = _script_module("evaluate_vasp_mbd_energy_encut.py")
    records = [{
        "valid": True,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "num_atoms": 64,
        "mbd_energy_eV": -6.4,
        "periodic_geometry_sha256": "a" * 64,
        "force_label_available": False,
        "stress_label_available": False,
    }]

    result = module.select_converged_encut(
        records, expected_encuts_eV=[400.0, 480.0, 520.0]
    )

    assert result["artifact_valid"] is False
    assert result["pass"] is False
    assert result["selected_encut_eV"] is None
