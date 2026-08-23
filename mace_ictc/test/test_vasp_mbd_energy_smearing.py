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
    (source / "POTCAR").write_text("synthetic POTCAR fixture\n")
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
        "name": "tiny-graphene-k04",
        "scope": "energy-only-kmesh-convergence",
        "label_kind": "mbd_energy_component",
        "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
        "reference_backend": "VASP k-space MBD@rsSCS",
        "boundary_condition": "periodic-3d",
        "expected_vasp_version": "6.4.1",
        "periodic_geometry_sha256": periodic_geometry_sha256(
            atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
        ),
        "kmesh": [4, 4, 1],
        "num_atoms": 2,
        "input_sha256": {
            name: _sha256(source / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
    }
    (source / "RUN.json").write_text(json.dumps(metadata))
    return source


def test_prepare_smearing_series_changes_only_sigma_and_metadata(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_smearing.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"

    prepared = module.prepare_smearing_series(
        source,
        output,
        sigmas=[0.10, 0.05, 0.03],
        source_commit="a" * 40,
    )

    assert [task["sigma_eV"] for task in prepared["tasks"]] == [0.10, 0.05, 0.03]
    assert (output / "task_manifest.csv").is_file()
    for tag, sigma in (("s010", 0.10), ("s005", 0.05), ("s003", 0.03)):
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
        expected_changes = [] if sigma == 0.10 else [
            ("SIGMA = 0.1", f"SIGMA = {sigma:g}")
        ]
        assert changed == expected_changes
        metadata = json.loads((run / "RUN.json").read_text())
        assert metadata["scope"] == "energy-only-smearing-convergence"
        assert metadata["kmesh"] == [4, 4, 1]
        assert metadata["ismear"] == 0
        assert metadata["sigma_eV"] == pytest.approx(sigma)


def test_prepare_smearing_series_refuses_wrong_contract(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_smearing.py")
    source = _source_run(tmp_path)

    with pytest.raises(ValueError, match="exactly 0.10,0.05,0.03"):
        module.prepare_smearing_series(
            source,
            tmp_path / "prepared",
            sigmas=[0.10, 0.05],
            source_commit="a" * 40,
        )


def test_smearing_convergence_selects_largest_stable_sigma_tail():
    module = _script_module("evaluate_vasp_mbd_energy_smearing.py")
    common = {
        "valid": True,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "num_atoms": 64,
        "periodic_geometry_sha256": "a" * 64,
        "force_label_available": False,
        "stress_label_available": False,
    }
    records = [
        {**common, "sigma_eV": 0.10, "mbd_energy_eV": -6.4200},
        {**common, "sigma_eV": 0.05, "mbd_energy_eV": -6.4064},
        {**common, "sigma_eV": 0.03, "mbd_energy_eV": -6.4000},
    ]

    result = module.select_converged_sigma(
        records, expected_sigmas=[0.10, 0.05, 0.03]
    )

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["selected_sigma_eV"] == pytest.approx(0.05)
    assert result["effective_tolerance_eV_per_atom"] == pytest.approx(2.0e-4)


def test_smearing_convergence_fails_closed_on_missing_record():
    module = _script_module("evaluate_vasp_mbd_energy_smearing.py")
    records = [{
        "valid": True,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "num_atoms": 64,
        "mbd_energy_eV": -6.4,
        "periodic_geometry_sha256": "a" * 64,
        "force_label_available": False,
        "stress_label_available": False,
    }]

    result = module.select_converged_sigma(
        records, expected_sigmas=[0.10, 0.05, 0.03]
    )

    assert result["artifact_valid"] is False
    assert result["pass"] is False
    assert result["selected_sigma_eV"] is None
