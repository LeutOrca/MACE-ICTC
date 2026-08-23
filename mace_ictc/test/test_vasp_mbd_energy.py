from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).parents[2] / "scripts" / "parse_vasp_mbd_energy.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_energy_parser_does_not_require_a_force_block():
    module = _module()
    outcar = """vasp.6.4.1 05Apr23
 IVDW = 202
 VDW_SR = 0.83
 LSCSGRAD = .FALSE.
 dimension x,y,z NGXF= 144 NGYF= 144 NGZF= 448
 Edisp(N=inf): -6.976474618621381
 free  energy   TOTEN  = -597.24044699 eV
 General timing and accounting informations for this job:
"""
    oszicar = " 1 F= -.59724045E+03 E0= -.59724045E+03 d E =-.100000E-08\n"

    parsed = module.parse_vasp_energy_text(outcar, oszicar)

    assert parsed["vasp_version"] == "6.4.1"
    assert parsed["ivdw"] == 202
    assert parsed["vdw_sr"] == pytest.approx(0.83)
    assert parsed["lscsgrad"] is False
    assert parsed["fft_grid"] == [144, 144, 448]
    assert parsed["total_energy_eV"] == pytest.approx(-597.24044699)
    assert parsed["mbd_energy_eV"] == pytest.approx(-6.976474618621381)
    assert parsed["run_complete"]


def test_energy_label_is_hash_linked_and_has_no_dummy_force_or_stress(tmp_path):
    module = _module()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "INCAR").write_text("""PREC = Accurate
ENCUT = 500
EDIFF = 1e-7
IVDW = 202
NSW = 0
IBRION = -1
LREAL = .FALSE.
VDW_SR = 0.83
LSCSGRAD = .FALSE.
LVDWEXPANSION = .TRUE.
ITIM = -1
""")
    (run_dir / "KPOINTS").write_text(
        "Graphene Gamma-centered 1x1x1\n0\nGamma\n1 1 1\n0 0 0\n"
    )
    (run_dir / "POTCAR").write_text("synthetic POTCAR fixture\n")
    (run_dir / "POSCAR").write_text("""graphene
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
    (run_dir / "OUTCAR").write_text("""vasp.6.4.1 05Apr23
 IVDW = 202
 VDW_SR = 0.83
 LSCSGRAD = F
 dimension x,y,z NGXF= 144 NGYF= 144 NGZF= 448
 Edisp(N=inf): -0.200000000000
 free  energy   TOTEN  = -10.200000000000 eV
 General timing and accounting informations for this job:
""")
    (run_dir / "OSZICAR").write_text(
        " 1 F= -.10200000E+02 E0= -.10200000E+02 d E =-.100000E-08\n"
    )
    from ase.io import read
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    atoms = read(run_dir / "POSCAR")
    metadata = {
        "schema": "mace-ictc-vasp-mbd-energy-input-v1",
        "name": "tiny-graphene",
        "label_kind": "mbd_energy_component",
        "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
        "reference_backend": "VASP k-space MBD@rsSCS",
        "boundary_condition": "periodic-3d",
        "expected_vasp_version": "6.4.1",
        "periodic_geometry_sha256": periodic_geometry_sha256(
            atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
        ),
        "kmesh": [1, 1, 1],
        "num_atoms": 2,
        "input_sha256": {
            name: _sha256(run_dir / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
        "reference_mbd_energy_eV": -0.2000001,
        "parity_tolerance_eV_per_atom": 1.0e-5,
    }
    (run_dir / "RUN.json").write_text(json.dumps(metadata))

    result = module.parse_energy_label(run_dir)

    assert result["valid"] is True
    assert result["label_kind"] == "mbd_energy_component"
    assert result["force_label_available"] is False
    assert result["stress_label_available"] is False
    assert "forces_eV_A" not in result
    assert "stress_eV_A3" not in result
    assert result["mbd_energy_eV_per_atom"] == pytest.approx(-0.1)
    assert result["kmesh"] == [1, 1, 1]
    assert result["kpoint_shift"] == [0, 0, 0]
    assert result["reference_parity_available"] is True
    assert result["reference_parity_pass"] is True


def test_energy_artifact_validity_is_separate_from_reference_parity(tmp_path):
    module = _module()
    payload = {
        "valid": True,
        "reference_parity_pass": False,
    }

    assert module.artifact_exit_code(payload) == 0


def test_energy_label_without_reference_reports_parity_as_unavailable():
    module = _module()
    assert module.reference_parity(None, -0.2, 2, 1.0e-5) == {
        "available": False,
        "delta_eV": None,
        "abs_delta_eV_per_atom": None,
        "pass": None,
    }


def test_kpoint_metadata_must_match_gamma_centered_input(tmp_path):
    module = _module()
    path = tmp_path / "KPOINTS"
    path.write_text("Graphene Gamma-centered 3x3x1\n0\nGamma\n3 3 1\n0 0 0\n")

    parsed = module.parse_kpoints(path)

    assert parsed == {
        "scheme": "Gamma",
        "mesh": [3, 3, 1],
        "shift": [0, 0, 0],
    }
