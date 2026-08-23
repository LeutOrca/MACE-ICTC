from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_mbd_incar_changes_only_method_tags_and_forbids_addgrid():
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    source = """PREC = Accurate
ENCUT = 500
EDIFF = 1E-5
IVDW = 0
NSW = 0
IBRION = -1
"""

    pbe = module.build_method_incar(source, "pbe")
    mbd = module.build_method_incar(source, "mbd-rsscs")

    assert "IVDW = 0" in pbe
    assert "IVDW = 202" in mbd
    assert "VDW_SR = 0.83" in mbd
    assert "LSCSGRAD = .TRUE." in mbd
    assert "ITIM = -1" in mbd
    assert module.canonical_common_incar(pbe) == module.canonical_common_incar(mbd)

    with pytest.raises(ValueError, match="ADDGRID"):
        module.build_method_incar(source + "ADDGRID = .TRUE.\n", "mbd-rsscs")


def test_graphene_kpoint_mesh_is_gamma_centered_and_two_dimensional():
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    text = module.gamma_kpoints(3)

    assert "Gamma" in text
    assert "3 3 1" in text


def test_explicit_fft_grid_is_common_to_pbe_and_mbd_inputs():
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    source = "PREC = Accurate\nIVDW = 0\n"
    grid = module.parse_fft_grid("144,144,448")
    updated = module.apply_explicit_fft_grid(source, grid)
    pbe = module.build_method_incar(updated, "pbe")
    mbd = module.build_method_incar(updated, "mbd-rsscs")

    assert "NGXF = 144" in pbe
    assert "NGYF = 144" in mbd
    assert "NGZF = 448" in mbd
    assert module.canonical_common_incar(pbe) == module.canonical_common_incar(mbd)


def test_common_numeric_overrides_are_shared_by_pbe_and_mbd():
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    source = "PREC = Accurate\nEDIFF = 1E-5\nLREAL = Auto\nIVDW = 0\n"

    updated = module.apply_common_numeric_overrides(
        source,
        ediff=None,
        lreal="false",
    )
    pbe = module.build_method_incar(updated, "pbe")
    mbd = module.build_method_incar(updated, "mbd-rsscs")

    assert "EDIFF = 1E-5" in pbe
    assert "LREAL = .FALSE." in pbe
    assert "LREAL = .FALSE." in mbd
    assert module.canonical_common_incar(pbe) == module.canonical_common_incar(mbd)


def test_kpoint_reuse_audit_ignores_comment_only_differences():
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    existing = "Gamma-point only\n0\nGamma\n1 1 1\n0 0 0\n"
    generated = module.gamma_kpoints(1)

    assert module.canonical_kpoints(existing) == module.canonical_kpoints(generated)


def test_existing_pbe_without_input_hashes_is_not_reused(tmp_path):
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    result = tmp_path / "result.json"
    result.write_text('{"valid": true, "name": "sample"}')

    eligible, reason = module._reuse_eligible(
        result,
        mesh=1,
        expected_name="sample",
        expected_geometry_hash="a" * 64,
        expected_settings_hash="b" * 64,
        expected_input_sha256={"INCAR": "c" * 64},
    )

    assert not eligible
    assert "lacks immutable input hashes" in reason


def test_existing_pbe_requires_exact_hash_linked_provenance(tmp_path):
    module = _script_module("prepare_vasp_mbd_rsscs_pairs.py")
    inputs = {name: value * 64 for name, value in {
        "INCAR": "a", "POSCAR": "b", "KPOINTS": "c", "POTCAR": "d"
    }.items()}
    payload = {
        "valid": True,
        "name": "sample",
        "periodic_geometry_sha256": "e" * 64,
        "common_settings_sha256": "f" * 64,
        "input_sha256": inputs,
        "vasp_version": "6.4.1",
        "ivdw": 0,
    }
    result = tmp_path / "result.json"
    import json
    result.write_text(json.dumps(payload))

    eligible, reason = module._reuse_eligible(
        result,
        mesh=1,
        expected_name="sample",
        expected_geometry_hash="e" * 64,
        expected_settings_hash="f" * 64,
        expected_input_sha256=inputs,
    )

    assert eligible
    assert "immutable geometry" in reason


def test_mbd_outcar_parser_captures_method_fft_grid_and_gradients():
    module = _script_module("parse_vasp_mbd_pair.py")
    outcar = """vasp.6.4.1 05Apr23
 IVDW = 202
 dimension x,y,z NGXF= 144 NGYF= 144 NGZF= 448
 free  energy   TOTEN  =      -10.500000 eV
 TOTAL-FORCE (eV/Angst)
 -------------------------------------------------------------------
  0.0 0.0 0.0  0.1 0.2 0.3
  1.0 0.0 0.0 -0.1 -0.2 -0.3
 -------------------------------------------------------------------
 Edisp (eV) -0.500000
 General timing and accounting informations
"""
    oszicar = " 1 F= -.10500000E+02 E0= -.10500000E+02 d E =-.100000E-07\n"

    parsed = module.parse_vasp_text(outcar, oszicar)

    assert parsed["vasp_version"] == "6.4.1"
    assert parsed["ivdw"] == 202
    assert parsed["fft_grid"] == [144, 144, 448]
    assert parsed["energy_eV"] == pytest.approx(-10.5)
    assert parsed["edisp_eV"] == pytest.approx(-0.5)
    assert parsed["run_complete"]
    assert parsed["electronic_converged"]


def test_mbd_outcar_parser_uses_infinite_order_dispersion_total():
    module = _script_module("parse_vasp_mbd_pair.py")
    outcar = """vasp.6.4.1 05Apr23
 IVDW = 202
 dimension x,y,z NGXF= 144 NGYF= 144 NGZF= 448
 Nth order contribution to Edisp (eV)
 Edisp(N=2):   -7.148730582499734
 Edisp(N=3):    1.040242657074264
 Edisp(N=6):   -0.6860585124441041
 Edisp(N=inf): -6.976453842576388
 free  energy   TOTEN  =      -597.24345083 eV
 TOTAL-FORCE (eV/Angst)
 -------------------------------------------------------------------
  0.0 0.0 0.0  0.1 0.2 0.3
  1.0 0.0 0.0 -0.1 -0.2 -0.3
 -------------------------------------------------------------------
 General timing and accounting informations
"""
    oszicar = " 1 F= -.59724345E+03 E0= -.59724345E+03 d E =-.100000E-07\n"

    parsed = module.parse_vasp_text(outcar, oszicar)

    assert parsed["edisp_eV"] == pytest.approx(-6.976453842576388)


def test_kpoint_convergence_selects_smallest_mesh_meeting_energy_and_force_gates():
    module = _script_module("evaluate_vasp_mbd_convergence.py")
    reference_force = [[0.0, 0.0, 0.010], [0.0, 0.0, -0.010]]
    records = [
        {"valid": True, "kmesh": [1, 1, 1], "delta_energy_eV": -1.5,
         "delta_forces_eV_A": [[0, 0, 0.03], [0, 0, -0.03]],
         "normal_antisymmetric_delta_fz_eV_A": 0.03, "fft_grid": [100, 100, 300]},
        {"valid": True, "kmesh": [2, 2, 1], "delta_energy_eV": -1.02,
         "delta_forces_eV_A": [[0, 0, 0.011], [0, 0, -0.011]],
         "normal_antisymmetric_delta_fz_eV_A": 0.011, "fft_grid": [100, 100, 300]},
        {"valid": True, "kmesh": [3, 3, 1], "delta_energy_eV": -1.0,
         "delta_forces_eV_A": reference_force,
         "normal_antisymmetric_delta_fz_eV_A": 0.010, "fft_grid": [100, 100, 300]},
    ]

    result = module.select_converged_mesh(records, num_atoms=64)

    assert result["pass"]
    assert result["selected_kmesh"] == [2, 2, 1]
