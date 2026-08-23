from __future__ import annotations

import importlib.util
from pathlib import Path


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _record(index: int, family: str = "thermal"):
    return {
        "schema": "mace-ictc-vasp-mbd-energy-label-v1",
        "valid": True,
        "name": f"g{index:03d}",
        "periodic_geometry_sha256": f"{index:064x}",
        "mbd_energy_eV": -0.1 * index,
        "total_energy_eV": -10.0 * index,
        "num_atoms": 64,
        "force_label_available": False,
        "stress_label_available": False,
        "ivdw": 202,
        "vdw_sr": 0.83,
        "lscsgrad": False,
        "electronic_converged": True,
        "run_complete": True,
        "pd_guard_triggered": 0,
        "input_metadata": {"family": family, "split": "train"},
    }


def test_production_gate_accepts_complete_unique_energy_only_records():
    module = _script_module("evaluate_vasp_mbd_graphene_production.py")
    records = [_record(index) for index in range(1, 226)]

    result = module.evaluate_production_records(records, expected_count=225)

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["num_records"] == 225
    assert result["unique_geometry_count"] == 225


def test_production_gate_fails_closed_on_exposed_force_label():
    module = _script_module("evaluate_vasp_mbd_graphene_production.py")
    records = [_record(index) for index in range(1, 226)]
    records[7]["force_label_available"] = True

    result = module.evaluate_production_records(records, expected_count=225)

    assert result["artifact_valid"] is False
    assert result["pass"] is False
