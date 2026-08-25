from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).parents[2] / "scripts" / "gate_md22_source_v2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _audit(module):
    systems = {}
    for name, frames, atoms, electrons in (
        ("AT-AT", 20_001, 60, 196),
        ("AT-AT-CG-CG", 10_153, 118, 392),
    ):
        systems[name] = {
            "source_contract": {"num_frames": frames, "num_atoms": atoms},
            "xyz_audit": {
                "num_frames": frames,
                "num_atoms": atoms,
                "all_finite": True,
            },
            "zip_audit": {
                "crc_all_members_pass": True,
                "data_member_matches_extracted": True,
            },
            "charge_contract": {
                "formal_charge": 0,
                "expected_valence_electrons": electrons,
                "incar_nelect_override": False,
            },
        }
    payload = {
        "schema": "mace-ictc-md22-source-audit-v2",
        "systems": systems,
    }
    payload["semantic_sha256"] = module.semantic_sha256(payload)
    return payload


def test_source_gate_accepts_matching_rebuild():
    module = _module()
    stored = _audit(module)

    gate = module.evaluate_source_gate(stored, deepcopy(stored), "abc123")

    assert gate["artifact_valid"] is True
    assert gate["pass"] is True
    assert gate["errors"] == []


def test_source_gate_rejects_rebuild_drift():
    module = _module()
    stored = _audit(module)
    rebuilt = deepcopy(stored)
    rebuilt["systems"]["AT-AT"]["xyz_audit"]["num_frames"] -= 1
    rebuilt["semantic_sha256"] = module.semantic_sha256(rebuilt)

    gate = module.evaluate_source_gate(stored, rebuilt, "abc123")

    assert gate["artifact_valid"] is True
    assert gate["pass"] is False
    assert any("rebuild semantic SHA256" in error for error in gate["errors"])
