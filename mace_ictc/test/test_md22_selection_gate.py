from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).parents[2] / "scripts" / "gate_md22_selection_v2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prohibited_label_key_detection_ignores_explicit_availability_flags():
    module = _module()

    assert not module.contains_prohibited_label_key(
        {"force_label_available": False, "stress_label_available": False}
    )
    assert module.contains_prohibited_label_key({"records": [{"forces": [[0, 0, 0]]}]})
    assert module.contains_prohibited_label_key({"stress": [0, 0, 0, 0, 0, 0]})


def test_selection_structure_rejects_split_group_leakage():
    module = _module()
    payload = {
        "production_total": 2,
        "numerical_gate_only_total": 0,
        "systems": {
            "AT-AT": {
                "numerical_gate_records": [],
                "final_attempt": {
                    "records": [
                        {"source_frame_index": 1, "time_block": 0, "primary_split": "train"},
                        {"source_frame_index": 2, "time_block": 0, "primary_split": "test"},
                    ]
                },
            }
        },
    }

    errors = module.selection_structure_errors(payload)

    assert any("time block 0 crosses splits" in error for error in errors)
