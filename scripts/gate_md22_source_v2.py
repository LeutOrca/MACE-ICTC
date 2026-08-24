#!/usr/bin/env python3
"""Independently rebuild and gate the MD22 v2 source/charge audit."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def _load_audit_module():
    module_path = Path(__file__).with_name("audit_md22_source_v2.py")
    spec = importlib.util.spec_from_file_location("audit_md22_source_v2", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source-audit module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_AUDIT = _load_audit_module()
SOURCE_CONTRACTS = _AUDIT.SOURCE_CONTRACTS
build_source_audit = _AUDIT.build_source_audit
semantic_sha256 = _AUDIT.semantic_sha256
sha256_file = _AUDIT.sha256_file
verify_semantic_sha256 = _AUDIT.verify_semantic_sha256
write_json_exclusive = _AUDIT.write_json_exclusive


def evaluate_source_gate(stored: dict, rebuilt: dict, audit_file_sha256: str) -> dict:
    errors: list[str] = []
    try:
        stored_semantic = verify_semantic_sha256(stored)
    except (KeyError, TypeError, ValueError) as exc:
        stored_semantic = None
        errors.append(f"stored audit semantic validation failed: {exc}")
    try:
        rebuilt_semantic = verify_semantic_sha256(rebuilt)
    except (KeyError, TypeError, ValueError) as exc:
        rebuilt_semantic = None
        errors.append(f"rebuilt audit semantic validation failed: {exc}")
    if stored_semantic != rebuilt_semantic:
        errors.append(
            "rebuild semantic SHA256 differs from stored audit: "
            f"{rebuilt_semantic} != {stored_semantic}"
        )

    if stored.get("schema") != "mace-ictc-md22-source-audit-v2":
        errors.append(f"unexpected source-audit schema: {stored.get('schema')!r}")
    systems = stored.get("systems")
    if not isinstance(systems, dict):
        errors.append("source audit systems must be a mapping")
        systems = {}
    if set(systems) != set(SOURCE_CONTRACTS):
        errors.append(
            f"source audit systems {sorted(systems)} != {sorted(SOURCE_CONTRACTS)}"
        )

    for system, frozen in SOURCE_CONTRACTS.items():
        if system not in systems:
            continue
        entry = systems[system]
        xyz = entry.get("xyz_audit", {})
        archive = entry.get("zip_audit", {})
        charge = entry.get("charge_contract", {})
        if xyz.get("num_frames") != frozen["num_frames"]:
            errors.append(f"{system}: frame count differs from frozen contract")
        if xyz.get("num_atoms") != frozen["num_atoms"]:
            errors.append(f"{system}: atom count differs from frozen contract")
        if xyz.get("all_finite") is not True:
            errors.append(f"{system}: source values are not all finite")
        if archive.get("crc_all_members_pass") is not True:
            errors.append(f"{system}: ZIP CRC audit did not pass")
        if archive.get("data_member_matches_extracted") is not True:
            errors.append(f"{system}: ZIP member/extracted XYZ binding did not pass")
        if charge.get("formal_charge") != 0:
            errors.append(f"{system}: formal charge is not the frozen neutral value")
        expected_electrons = 196 if system == "AT-AT" else 392
        if charge.get("expected_valence_electrons") != expected_electrons:
            errors.append(f"{system}: expected valence electron count differs")
        if charge.get("incar_nelect_override") is not False:
            errors.append(f"{system}: INCAR NELECT override is not forbidden")

    return {
        "schema": "mace-ictc-md22-source-gate-v1",
        "artifact_valid": True,
        "pass": not errors,
        "errors": errors,
        "source_audit_file_sha256": audit_file_sha256,
        "source_audit_semantic_sha256": stored_semantic,
        "rebuilt_semantic_sha256": rebuilt_semantic,
        "systems": {
            system: {
                "num_frames": entry.get("xyz_audit", {}).get("num_frames"),
                "num_atoms": entry.get("xyz_audit", {}).get("num_atoms"),
                "duplicate_frame_group_count": len(
                    entry.get("xyz_audit", {}).get("duplicate_frame_groups", [])
                ),
                "molecular_duplicate_frame_group_count": len(
                    entry.get("xyz_audit", {}).get(
                        "molecular_duplicate_frame_groups", []
                    )
                ),
            }
            for system, entry in systems.items()
        },
        "force_label_available": False,
        "stress_label_available": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        stored = json.loads(args.audit.read_text(encoding="utf-8"))
        rebuilt = build_source_audit(args.data_dir)
        gate = evaluate_source_gate(stored, rebuilt, sha256_file(args.audit))
    except Exception as exc:  # preserve a machine-readable failed gate
        gate = {
            "schema": "mace-ictc-md22-source-gate-v1",
            "artifact_valid": False,
            "pass": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "force_label_available": False,
            "stress_label_available": False,
        }
    write_json_exclusive(args.output, gate)
    print(json.dumps(gate, sort_keys=True))
    if gate.get("artifact_valid") is not True or gate.get("pass") is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

