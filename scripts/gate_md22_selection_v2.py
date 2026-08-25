#!/usr/bin/env python3
"""Independently rebuild and gate the deterministic MD22 frame selection."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from scripts.md22_mbd_data import sha256_file
from scripts.select_md22_frames_v2 import _write_new_json, build_selection


_PROHIBITED_LABEL_KEYS = {"force", "forces", "stress", "stresses"}


def contains_prohibited_label_key(value) -> bool:
    """Return true if an artifact contains an actual force/stress label key."""

    if isinstance(value, Mapping):
        if any(str(key).lower() in _PROHIBITED_LABEL_KEYS for key in value):
            return True
        return any(contains_prohibited_label_key(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_prohibited_label_key(child) for child in value)
    return False


def selection_structure_errors(payload: Mapping) -> list[str]:
    """Return structural errors independent of descriptor recomputation."""

    errors: list[str] = []
    production_seen: set[tuple[str, int]] = set()
    numerical_seen: set[tuple[str, int]] = set()
    production_count = 0
    numerical_count = 0
    for system, system_payload in payload.get("systems", {}).items():
        block_splits: defaultdict[int, set[str]] = defaultdict(set)
        for record in system_payload.get("numerical_gate_records", []):
            identity = (system, int(record["source_frame_index"]))
            if identity in numerical_seen:
                errors.append(f"{system}: duplicate numerical frame {identity[1]}")
            numerical_seen.add(identity)
            numerical_count += 1
        final_attempt = system_payload.get("final_attempt") or {}
        for record in final_attempt.get("records", []):
            identity = (system, int(record["source_frame_index"]))
            if identity in production_seen:
                errors.append(f"{system}: duplicate production frame {identity[1]}")
            production_seen.add(identity)
            production_count += 1
            block_splits[int(record["time_block"])].add(record["primary_split"])
        for block_id, splits in block_splits.items():
            if len(splits) != 1:
                errors.append(f"{system}: time block {block_id} crosses splits {sorted(splits)}")

    overlap = production_seen & numerical_seen
    if overlap:
        errors.append(f"numerical/production overlap: {sorted(overlap)}")
    if production_count != payload.get("production_total"):
        errors.append(
            f"production count mismatch: records={production_count}, "
            f"declared={payload.get('production_total')}"
        )
    if numerical_count != payload.get("numerical_gate_only_total"):
        errors.append(
            f"numerical count mismatch: records={numerical_count}, "
            f"declared={payload.get('numerical_gate_only_total')}"
        )
    return errors


def gate_selection(
    *, data_dir: Path, source_audit_path: Path, selection_path: Path
) -> dict:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    errors = selection_structure_errors(selection)
    if selection.get("schema") != "mace-ictc-md22-frame-selection-v2":
        errors.append("selection schema mismatch")
    if selection.get("artifact_valid") is not True or selection.get("pass") is not True:
        errors.append("selection does not declare a scientific pass")
    if selection.get("force_label_available") is not False:
        errors.append("force_label_available must be false")
    if selection.get("stress_label_available") is not False:
        errors.append("stress_label_available must be false")
    if contains_prohibited_label_key(selection):
        errors.append("selection contains a force/stress label key")

    contract = selection.get("selection_contract", {})
    try:
        first_system = next(iter(selection["systems"].values()))
        first_record = first_system["final_attempt"]["records"][0]
        histogram_bins = len(first_record["descriptor"]) - 4
        rebuilt = build_selection(
            data_dir=data_dir,
            source_audit_path=source_audit_path,
            histogram_bins=histogram_bins,
            frames_per_block=int(contract["frames_per_block"]),
            min_frame_gap=int(contract["min_source_frame_gap"]),
            exclusion_window=int(contract["numerical_frame_exclusion_window"]),
            descriptor_mean_threshold=float(contract["descriptor_mean_threshold"]),
            rmsd_threshold_A=float(contract["cross_split_kabsch_rmsd_threshold_A"]),
        )
        if rebuilt != selection:
            errors.append("independent rebuild differs from the selection artifact")
    except Exception as exc:  # gate must preserve a concise invalid artifact
        rebuilt = None
        errors.append(f"independent rebuild failed: {type(exc).__name__}: {exc}")

    passed = not errors
    return {
        "schema": "mace-ictc-md22-frame-selection-gate-v1",
        "artifact_valid": passed,
        "pass": passed,
        "selection_file_sha256": sha256_file(selection_path),
        "selection_semantic_sha256": selection.get("semantic_sha256"),
        "rebuilt_semantic_sha256": (
            rebuilt.get("semantic_sha256") if rebuilt is not None else None
        ),
        "production_total": selection.get("production_total"),
        "final_num_blocks_per_system": selection.get("final_num_blocks_per_system"),
        "force_label_available": False,
        "stress_label_available": False,
        "errors": errors,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload = gate_selection(
        data_dir=args.data_dir,
        source_audit_path=args.source_audit,
        selection_path=args.selection,
    )
    _write_new_json(args.output, payload)
    print(
        "md22_selection_gate "
        f"pass={payload['pass']} production_total={payload['production_total']} "
        f"semantic_sha256={payload['selection_semantic_sha256']}"
    )
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
