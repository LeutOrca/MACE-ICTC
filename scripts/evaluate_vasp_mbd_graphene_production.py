#!/usr/bin/env python3
"""Artifact gate for the 225-geometry graphene IVDW=202 label batch."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def evaluate_production_records(records: list[dict], *, expected_count: int = 225) -> dict:
    errors = []
    hashes = []
    family_counts = Counter()
    split_counts = Counter()
    energies_per_atom = []
    if len(records) != expected_count:
        errors.append(f"record count {len(records)} != {expected_count}")
    for index, record in enumerate(records, start=1):
        prefix = f"record {index}"
        if record.get("schema") != "mace-ictc-vasp-mbd-energy-label-v1":
            errors.append(f"{prefix} schema mismatch")
        if record.get("valid") is not True:
            errors.append(f"{prefix} is not a valid parsed energy label")
        if record.get("force_label_available") is not False:
            errors.append(f"{prefix} exposes a force label")
        if record.get("stress_label_available") is not False:
            errors.append(f"{prefix} exposes a stress label")
        if record.get("ivdw") != 202 or not math.isclose(float(record.get("vdw_sr", float("nan"))), 0.83):
            errors.append(f"{prefix} is not IVDW=202 with VDW_SR=0.83")
        if record.get("lscsgrad") is not False:
            errors.append(f"{prefix} unexpectedly enabled LSCSGRAD")
        if record.get("electronic_converged") is not True or record.get("run_complete") is not True:
            errors.append(f"{prefix} is not electronically and terminally complete")
        if record.get("pd_guard_triggered") != 0:
            errors.append(f"{prefix} triggered the positive-definiteness guard")
        geometry_hash = record.get("periodic_geometry_sha256")
        if not isinstance(geometry_hash, str) or len(geometry_hash) != 64:
            errors.append(f"{prefix} geometry hash is invalid")
        else:
            hashes.append(geometry_hash)
        try:
            mbd_energy = float(record["mbd_energy_eV"])
            total_energy = float(record["total_energy_eV"])
            num_atoms = int(record["num_atoms"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{prefix} energy or atom count is missing")
            continue
        if num_atoms <= 0 or not math.isfinite(mbd_energy) or not math.isfinite(total_energy):
            errors.append(f"{prefix} has non-finite energy or invalid atom count")
        else:
            energies_per_atom.append(mbd_energy / num_atoms)
        metadata = record.get("input_metadata", {})
        family = metadata.get("family")
        split = metadata.get("split")
        if not family or split not in {"train", "validation", "test"}:
            errors.append(f"{prefix} input family/split metadata is invalid")
        else:
            family_counts[family] += 1
            split_counts[split] += 1
    unique_count = len(set(hashes))
    if unique_count != expected_count:
        errors.append(f"unique geometry count {unique_count} != {expected_count}")
    return {
        "schema": "mace-ictc-graphene-225-production-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": not errors,
        "artifact_errors": errors,
        "pass": not errors,
        "num_records": len(records),
        "unique_geometry_count": unique_count,
        "family_counts": dict(family_counts),
        "split_counts": dict(split_counts),
        "mbd_energy_eV_per_atom_min": min(energies_per_atom) if energies_per_atom else None,
        "mbd_energy_eV_per_atom_max": max(energies_per_atom) if energies_per_atom else None,
        "force_label_available": False,
        "stress_label_available": False,
    }


def evaluate_from_preparation(preparation_path: Path) -> dict:
    preparation = json.loads(Path(preparation_path).read_text())
    if preparation.get("schema") != "mace-ictc-graphene-225-production-preparation-v1":
        raise ValueError("unsupported production preparation schema")
    records = []
    ordering_errors = []
    for task in preparation["tasks"]:
        result_path = Path(task["result_file"])
        if not result_path.is_file():
            ordering_errors.append(f"missing result: {result_path}")
            continue
        record = json.loads(result_path.read_text())
        if record.get("name") != task["tag"]:
            ordering_errors.append(f"result name mismatch for task {task['task_index']}")
        if record.get("periodic_geometry_sha256") != task["geometry_hash"]:
            ordering_errors.append(f"geometry hash mismatch for task {task['task_index']}")
        run_metadata = json.loads((Path(task["run_dir"]) / "RUN.json").read_text())
        record["input_metadata"] = {
            "family": run_metadata.get("family"),
            "split": run_metadata.get("split"),
            "split_group": run_metadata.get("split_group"),
        }
        records.append(record)
    payload = evaluate_production_records(records, expected_count=int(preparation["num_tasks"]))
    if ordering_errors:
        payload["artifact_errors"] = ordering_errors + payload["artifact_errors"]
        payload["artifact_valid"] = False
        payload["pass"] = False
    expected_families = preparation.get("family_counts", {})
    expected_splits = preparation.get("split_counts", {})
    if payload["family_counts"] != expected_families:
        payload["artifact_errors"].append("family counts do not match PREPARATION.json")
    if payload["split_counts"] != expected_splits:
        payload["artifact_errors"].append("split counts do not match PREPARATION.json")
    if payload["artifact_errors"]:
        payload["artifact_valid"] = False
        payload["pass"] = False
    payload["preparation"] = str(Path(preparation_path).resolve())
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite production gate: {args.output}")
    payload = evaluate_from_preparation(args.preparation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["artifact_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
