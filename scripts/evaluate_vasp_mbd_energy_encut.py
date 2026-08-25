#!/usr/bin/env python3
"""Evaluate VASP MBD energy convergence across a fixed ENCUT series."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def _encut_key(value: float) -> str:
    return f"{float(value):.8f}"


def _encut_tag(value: float) -> str:
    return f"e{round(float(value)):03d}"


def _invalid_result(expected_encuts_eV: list[float], errors: list[str]) -> dict:
    return {
        "schema": "mace-ictc-vasp-mbd-energy-encut-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": False,
        "artifact_errors": errors,
        "pass": False,
        "expected_encuts_eV": expected_encuts_eV,
        "selected_encut_eV": None,
        "records": [],
    }


def select_converged_encut(
    records: list[dict],
    *,
    expected_encuts_eV: list[float],
    energy_abs_tolerance_eV_per_atom: float = 2.0e-4,
    signal_fraction: float = 0.05,
) -> dict:
    expected_encuts_eV = [float(value) for value in expected_encuts_eV]
    errors = []
    indexed = {}
    for record in records:
        try:
            encut_eV = float(record["encut_eV"])
        except (KeyError, TypeError, ValueError):
            errors.append("record has no finite encut_eV")
            continue
        if not math.isfinite(encut_eV):
            errors.append("record has no finite encut_eV")
            continue
        key = _encut_key(encut_eV)
        if key in indexed:
            errors.append(f"duplicate ENCUT record: {encut_eV:g}")
            continue
        indexed[key] = record
    expected_keys = [_encut_key(value) for value in expected_encuts_eV]
    if set(indexed) != set(expected_keys):
        errors.append(
            f"ENCUT set mismatch: {sorted(indexed)} != {sorted(expected_keys)}"
        )
    geometries = {record.get("periodic_geometry_sha256") for record in records}
    atom_counts = {record.get("num_atoms") for record in records}
    for record in indexed.values():
        encut_eV = float(record["encut_eV"])
        if record.get("valid") is not True:
            errors.append(f"ENCUT {encut_eV:g} artifact is not valid")
        if record.get("kmesh") != [4, 4, 1]:
            errors.append(f"ENCUT {encut_eV:g} does not use 4x4x1 k-mesh")
        if record.get("ismear") != 0 or not math.isclose(
            float(record.get("sigma_eV", float("nan"))), 0.10, abs_tol=1.0e-12
        ):
            errors.append(f"ENCUT {encut_eV:g} does not use selected smearing")
        if record.get("force_label_available") is not False:
            errors.append(f"ENCUT {encut_eV:g} unexpectedly advertises force labels")
        if record.get("stress_label_available") is not False:
            errors.append(f"ENCUT {encut_eV:g} unexpectedly advertises stress labels")
        energy = record.get("mbd_energy_eV")
        if energy is None or not math.isfinite(float(energy)):
            errors.append(f"ENCUT {encut_eV:g} has non-finite MBD energy")
    if len(geometries) != 1 or None in geometries:
        errors.append("records do not share one audited periodic geometry")
    if len(atom_counts) != 1 or None in atom_counts:
        errors.append("records do not share one atom count")
    if errors:
        return _invalid_result(expected_encuts_eV, errors)

    num_atoms = int(next(iter(atom_counts)))
    reference_encut = expected_encuts_eV[-1]
    reference_energy = float(indexed[_encut_key(reference_encut)]["mbd_energy_eV"])
    fractional_tolerance = signal_fraction * abs(reference_energy) / num_atoms
    effective_tolerance = min(energy_abs_tolerance_eV_per_atom, fractional_tolerance)
    evaluated = []
    for encut_eV in expected_encuts_eV:
        energy = float(indexed[_encut_key(encut_eV)]["mbd_energy_eV"])
        delta_per_atom = abs(energy - reference_energy) / num_atoms
        evaluated.append({
            "encut_eV": encut_eV,
            "mbd_energy_eV": energy,
            "mbd_energy_eV_per_atom": energy / num_atoms,
            "abs_delta_to_reference_eV": abs(energy - reference_energy),
            "abs_delta_to_reference_eV_per_atom": delta_per_atom,
            "within_tolerance": delta_per_atom <= effective_tolerance,
        })

    selected = None
    for index, candidate in enumerate(expected_encuts_eV[:-1]):
        if all(row["within_tolerance"] for row in evaluated[index:]):
            selected = candidate
            break
    return {
        "schema": "mace-ictc-vasp-mbd-energy-encut-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": True,
        "artifact_errors": [],
        "pass": selected is not None,
        "expected_encuts_eV": expected_encuts_eV,
        "reference_encut_eV": reference_encut,
        "reference_mbd_energy_eV": reference_energy,
        "num_atoms": num_atoms,
        "periodic_geometry_sha256": next(iter(geometries)),
        "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
        "signal_fraction": signal_fraction,
        "signal_fraction_tolerance_eV_per_atom": fractional_tolerance,
        "effective_tolerance_eV_per_atom": effective_tolerance,
        "selected_encut_eV": selected,
        "records": evaluated,
    }


def _parse_encuts(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-encuts-eV", type=_parse_encuts, default=[400.0, 480.0, 520.0])
    parser.add_argument("--energy-abs-tolerance-eV-per-atom", type=float, default=2.0e-4)
    parser.add_argument("--signal-fraction", type=float, default=0.05)
    parser.add_argument("--fail-on-scientific-fail", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite ENCUT gate: {args.output}")
    records = []
    for encut_eV in args.expected_encuts_eV:
        path = args.result_dir / f"{_encut_tag(encut_eV)}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing ENCUT result: {path}")
        records.append(json.loads(path.read_text()))
    payload = select_converged_encut(
        records,
        expected_encuts_eV=args.expected_encuts_eV,
        energy_abs_tolerance_eV_per_atom=args.energy_abs_tolerance_eV_per_atom,
        signal_fraction=args.signal_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["artifact_valid"]:
        raise SystemExit(2)
    if args.fail_on_scientific_fail and not payload["pass"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
