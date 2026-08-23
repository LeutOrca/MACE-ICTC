#!/usr/bin/env python3
"""Evaluate selected-versus-tight graphene MBD corner pairs."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROFILES = {
    "selected": {
        "kmesh": [4, 4, 1], "sigma_eV": 0.10, "encut_eV": 400.0,
        "ediff_eV": 1.0e-6, "vacuum_gap_A": 30.0,
    },
    "reference": {
        "kmesh": [5, 5, 1], "sigma_eV": 0.03, "encut_eV": 520.0,
        "ediff_eV": 1.0e-7, "vacuum_gap_A": 40.0,
    },
}


def _invalid(expected: list[float], errors: list[str]) -> dict:
    return {
        "schema": "mace-ictc-vasp-mbd-energy-corner-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": False,
        "artifact_errors": errors,
        "pass": False,
        "expected_corners_A": expected,
        "corners": [],
    }


def _expected_geometry(distance_A: float, vacuum_gap_A: float) -> tuple[np.ndarray, np.ndarray]:
    lattice_A = 2.465
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    basis_b = (a1 + 2.0 * a2) / 3.0
    basis = np.asarray([
        [0.0, 0.0, 15.0],
        [basis_b[0], basis_b[1], 15.0],
        [basis_b[0], basis_b[1], 15.0 + distance_A],
        [2.0 * basis_b[0] - a2[0], 2.0 * basis_b[1] - a2[1], 15.0 + distance_A],
    ])
    positions = []
    for i in range(4):
        for j in range(4):
            positions.extend(basis + i * a1 + j * a2)
    cell = np.asarray([4.0 * a1, 4.0 * a2, [0.0, 0.0, distance_A + vacuum_gap_A]])
    return np.asarray(positions), cell


def _infer_profile(record: dict, distance_A: float, vacuum_gap_A: float) -> str | None:
    for name, profile in PROFILES.items():
        if (
            record.get("kmesh") == profile["kmesh"]
            and record.get("ismear") == 0
            and record.get("lreal") is False
            and math.isclose(float(record.get("sigma_eV", float("nan"))), profile["sigma_eV"], abs_tol=1.0e-12)
            and math.isclose(float(record.get("encut_eV", float("nan"))), profile["encut_eV"], abs_tol=1.0e-9)
            and math.isclose(float(record.get("ediff_eV", float("nan"))), profile["ediff_eV"], abs_tol=1.0e-15)
            and math.isclose(vacuum_gap_A, profile["vacuum_gap_A"], abs_tol=1.0e-8)
        ):
            return name
    return None


def _audit_record(record: dict) -> tuple[float | None, str | None, list[str]]:
    errors = []
    try:
        positions = np.asarray(record["positions_A"], dtype=np.float64).reshape(-1, 3)
        numbers = np.asarray(record["atomic_numbers"], dtype=np.int64).reshape(-1)
        cell = np.asarray(record["cell_A"], dtype=np.float64).reshape(3, 3)
        pbc = np.asarray(record["pbc"], dtype=bool).reshape(3)
    except (KeyError, TypeError, ValueError) as error:
        return None, None, [f"invalid geometry arrays: {error}"]
    z_values = np.unique(np.round(positions[:, 2], decimals=8))
    if len(z_values) != 2:
        return None, None, ["record does not contain exactly two flat layers"]
    distance_A = float(z_values[1] - z_values[0])
    vacuum_gap_A = float(cell[2, 2] - distance_A)
    profile_name = _infer_profile(record, distance_A, vacuum_gap_A)
    if profile_name is None:
        errors.append("record does not match selected or joint-reference settings")
        return distance_A, None, errors
    if len(numbers) != 64 or not np.all(numbers == 6):
        errors.append("record is not the ordered 64-C lateral reference cell")
    if not np.all(pbc):
        errors.append("record is not periodic in all directions")
    expected_positions, expected_cell = _expected_geometry(distance_A, vacuum_gap_A)
    if not np.allclose(positions, expected_positions, atol=1.0e-8):
        errors.append("positions do not match exact ideal-AB 4x4 geometry")
    if not np.allclose(cell, expected_cell, atol=1.0e-8):
        errors.append("cell does not match exact corner geometry")
    if record.get("valid") is not True:
        errors.append("energy artifact is not valid")
    if record.get("force_label_available") is not False or record.get("stress_label_available") is not False:
        errors.append("energy artifact unexpectedly advertises force/stress labels")
    energy = record.get("mbd_energy_eV")
    if energy is None or not math.isfinite(float(energy)):
        errors.append("MBD energy is non-finite")
    return distance_A, profile_name, errors


def evaluate_corner_pairs(
    records: list[dict],
    *,
    expected_corners_A: list[float],
    energy_abs_tolerance_eV_per_atom: float = 2.0e-4,
    signal_fraction: float = 0.05,
) -> dict:
    expected = [float(value) for value in expected_corners_A]
    if expected != [3.0, 3.35, 10.0]:
        return _invalid(expected, ["corner gate requires exactly 3.0,3.35,10.0 Angstrom"])
    indexed = {}
    errors = []
    for record in records:
        distance_A, profile_name, record_errors = _audit_record(record)
        if record_errors:
            errors.extend(record_errors)
        if distance_A is None or profile_name is None:
            continue
        corner = next((value for value in expected if math.isclose(distance_A, value, abs_tol=1.0e-8)), None)
        if corner is None:
            errors.append(f"unexpected interlayer distance: {distance_A}")
            continue
        key = (corner, profile_name)
        if key in indexed:
            errors.append(f"duplicate corner/profile record: {key}")
        indexed[key] = record
    required = {(corner, profile) for corner in expected for profile in PROFILES}
    if set(indexed) != required:
        errors.append(f"corner/profile set mismatch: {sorted(indexed)}")
    if errors:
        return _invalid(expected, errors)

    evaluated = []
    for corner in expected:
        selected = indexed[(corner, "selected")]
        reference = indexed[(corner, "reference")]
        selected_energy = float(selected["mbd_energy_eV"])
        reference_energy = float(reference["mbd_energy_eV"])
        delta_per_atom = abs(selected_energy - reference_energy) / 64.0
        fractional_tolerance = signal_fraction * abs(reference_energy) / 64.0
        effective_tolerance = min(energy_abs_tolerance_eV_per_atom, fractional_tolerance)
        evaluated.append({
            "interlayer_distance_A": corner,
            "selected_mbd_energy_eV": selected_energy,
            "reference_mbd_energy_eV": reference_energy,
            "abs_delta_eV_per_atom": delta_per_atom,
            "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
            "signal_fraction_tolerance_eV_per_atom": fractional_tolerance,
            "effective_tolerance_eV_per_atom": effective_tolerance,
            "within_tolerance": delta_per_atom <= effective_tolerance,
        })
    passed = all(row["within_tolerance"] for row in evaluated)
    return {
        "schema": "mace-ictc-vasp-mbd-energy-corner-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": True,
        "artifact_errors": [],
        "pass": passed,
        "expected_corners_A": expected,
        "selected_profile": PROFILES["selected"],
        "reference_profile": PROFILES["reference"],
        "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
        "signal_fraction": signal_fraction,
        "corners": evaluated,
    }


def _parse_corners(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-corners-A", type=_parse_corners, default=[3.0, 3.35, 10.0])
    parser.add_argument("--energy-abs-tolerance-eV-per-atom", type=float, default=2.0e-4)
    parser.add_argument("--signal-fraction", type=float, default=0.05)
    parser.add_argument("--fail-on-scientific-fail", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite corner gate: {args.output}")
    tags = [
        f"{corner}-{profile}"
        for corner in ("near", "equilibrium", "long")
        for profile in ("selected", "reference")
    ]
    records = []
    for tag in tags:
        path = args.result_dir / f"{tag}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing corner result: {path}")
        records.append(json.loads(path.read_text()))
    payload = evaluate_corner_pairs(
        records,
        expected_corners_A=args.expected_corners_A,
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
