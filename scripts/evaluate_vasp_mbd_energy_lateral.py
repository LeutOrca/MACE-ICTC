#!/usr/bin/env python3
"""Evaluate MBD energy convergence for exact ideal-AB lateral repeats."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


KPOINTS_BY_REPEAT = {1: [16, 16, 1], 2: [8, 8, 1], 4: [4, 4, 1]}


def _invalid_result(expected_repeats: list[int], errors: list[str]) -> dict:
    return {
        "schema": "mace-ictc-vasp-mbd-energy-lateral-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": False,
        "artifact_errors": errors,
        "pass": False,
        "expected_repeats": expected_repeats,
        "selected_repeat": None,
        "records": [],
    }


def _expected_geometry(repeat: int, lattice_A: float = 2.465) -> tuple[np.ndarray, np.ndarray]:
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    basis_b = (a1 + 2.0 * a2) / 3.0
    basis = np.asarray(
        [
            [0.0, 0.0, 15.0],
            [basis_b[0], basis_b[1], 15.0],
            [basis_b[0], basis_b[1], 19.5],
            [2.0 * basis_b[0] - a2[0], 2.0 * basis_b[1] - a2[1], 19.5],
        ]
    )
    positions = []
    for i in range(repeat):
        for j in range(repeat):
            positions.extend(basis + i * a1 + j * a2)
    cell = np.asarray([repeat * a1, repeat * a2, [0.0, 0.0, 34.5]])
    return np.asarray(positions), cell


def _geometry_error(record: dict, repeat: int) -> str | None:
    try:
        positions = np.asarray(record["positions_A"], dtype=np.float64).reshape(-1, 3)
        numbers = np.asarray(record["atomic_numbers"], dtype=np.int64).reshape(-1)
        cell = np.asarray(record["cell_A"], dtype=np.float64).reshape(3, 3)
        pbc = np.asarray(record["pbc"], dtype=bool).reshape(3)
    except (KeyError, TypeError, ValueError) as error:
        return f"invalid geometry arrays: {error}"
    expected_positions, expected_cell = _expected_geometry(repeat)
    if len(numbers) != 4 * repeat * repeat or not np.all(numbers == 6):
        return "atom count/species do not match the ideal C4 primitive tiling"
    if not np.all(pbc):
        return "periodic boundary condition is not enabled in all directions"
    if not np.allclose(cell, expected_cell, atol=1.0e-8):
        return "cell does not match the exact ideal-AB repeat"
    if not np.allclose(positions, expected_positions, atol=1.0e-8):
        return "positions do not match the exact ordered ideal-AB repeat"
    return None


def select_converged_lateral_size(
    records: list[dict],
    *,
    expected_repeats: list[int],
    energy_abs_tolerance_eV_per_atom: float = 2.0e-4,
    signal_fraction: float = 0.05,
) -> dict:
    expected = [int(value) for value in expected_repeats]
    if expected != [1, 2, 4]:
        return _invalid_result(expected, ["lateral gate requires exactly repeats 1,2,4"])
    errors: list[str] = []
    indexed: dict[int, dict] = {}
    for record in records:
        count = record.get("num_atoms")
        repeat = next((value for value in expected if count == 4 * value * value), None)
        if repeat is None:
            errors.append(f"unexpected atom count: {count}")
            continue
        if repeat in indexed:
            errors.append(f"duplicate lateral repeat: {repeat}")
            continue
        indexed[repeat] = record
        geometry_error = _geometry_error(record, repeat)
        if geometry_error:
            errors.append(f"repeat {repeat}: {geometry_error}")
        if record.get("valid") is not True:
            errors.append(f"repeat {repeat} artifact is not valid")
        if record.get("kmesh") != KPOINTS_BY_REPEAT[repeat]:
            errors.append(f"repeat {repeat} k-mesh does not preserve reciprocal density")
        if record.get("ismear") != 0 or not math.isclose(float(record.get("sigma_eV", float("nan"))), 0.10, abs_tol=1.0e-12):
            errors.append(f"repeat {repeat} does not use selected smearing")
        if not math.isclose(float(record.get("encut_eV", float("nan"))), 400.0, abs_tol=1.0e-9):
            errors.append(f"repeat {repeat} does not use selected ENCUT")
        if not math.isclose(float(record.get("ediff_eV", float("nan"))), 1.0e-6, abs_tol=1.0e-15):
            errors.append(f"repeat {repeat} does not use selected EDIFF")
        if record.get("lreal") is not False:
            errors.append(f"repeat {repeat} does not use LREAL=F")
        if record.get("force_label_available") is not False or record.get("stress_label_available") is not False:
            errors.append(f"repeat {repeat} unexpectedly advertises force/stress labels")
        energy = record.get("mbd_energy_eV")
        if energy is None or not math.isfinite(float(energy)):
            errors.append(f"repeat {repeat} has non-finite MBD energy")
    if set(indexed) != set(expected):
        errors.append(f"lateral repeat set mismatch: {sorted(indexed)} != {expected}")
    if errors:
        return _invalid_result(expected, errors)

    reference_repeat = expected[-1]
    reference_record = indexed[reference_repeat]
    reference_energy_per_atom = float(reference_record["mbd_energy_eV"]) / int(reference_record["num_atoms"])
    fractional_tolerance = signal_fraction * abs(reference_energy_per_atom)
    effective_tolerance = min(energy_abs_tolerance_eV_per_atom, fractional_tolerance)
    evaluated = []
    for repeat in expected:
        record = indexed[repeat]
        energy = float(record["mbd_energy_eV"])
        energy_per_atom = energy / int(record["num_atoms"])
        delta = abs(energy_per_atom - reference_energy_per_atom)
        evaluated.append(
            {
                "repeat": repeat,
                "num_atoms": int(record["num_atoms"]),
                "kmesh": KPOINTS_BY_REPEAT[repeat],
                "mbd_energy_eV": energy,
                "mbd_energy_eV_per_atom": energy_per_atom,
                "abs_delta_to_reference_eV_per_atom": delta,
                "within_tolerance": delta <= effective_tolerance,
            }
        )
    selected = None
    for index, repeat in enumerate(expected):
        if all(row["within_tolerance"] for row in evaluated[index:]):
            selected = repeat
            break
    return {
        "schema": "mace-ictc-vasp-mbd-energy-lateral-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": True,
        "artifact_errors": [],
        "pass": selected is not None,
        "expected_repeats": expected,
        "reference_repeat": reference_repeat,
        "reference_mbd_energy_eV_per_atom": reference_energy_per_atom,
        "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
        "signal_fraction": signal_fraction,
        "signal_fraction_tolerance_eV_per_atom": fractional_tolerance,
        "effective_tolerance_eV_per_atom": effective_tolerance,
        "selected_repeat": selected,
        "records": evaluated,
    }


def _parse_repeats(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-repeats", type=_parse_repeats, default=[1, 2, 4])
    parser.add_argument("--energy-abs-tolerance-eV-per-atom", type=float, default=2.0e-4)
    parser.add_argument("--signal-fraction", type=float, default=0.05)
    parser.add_argument("--fail-on-scientific-fail", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite lateral gate: {args.output}")
    records = []
    for repeat in args.expected_repeats:
        path = args.result_dir / f"r{repeat:02d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing lateral result: {path}")
        records.append(json.loads(path.read_text()))
    payload = select_converged_lateral_size(
        records,
        expected_repeats=args.expected_repeats,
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
