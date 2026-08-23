#!/usr/bin/env python3
"""Evaluate VASP MBD energy convergence across a graphene vacuum-gap series."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _vacuum_key(value: float) -> str:
    return f"{float(value):.8f}"


def _vacuum_tag(value: float) -> str:
    return f"v{round(float(value)):03d}"


def _physical_slab_hash(record: dict) -> str:
    positions = np.round(
        np.asarray(record["positions_A"], dtype=np.float64).reshape(-1, 3), decimals=9
    )
    numbers = np.asarray(record["atomic_numbers"], dtype=np.int64).reshape(-1)
    cell = np.round(
        np.asarray(record["cell_A"], dtype=np.float64).reshape(3, 3), decimals=9
    )
    digest = hashlib.sha256()
    digest.update(numbers.tobytes())
    digest.update(positions.tobytes())
    digest.update(cell[:2].tobytes())
    return digest.hexdigest()


def _record_vacuum_geometry(record: dict) -> tuple[float, float, float]:
    positions = np.asarray(record["positions_A"], dtype=np.float64).reshape(-1, 3)
    cell = np.asarray(record["cell_A"], dtype=np.float64).reshape(3, 3)
    if not np.allclose(cell[:2, 2], 0.0, atol=1.0e-10):
        raise ValueError("in-plane vectors are not perpendicular to z")
    if not np.allclose(cell[2, :2], 0.0, atol=1.0e-10) or cell[2, 2] <= 0.0:
        raise ValueError("c vector is not positive and axis-aligned")
    slab_extent_A = float(positions[:, 2].max() - positions[:, 2].min())
    cell_height_A = float(cell[2, 2])
    return cell_height_A - slab_extent_A, slab_extent_A, cell_height_A


def _invalid_result(expected_vacuum_gaps_A: list[float], errors: list[str]) -> dict:
    return {
        "schema": "mace-ictc-vasp-mbd-energy-vacuum-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": False,
        "artifact_errors": errors,
        "pass": False,
        "expected_vacuum_gaps_A": expected_vacuum_gaps_A,
        "selected_vacuum_gap_A": None,
        "records": [],
    }


def select_converged_vacuum(
    records: list[dict],
    *,
    expected_vacuum_gaps_A: list[float],
    energy_abs_tolerance_eV_per_atom: float = 2.0e-4,
    signal_fraction: float = 0.05,
) -> dict:
    expected_gaps = [float(value) for value in expected_vacuum_gaps_A]
    errors: list[str] = []
    indexed: dict[str, dict] = {}
    physical_hashes = set()
    periodic_hashes = set()
    atom_counts = set()
    for record in records:
        try:
            vacuum_gap_A, slab_extent_A, cell_height_A = _record_vacuum_geometry(record)
            physical_hashes.add(_physical_slab_hash(record))
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"record has invalid slab geometry: {error}")
            continue
        key = _vacuum_key(vacuum_gap_A)
        if key in indexed:
            errors.append(f"duplicate vacuum record: {vacuum_gap_A:g} Angstrom")
            continue
        indexed[key] = record
        record["_audited_vacuum_gap_A"] = vacuum_gap_A
        record["_audited_slab_extent_A"] = slab_extent_A
        record["_audited_cell_height_A"] = cell_height_A
        atom_counts.add(record.get("num_atoms"))
        periodic_hashes.add(record.get("periodic_geometry_sha256"))
    expected_keys = [_vacuum_key(value) for value in expected_gaps]
    if set(indexed) != set(expected_keys):
        errors.append(f"vacuum set mismatch: {sorted(indexed)} != {sorted(expected_keys)}")
    for key, record in indexed.items():
        vacuum_gap_A = float(record["_audited_vacuum_gap_A"])
        if record.get("valid") is not True:
            errors.append(f"vacuum {vacuum_gap_A:g} artifact is not valid")
        if record.get("kmesh") != [4, 4, 1]:
            errors.append(f"vacuum {vacuum_gap_A:g} does not use 4x4x1 k-mesh")
        if record.get("ismear") != 0 or not math.isclose(
            float(record.get("sigma_eV", float("nan"))), 0.10, abs_tol=1.0e-12
        ):
            errors.append(f"vacuum {vacuum_gap_A:g} does not use selected smearing")
        if not math.isclose(
            float(record.get("encut_eV", float("nan"))), 400.0, abs_tol=1.0e-9
        ):
            errors.append(f"vacuum {vacuum_gap_A:g} does not use selected ENCUT")
        if not math.isclose(
            float(record.get("ediff_eV", float("nan"))), 1.0e-6, abs_tol=1.0e-15
        ):
            errors.append(f"vacuum {vacuum_gap_A:g} does not use selected EDIFF")
        if record.get("lreal") is not False:
            errors.append(f"vacuum {vacuum_gap_A:g} does not use LREAL=F")
        if record.get("force_label_available") is not False:
            errors.append(f"vacuum {vacuum_gap_A:g} unexpectedly advertises force labels")
        if record.get("stress_label_available") is not False:
            errors.append(f"vacuum {vacuum_gap_A:g} unexpectedly advertises stress labels")
        energy = record.get("mbd_energy_eV")
        if energy is None or not math.isfinite(float(energy)):
            errors.append(f"vacuum {vacuum_gap_A:g} has non-finite MBD energy")
    if len(physical_hashes) != 1:
        errors.append("records do not preserve one ordered physical slab")
    if len(atom_counts) != 1 or None in atom_counts:
        errors.append("records do not share one atom count")
    if len(periodic_hashes) != len(expected_gaps) or None in periodic_hashes:
        errors.append("records do not carry distinct periodic geometry hashes")
    if errors:
        return _invalid_result(expected_gaps, errors)

    num_atoms = int(next(iter(atom_counts)))
    reference_gap = expected_gaps[-1]
    reference_energy = float(indexed[_vacuum_key(reference_gap)]["mbd_energy_eV"])
    fractional_tolerance = signal_fraction * abs(reference_energy) / num_atoms
    effective_tolerance = min(energy_abs_tolerance_eV_per_atom, fractional_tolerance)
    evaluated = []
    for gap in expected_gaps:
        record = indexed[_vacuum_key(gap)]
        energy = float(record["mbd_energy_eV"])
        delta_per_atom = abs(energy - reference_energy) / num_atoms
        evaluated.append({
            "vacuum_gap_A": gap,
            "cell_height_A": float(record["_audited_cell_height_A"]),
            "slab_extent_A": float(record["_audited_slab_extent_A"]),
            "mbd_energy_eV": energy,
            "mbd_energy_eV_per_atom": energy / num_atoms,
            "abs_delta_to_reference_eV": abs(energy - reference_energy),
            "abs_delta_to_reference_eV_per_atom": delta_per_atom,
            "within_tolerance": delta_per_atom <= effective_tolerance,
        })
    selected = None
    for index, gap in enumerate(expected_gaps):
        if all(row["within_tolerance"] for row in evaluated[index:]):
            selected = gap
            break
    return {
        "schema": "mace-ictc-vasp-mbd-energy-vacuum-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": True,
        "artifact_errors": [],
        "pass": selected is not None,
        "expected_vacuum_gaps_A": expected_gaps,
        "reference_vacuum_gap_A": reference_gap,
        "reference_mbd_energy_eV": reference_energy,
        "num_atoms": num_atoms,
        "physical_slab_sha256": next(iter(physical_hashes)),
        "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
        "signal_fraction": signal_fraction,
        "signal_fraction_tolerance_eV_per_atom": fractional_tolerance,
        "effective_tolerance_eV_per_atom": effective_tolerance,
        "selected_vacuum_gap_A": selected,
        "records": evaluated,
    }


def _parse_gaps(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-vacuum-gaps-A", type=_parse_gaps, default=[15, 20, 25, 30, 40]
    )
    parser.add_argument("--energy-abs-tolerance-eV-per-atom", type=float, default=2.0e-4)
    parser.add_argument("--signal-fraction", type=float, default=0.05)
    parser.add_argument("--fail-on-scientific-fail", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite vacuum gate: {args.output}")
    records = []
    for gap in args.expected_vacuum_gaps_A:
        path = args.result_dir / f"{_vacuum_tag(gap)}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing vacuum result: {path}")
        records.append(json.loads(path.read_text()))
    payload = select_converged_vacuum(
        records,
        expected_vacuum_gaps_A=args.expected_vacuum_gaps_A,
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
