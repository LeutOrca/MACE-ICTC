#!/usr/bin/env python3
"""Evaluate VASP MBD energy convergence across a fixed k-mesh series."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def _invalid_result(expected_meshes: list[int], errors: list[str]) -> dict:
    return {
        "schema": "mace-ictc-vasp-mbd-energy-kmesh-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": False,
        "artifact_errors": errors,
        "pass": False,
        "expected_meshes": expected_meshes,
        "selected_kmesh": None,
        "records": [],
    }


def select_converged_kmesh(
    records: list[dict],
    *,
    expected_meshes: list[int],
    energy_abs_tolerance_eV_per_atom: float = 2.0e-4,
    signal_fraction: float = 0.05,
) -> dict:
    expected_meshes = [int(mesh) for mesh in expected_meshes]
    errors = []
    indexed = {}
    for record in records:
        kmesh = record.get("kmesh")
        if not isinstance(kmesh, list) or len(kmesh) != 3:
            errors.append("record has no three-dimensional kmesh")
            continue
        mesh = int(kmesh[0])
        if kmesh != [mesh, mesh, 1]:
            errors.append(f"record kmesh is not square in-plane: {kmesh}")
            continue
        if mesh in indexed:
            errors.append(f"duplicate kmesh record: {mesh}")
            continue
        indexed[mesh] = record
    if sorted(indexed) != expected_meshes:
        errors.append(
            f"kmesh set mismatch: {sorted(indexed)} != {expected_meshes}"
        )
    geometries = {record.get("periodic_geometry_sha256") for record in records}
    atom_counts = {record.get("num_atoms") for record in records}
    for mesh, record in indexed.items():
        if record.get("valid") is not True:
            errors.append(f"kmesh {mesh} artifact is not valid")
        if record.get("force_label_available") is not False:
            errors.append(f"kmesh {mesh} unexpectedly advertises force labels")
        if record.get("stress_label_available") is not False:
            errors.append(f"kmesh {mesh} unexpectedly advertises stress labels")
        energy = record.get("mbd_energy_eV")
        if energy is None or not math.isfinite(float(energy)):
            errors.append(f"kmesh {mesh} has non-finite MBD energy")
    if len(geometries) != 1 or None in geometries:
        errors.append("records do not share one audited periodic geometry")
    if len(atom_counts) != 1 or None in atom_counts:
        errors.append("records do not share one atom count")
    if errors:
        return _invalid_result(expected_meshes, errors)

    num_atoms = int(next(iter(atom_counts)))
    reference_mesh = expected_meshes[-1]
    reference_energy = float(indexed[reference_mesh]["mbd_energy_eV"])
    fractional_tolerance = signal_fraction * abs(reference_energy) / num_atoms
    effective_tolerance = min(
        energy_abs_tolerance_eV_per_atom,
        fractional_tolerance,
    )
    evaluated = []
    for mesh in expected_meshes:
        energy = float(indexed[mesh]["mbd_energy_eV"])
        delta_per_atom = abs(energy - reference_energy) / num_atoms
        evaluated.append(
            {
                "kmesh": [mesh, mesh, 1],
                "mbd_energy_eV": energy,
                "mbd_energy_eV_per_atom": energy / num_atoms,
                "abs_delta_to_reference_eV": abs(energy - reference_energy),
                "abs_delta_to_reference_eV_per_atom": delta_per_atom,
                "within_tolerance": delta_per_atom <= effective_tolerance,
            }
        )

    selected = None
    for candidate in expected_meshes[:-1]:
        tail = [row for row in evaluated if row["kmesh"][0] >= candidate]
        if all(row["within_tolerance"] for row in tail):
            selected = [candidate, candidate, 1]
            break
    return {
        "schema": "mace-ictc-vasp-mbd-energy-kmesh-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": True,
        "artifact_errors": [],
        "pass": selected is not None,
        "expected_meshes": expected_meshes,
        "reference_kmesh": [reference_mesh, reference_mesh, 1],
        "reference_mbd_energy_eV": reference_energy,
        "num_atoms": num_atoms,
        "periodic_geometry_sha256": next(iter(geometries)),
        "energy_abs_tolerance_eV_per_atom": energy_abs_tolerance_eV_per_atom,
        "signal_fraction": signal_fraction,
        "signal_fraction_tolerance_eV_per_atom": fractional_tolerance,
        "effective_tolerance_eV_per_atom": effective_tolerance,
        "selected_kmesh": selected,
        "records": evaluated,
    }


def _parse_meshes(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-meshes", type=_parse_meshes, default=[2, 3, 4, 5])
    parser.add_argument("--energy-abs-tolerance-eV-per-atom", type=float, default=2.0e-4)
    parser.add_argument("--signal-fraction", type=float, default=0.05)
    parser.add_argument("--fail-on-scientific-fail", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite k-mesh gate: {args.output}")
    records = []
    for mesh in args.expected_meshes:
        path = args.result_dir / f"k{mesh:02d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing k-mesh result: {path}")
        records.append(json.loads(path.read_text()))
    payload = select_converged_kmesh(
        records,
        expected_meshes=args.expected_meshes,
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
