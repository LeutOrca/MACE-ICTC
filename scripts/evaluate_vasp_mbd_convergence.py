#!/usr/bin/env python3
"""Select the smallest Graphene MBD@rsSCS k mesh that passes delta gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def select_converged_mesh(
    records: list[dict],
    *,
    num_atoms: int,
    maximum_energy_error_eV_per_atom: float = 1.0e-3,
    maximum_force_error_eV_A: float = 5.0e-3,
    maximum_normal_force_error_eV_A: float = 5.0e-3,
) -> dict:
    if num_atoms <= 0 or not records:
        raise ValueError("convergence audit requires atoms and result records")
    ordered = sorted(records, key=lambda record: int(record["kmesh"][0]))
    if any(not bool(record.get("valid")) for record in ordered):
        raise ValueError("all convergence calculations must be valid")
    if len({tuple(record["kmesh"]) for record in ordered}) != len(ordered):
        raise ValueError("convergence meshes must be unique")
    reference = ordered[-1]
    reference_force = np.asarray(reference["delta_forces_eV_A"], dtype=float)
    rows = []
    for record in ordered:
        force = np.asarray(record["delta_forces_eV_A"], dtype=float)
        if force.shape != reference_force.shape:
            raise ValueError("force arrays differ across convergence meshes")
        energy_error = abs(
            float(record["delta_energy_eV"]) - float(reference["delta_energy_eV"])
        ) / num_atoms
        force_error = float(np.max(np.abs(force - reference_force)))
        normal_error = abs(
            float(record["normal_antisymmetric_delta_fz_eV_A"])
            - float(reference["normal_antisymmetric_delta_fz_eV_A"])
        )
        passed = bool(
            energy_error <= maximum_energy_error_eV_per_atom
            and force_error <= maximum_force_error_eV_A
            and normal_error <= maximum_normal_force_error_eV_A
        )
        rows.append({
            "kmesh": record["kmesh"],
            "fft_grid": record["fft_grid"],
            "delta_energy_error_eV_per_atom": energy_error,
            "delta_force_max_abs_error_eV_A": force_error,
            "normal_force_abs_error_eV_A": normal_error,
            "pass": passed,
        })
    passing = [row for row in rows if row["pass"]]
    selected = passing[0]["kmesh"] if passing else None
    return {
        "pass": bool(passing),
        "selected_kmesh": selected,
        "reference_kmesh": reference["kmesh"],
        "thresholds": {
            "maximum_energy_error_eV_per_atom": maximum_energy_error_eV_per_atom,
            "maximum_force_error_eV_A": maximum_force_error_eV_A,
            "maximum_normal_force_error_eV_A": maximum_normal_force_error_eV_A,
        },
        "meshes": rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--num-atoms", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--energy-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--force-tolerance", type=float, default=5.0e-3)
    parser.add_argument("--normal-force-tolerance", type=float, default=5.0e-3)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite convergence audit: {args.output}")
    records = [json.loads(path.read_text()) for path in args.result]
    report = select_converged_mesh(
        records,
        num_atoms=args.num_atoms,
        maximum_energy_error_eV_per_atom=args.energy_tolerance,
        maximum_force_error_eV_A=args.force_tolerance,
        maximum_normal_force_error_eV_A=args.normal_force_tolerance,
    )
    report.update({
        "schema": "mace-ictc-vasp-mbd-rsscs-kpoint-convergence-v1",
        "result_files": [str(path.resolve()) for path in args.result],
        "num_atoms": args.num_atoms,
        "important": "production PBE and MBD must share the selected mesh and all common settings",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "pass": report["pass"],
        "selected_kmesh": report["selected_kmesh"],
        "reference_kmesh": report["reference_kmesh"],
    }, indent=2))
    if not report["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
