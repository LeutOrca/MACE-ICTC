#!/usr/bin/env python3
"""Prepare and evaluate a paired VASP MBD interlayer finite difference."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

from mace_ictc.dispersion_delta import periodic_geometry_sha256


INPUT_NAMES = ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
METHODS = ("pbe", "mbd-rsscs")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _method_hash(
    incar: str, poscar_hash: str, kpoints_hash: str, potcar_hash: str
) -> str:
    payload = {
        "incar": incar,
        "poscar_sha256": poscar_hash,
        "kpoints_sha256": kpoints_hash,
        "potcar_sha256": potcar_hash,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def displace_interlayer_distance(
    atoms: Atoms, distance_change_A: float
) -> tuple[Atoms, dict]:
    """Change the mean layer separation with a fixed cell and center of mass."""

    if not math.isfinite(distance_change_A) or distance_change_A == 0.0:
        raise ValueError("distance change must be finite and nonzero")
    displaced = atoms.copy()
    z = np.asarray(atoms.positions[:, 2], dtype=float)
    upper = z > np.median(z)
    lower = ~upper
    if upper.sum() != lower.sum() or upper.sum() == 0:
        raise ValueError("finite difference requires two equal nonempty layers")
    old_distance = float(z[upper].mean() - z[lower].mean())
    displaced.positions[upper, 2] += 0.5 * distance_change_A
    displaced.positions[lower, 2] -= 0.5 * distance_change_A
    new_z = displaced.positions[:, 2]
    new_distance = float(new_z[upper].mean() - new_z[lower].mean())
    center_shift = float(new_z.mean() - z.mean())
    if not np.isclose(new_distance - old_distance, distance_change_A, atol=1.0e-12):
        raise ValueError("interlayer displacement did not produce the requested distance")
    if not np.isclose(center_shift, 0.0, atol=1.0e-12):
        raise ValueError("interlayer displacement moved the bilayer center")
    return displaced, {
        "atoms_per_layer": int(upper.sum()),
        "original_mean_layer_distance_A": old_distance,
        "displaced_mean_layer_distance_A": new_distance,
        "distance_change_A": float(distance_change_A),
        "center_shift_A": 0.0,
        "coordinate_contract": "upper +delta/2; lower -delta/2; fixed cell",
    }


def _prepare_case(
    base_pair_dir: Path,
    output_root: Path,
    base_record: dict,
    *,
    distance_change_A: float,
    label: str,
    pair_index: int,
) -> tuple[dict, list[dict]]:
    case_name = f"{base_record['name']}_{label}"
    mesh = int(base_record["kmesh"][0])
    pair_dir = output_root / "runs" / case_name / f"k{mesh:02d}"
    source_atoms = read(base_pair_dir / "pbe" / "POSCAR")
    displaced, displacement = displace_interlayer_distance(
        source_atoms, distance_change_A
    )
    method_payloads: dict[str, dict] = {}
    for method in METHODS:
        source_run = base_pair_dir / method
        run_dir = pair_dir / method
        run_dir.mkdir(parents=True, exist_ok=False)
        for name in ("INCAR", "KPOINTS", "POTCAR"):
            shutil.copy2(source_run / name, run_dir / name)
        if method == "pbe":
            write(
                run_dir / "POSCAR",
                displaced,
                format="vasp",
                direct=True,
                sort=False,
                vasp5=True,
            )
        else:
            shutil.copy2(pair_dir / "pbe" / "POSCAR", run_dir / "POSCAR")
        hashes = {name: sha256(run_dir / name) for name in INPUT_NAMES}
        incar = (run_dir / "INCAR").read_text()
        method_payloads[method] = {
            "run_dir": str(run_dir.resolve()),
            "input_sha256": hashes,
            "method_settings_sha256": _method_hash(
                incar,
                hashes["POSCAR"],
                hashes["KPOINTS"],
                hashes["POTCAR"],
            ),
        }
    for name in ("POSCAR", "KPOINTS", "POTCAR"):
        if (
            method_payloads["pbe"]["input_sha256"][name]
            != method_payloads["mbd-rsscs"]["input_sha256"][name]
        ):
            raise ValueError(f"paired {name} files are not byte-identical")
    serialized_atoms = read(pair_dir / "pbe" / "POSCAR")
    record = copy.deepcopy(base_record)
    record.update(
        {
            "pair_index": pair_index,
            "name": case_name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "periodic_geometry_sha256": periodic_geometry_sha256(
                serialized_atoms.positions,
                serialized_atoms.numbers,
                serialized_atoms.cell.array,
                serialized_atoms.pbc,
            ),
            "existing_pbe_result": None,
            "existing_pbe_result_sha256": None,
            "existing_pbe_reuse_eligible": False,
            "existing_pbe_reuse_reason": "displaced geometry requires a paired PBE run",
            "methods": method_payloads,
            "finite_difference": displacement,
        }
    )
    for method in METHODS:
        (Path(method_payloads[method]["run_dir"]) / "PAIR.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
    tasks = [
        {
            "task_index": 0,
            "name": case_name,
            "mesh": mesh,
            "method": method,
            "run_dir": method_payloads[method]["run_dir"],
        }
        for method in METHODS
    ]
    return record, tasks


def prepare_finite_difference(
    base_pair_root: Path,
    center_result: Path,
    output_root: Path,
    *,
    step_A: float,
) -> dict:
    if not math.isfinite(step_A) or step_A <= 0.0:
        raise ValueError("finite-difference step must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    center = json.loads(center_result.read_text())
    if center.get("valid") is not True:
        raise ValueError("center paired result is not valid")
    center_name = str(center["name"])
    mesh = int(center["kmesh"][0])
    base_pair_dir = base_pair_root / "runs" / center_name / f"k{mesh:02d}"
    base_record = json.loads((base_pair_dir / "pbe" / "PAIR.json").read_text())
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    tasks: list[dict] = []
    for pair_index, (delta, label) in enumerate(
        ((-step_A, f"dm{step_A:.2f}"), (step_A, f"dp{step_A:.2f}")), start=1
    ):
        record, case_tasks = _prepare_case(
            base_pair_dir,
            output_root,
            base_record,
            distance_change_A=delta,
            label=label,
            pair_index=pair_index,
        )
        records.append(record)
        for task in case_tasks:
            task["task_index"] = len(tasks) + 1
            tasks.append(task)
    manifest = {
        "schema": "mace-ictc-vasp-mbd-rsscs-finite-difference-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_pair_root": str(base_pair_root.resolve()),
        "center_result": str(center_result.resolve()),
        "center_result_sha256": sha256(center_result),
        "output_root": str(output_root.resolve()),
        "step_A": step_A,
        "maximum_relative_error": 0.02,
        "pairs": records,
        "tasks": tasks,
    }
    (output_root / "pair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("task_index", "name", "mesh", "method", "run_dir")
        )
        writer.writeheader()
        writer.writerows(tasks)
    return manifest


def evaluate_finite_difference(
    minus: dict,
    center: dict,
    plus: dict,
    *,
    step_A: float,
    maximum_relative_error: float,
) -> dict:
    if step_A <= 0.0 or maximum_relative_error < 0.0:
        raise ValueError("step and tolerance must be nonnegative with a positive step")
    if any(record.get("valid") is not True for record in (minus, center, plus)):
        raise ValueError("all three paired results must be valid")
    atom_counts = {len(record["atomic_numbers"]) for record in (minus, center, plus)}
    if len(atom_counts) != 1:
        raise ValueError("finite-difference result atom counts differ")
    num_atoms = atom_counts.pop()
    if num_atoms == 0 or num_atoms % 2:
        raise ValueError("finite difference requires two equal nonempty layers")
    atoms_per_layer = num_atoms // 2
    finite_difference_force = -(
        float(plus["delta_energy_eV"]) - float(minus["delta_energy_eV"])
    ) / (2.0 * step_A)
    center_layer_force = atoms_per_layer * float(
        center["normal_antisymmetric_delta_fz_eV_A"]
    )
    absolute_error = abs(finite_difference_force - center_layer_force)
    scale = max(abs(finite_difference_force), abs(center_layer_force), 1.0e-15)
    relative_error = absolute_error / scale
    return {
        "schema": "mace-ictc-vasp-mbd-rsscs-finite-difference-gate-v1",
        "pass": bool(relative_error <= maximum_relative_error),
        "step_A": step_A,
        "maximum_relative_error": maximum_relative_error,
        "num_atoms": num_atoms,
        "atoms_per_layer": atoms_per_layer,
        "minus_delta_energy_eV": float(minus["delta_energy_eV"]),
        "center_delta_energy_eV": float(center["delta_energy_eV"]),
        "plus_delta_energy_eV": float(plus["delta_energy_eV"]),
        "finite_difference_force_eV_A": finite_difference_force,
        "center_normal_force_mean_eV_A": float(
            center["normal_antisymmetric_delta_fz_eV_A"]
        ),
        "center_layer_force_eV_A": center_layer_force,
        "absolute_error_eV_A": absolute_error,
        "relative_error": relative_error,
        "force_contract": "-d(delta_E)/dd versus atoms_per_layer * antisymmetric mean delta_Fz",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--base-pair-root", type=Path, required=True)
    prepare.add_argument("--center-result", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, required=True)
    prepare.add_argument("--step", type=float, default=0.01)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--minus-result", type=Path, required=True)
    evaluate.add_argument("--center-result", type=Path, required=True)
    evaluate.add_argument("--plus-result", type=Path, required=True)
    evaluate.add_argument("--step", type=float, default=0.01)
    evaluate.add_argument("--maximum-relative-error", type=float, default=0.02)
    evaluate.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "prepare":
        manifest = prepare_finite_difference(
            args.base_pair_root.resolve(),
            args.center_result.resolve(),
            args.output_root.resolve(),
            step_A=args.step,
        )
        print(
            json.dumps(
                {
                    "output_root": manifest["output_root"],
                    "pairs": len(manifest["pairs"]),
                    "tasks": len(manifest["tasks"]),
                    "step_A": manifest["step_A"],
                },
                indent=2,
            )
        )
        return
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite finite-difference gate: {args.output}")
    records = [
        json.loads(path.read_text())
        for path in (args.minus_result, args.center_result, args.plus_result)
    ]
    report = evaluate_finite_difference(
        *records,
        step_A=args.step,
        maximum_relative_error=args.maximum_relative_error,
    )
    report.update(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "minus_result": str(args.minus_result.resolve()),
            "center_result": str(args.center_result.resolve()),
            "plus_result": str(args.plus_result.resolve()),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
