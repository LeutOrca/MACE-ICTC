#!/usr/bin/env python3
"""Prepare selected-versus-tight VASP MBD joint corner checks for graphene."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

from mace_ictc.dispersion_delta import periodic_geometry_sha256


EXPECTED_CORNERS_A = [3.0, 3.35, 10.0]
CORNER_NAMES = {3.0: "near", 3.35: "equilibrium", 10.0: "long"}
PROFILES = {
    "selected": {
        "kmesh": [4, 4, 1],
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "vacuum_gap_A": 30.0,
    },
    "reference": {
        "kmesh": [5, 5, 1],
        "sigma_eV": 0.03,
        "encut_eV": 520.0,
        "ediff_eV": 1.0e-7,
        "vacuum_gap_A": 40.0,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_incar(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if line and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip().strip(".").upper()
    return values


def _validate_source(source_run: Path) -> dict:
    metadata_path = source_run / "RUN.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"source RUN.json is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema") != "mace-ictc-vasp-mbd-energy-input-v1":
        raise ValueError("source run does not use the MBD energy input schema")
    for name, expected in metadata["input_sha256"].items():
        if sha256(source_run / name) != expected:
            raise ValueError(f"source {name} hash mismatch")
    incar = _parse_incar(source_run / "INCAR")
    for tag, expected in {
        "IVDW": "202",
        "LSCSGRAD": "FALSE",
        "NSW": "0",
        "IBRION": "-1",
        "ISMEAR": "0",
        "LREAL": "FALSE",
    }.items():
        if incar.get(tag) != expected:
            raise ValueError(f"source INCAR requires {tag}={expected}")
    for tag, expected in {"SIGMA": 0.10, "ENCUT": 400.0, "EDIFF": 1.0e-6}.items():
        if not math.isclose(float(incar.get(tag, "nan")), expected, abs_tol=1.0e-15):
            raise ValueError(f"source INCAR requires selected {tag}={expected:g}")
    if metadata.get("kmesh") != [4, 4, 1]:
        raise ValueError("source RUN.json requires selected 4x4x1 k-mesh")
    atoms = read(source_run / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
    )
    if geometry_hash != metadata["periodic_geometry_sha256"]:
        raise ValueError("source POSCAR geometry hash mismatch")
    if not math.isclose(
        float(atoms.cell.array[2, 2] - np.ptp(atoms.positions[:, 2])),
        30.0,
        abs_tol=1.0e-8,
    ):
        raise ValueError("source run must carry the selected 30 Angstrom net vacuum")
    return metadata


def build_ideal_ab_supercell(
    *,
    repeat: int,
    lattice_A: float,
    interlayer_distance_A: float,
    vacuum_gap_A: float,
) -> Atoms:
    if repeat <= 0 or min(lattice_A, interlayer_distance_A, vacuum_gap_A) <= 0.0:
        raise ValueError("repeat and geometric parameters must be positive")
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    height = interlayer_distance_A + vacuum_gap_A
    lower_z = 15.0
    scaled = np.asarray(
        [
            [0.0, 0.0, lower_z / height],
            [1.0 / 3.0, 2.0 / 3.0, lower_z / height],
            [1.0 / 3.0, 2.0 / 3.0, (lower_z + interlayer_distance_A) / height],
            [2.0 / 3.0, 1.0 / 3.0, (lower_z + interlayer_distance_A) / height],
        ]
    )
    primitive = Atoms(
        "C4",
        scaled_positions=scaled,
        cell=np.asarray([a1, a2, [0.0, 0.0, height]]),
        pbc=True,
    )
    return primitive.repeat((repeat, repeat, 1))


def _write_incar(source: Path, destination: Path, profile: dict) -> None:
    replacements = {
        "SIGMA": f"{profile['sigma_eV']:.2f}",
        "ENCUT": f"{profile['encut_eV']:.0f}",
        "EDIFF": f"{profile['ediff_eV']:.0e}",
    }
    found = {key: 0 for key in replacements}
    output = []
    for raw_line in source.read_text().splitlines():
        match = re.match(r"^(\s*)([A-Za-z_]+)(\s*=).*$", raw_line)
        if match and match.group(2).upper() in replacements:
            key = match.group(2).upper()
            found[key] += 1
            output.append(f"{match.group(1)}{match.group(2)}{match.group(3)} {replacements[key]}")
        else:
            output.append(raw_line)
    if any(count != 1 for count in found.values()):
        raise ValueError(f"source INCAR replacement count mismatch: {found}")
    destination.write_text("\n".join(output) + "\n")


def _write_kpoints(path: Path, mesh: list[int], name: str) -> None:
    path.write_text(
        f"Graphene corner {name}, Gamma-centered\n0\nGamma\n"
        f"{mesh[0]} {mesh[1]} {mesh[2]}\n0 0 0\n"
    )


def prepare_corner_series(
    source_run: Path,
    output_root: Path,
    *,
    corners_A: list[float],
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    normalized = [float(value) for value in corners_A]
    if normalized != EXPECTED_CORNERS_A:
        raise ValueError("joint corner convergence requires exactly 3.0,3.35,10.0 Angstrom")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    source_metadata = _validate_source(source_run)
    output_root.mkdir(parents=True)
    for name in ("runs", "results", "logs", "provenance"):
        (output_root / name).mkdir()
    created_utc = datetime.now(timezone.utc).isoformat()
    tasks = []
    for distance_A in normalized:
        corner_name = CORNER_NAMES[distance_A]
        for profile_name, profile in PROFILES.items():
            tag = f"{corner_name}-{profile_name}"
            run_dir = output_root / "runs" / tag
            run_dir.mkdir()
            _write_incar(source_run / "INCAR", run_dir / "INCAR", profile)
            _write_kpoints(run_dir / "KPOINTS", profile["kmesh"], tag)
            shutil.copyfile(source_run / "POTCAR", run_dir / "POTCAR")
            atoms = build_ideal_ab_supercell(
                repeat=4,
                lattice_A=2.465,
                interlayer_distance_A=distance_A,
                vacuum_gap_A=profile["vacuum_gap_A"],
            )
            write(run_dir / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)
            staged = read(run_dir / "POSCAR")
            if not np.array_equal(staged.numbers, atoms.numbers):
                raise ValueError("staged POSCAR changed atom ordering")
            if not np.allclose(staged.positions, atoms.positions, atol=1.0e-8):
                raise ValueError("staged POSCAR changed ideal AB geometry")
            if not np.allclose(staged.cell.array, atoms.cell.array, atol=1.0e-8):
                raise ValueError("staged POSCAR changed the requested cell")
            geometry_hash = periodic_geometry_sha256(
                staged.positions, staged.numbers, staged.cell.array, staged.pbc
            )
            input_hashes = {
                filename: sha256(run_dir / filename)
                for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
            }
            metadata = {
                "schema": "mace-ictc-vasp-mbd-energy-input-v1",
                "name": f"ideal-ab-graphene-{tag}",
                "scope": "energy-only-corner-joint-convergence",
                "label_kind": source_metadata["label_kind"],
                "reference_method": source_metadata["reference_method"],
                "reference_backend": source_metadata["reference_backend"],
                "boundary_condition": source_metadata["boundary_condition"],
                "expected_vasp_version": source_metadata["expected_vasp_version"],
                "periodic_geometry_sha256": geometry_hash,
                "corner_name": corner_name,
                "corner_profile": profile_name,
                "interlayer_distance_A": distance_A,
                "vacuum_gap_A": profile["vacuum_gap_A"],
                "lateral_repeat": 4,
                "primitive_lattice_A": 2.465,
                "ideal_ab_tiling": True,
                "num_atoms": len(staged),
                "kmesh": profile["kmesh"],
                "ismear": 0,
                "sigma_eV": profile["sigma_eV"],
                "encut_eV": profile["encut_eV"],
                "ediff_eV": profile["ediff_eV"],
                "lreal": False,
                "input_sha256": input_hashes,
                "source_run": str(source_run),
                "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
                "source_commit": source_commit,
                "created_utc": created_utc,
            }
            (run_dir / "RUN.json").write_text(json.dumps(metadata, indent=2) + "\n")
            tasks.append(
                {
                    "task_index": len(tasks) + 1,
                    "corner_name": corner_name,
                    "profile": profile_name,
                    "tag": tag,
                    "interlayer_distance_A": distance_A,
                    "vacuum_gap_A": profile["vacuum_gap_A"],
                    "kmesh": profile["kmesh"],
                    "run_dir": str(run_dir),
                    "result_file": str(output_root / "results" / f"{tag}.json"),
                }
            )
    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-corner-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "corners_A": normalized,
        "corner_names": {str(key): value for key, value in CORNER_NAMES.items()},
        "profiles": PROFILES,
        "lateral_repeat": 4,
        "primitive_lattice_A": 2.465,
        "num_atoms": 64,
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        fields = (
            "task_index", "corner_name", "profile", "tag", "interlayer_distance_A",
            "vacuum_gap_A", "kmesh", "run_dir", "result_file",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task in tasks:
            writer.writerow({**task, "kmesh": "x".join(str(value) for value in task["kmesh"])})
    return preparation


def _parse_corners(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--corners-A", type=_parse_corners, default=EXPECTED_CORNERS_A)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_corner_series(
        args.source_run,
        args.output_root,
        corners_A=args.corners_A,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
