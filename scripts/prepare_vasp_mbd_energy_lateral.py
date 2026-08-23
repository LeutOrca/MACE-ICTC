#!/usr/bin/env python3
"""Prepare exact ideal-AB graphene supercells for MBD lateral convergence."""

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


EXPECTED_REPEATS = [1, 2, 4]
KPOINTS_BY_REPEAT = {1: [16, 16, 1], 2: [8, 8, 1], 4: [4, 4, 1]}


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
        actual = sha256(source_run / name)
        if actual != expected:
            raise ValueError(f"source {name} hash mismatch: {actual} != {expected}")
    incar = _parse_incar(source_run / "INCAR")
    required = {
        "IVDW": "202",
        "LSCSGRAD": "FALSE",
        "NSW": "0",
        "IBRION": "-1",
        "ISMEAR": "0",
        "LREAL": "FALSE",
    }
    for tag, expected in required.items():
        if incar.get(tag) != expected:
            raise ValueError(f"source INCAR requires {tag}={expected}")
    for tag, expected in {"SIGMA": 0.10, "ENCUT": 400.0, "EDIFF": 1.0e-6}.items():
        if not math.isclose(float(incar.get(tag, "nan")), expected, abs_tol=1.0e-15):
            raise ValueError(f"source INCAR requires selected {tag}={expected:g}")
    if metadata.get("kmesh") != [4, 4, 1]:
        raise ValueError("source RUN.json requires selected 4x4x1 k-mesh")
    source_atoms = read(source_run / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        source_atoms.positions,
        source_atoms.numbers,
        source_atoms.cell.array,
        source_atoms.pbc,
    )
    if geometry_hash != metadata["periodic_geometry_sha256"]:
        raise ValueError("source POSCAR geometry hash mismatch")
    z_extent = float(np.ptp(source_atoms.positions[:, 2]))
    net_vacuum = float(source_atoms.cell.array[2, 2]) - z_extent
    if not math.isclose(net_vacuum, 30.0, abs_tol=1.0e-8):
        raise ValueError("source run must carry the selected 30 Angstrom net vacuum")
    return metadata


def build_ideal_ab_primitive(
    *,
    lattice_A: float,
    interlayer_distance_A: float,
    vacuum_gap_A: float,
) -> Atoms:
    if lattice_A <= 0.0 or interlayer_distance_A <= 0.0 or vacuum_gap_A <= 0.0:
        raise ValueError("lattice, interlayer distance, and vacuum must be positive")
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    cell_height_A = interlayer_distance_A + vacuum_gap_A
    # Honeycomb B site is (1/3, 2/3).  Translating the upper layer by this
    # vector puts one upper-layer atom directly above the lower-layer B site.
    scaled = np.asarray(
        [
            [0.0, 0.0, 15.0 / cell_height_A],
            [1.0 / 3.0, 2.0 / 3.0, 15.0 / cell_height_A],
            [1.0 / 3.0, 2.0 / 3.0, (15.0 + interlayer_distance_A) / cell_height_A],
            [2.0 / 3.0, 1.0 / 3.0, (15.0 + interlayer_distance_A) / cell_height_A],
        ],
        dtype=np.float64,
    )
    cell = np.asarray([a1, a2, [0.0, 0.0, cell_height_A]], dtype=np.float64)
    return Atoms("C4", scaled_positions=scaled, cell=cell, pbc=True)


def _write_kpoints(path: Path, repeat: int, mesh: list[int]) -> None:
    path.write_text(
        f"Ideal AB graphene {repeat}x{repeat}, Gamma-centered\n"
        "0\nGamma\n"
        f"{mesh[0]} {mesh[1]} {mesh[2]}\n"
        "0 0 0\n"
    )


def prepare_lateral_series(
    source_run: Path,
    output_root: Path,
    *,
    repeats: list[int],
    primitive_lattice_A: float,
    interlayer_distance_A: float,
    vacuum_gap_A: float,
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    normalized_repeats = [int(value) for value in repeats]
    if normalized_repeats != EXPECTED_REPEATS:
        raise ValueError("energy lateral convergence requires exactly 1,2,4 repeats")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    source_metadata = _validate_source(source_run)
    primitive = build_ideal_ab_primitive(
        lattice_A=float(primitive_lattice_A),
        interlayer_distance_A=float(interlayer_distance_A),
        vacuum_gap_A=float(vacuum_gap_A),
    )
    primitive_hash = periodic_geometry_sha256(
        primitive.positions, primitive.numbers, primitive.cell.array, primitive.pbc
    )

    output_root.mkdir(parents=True)
    for name in ("runs", "results", "logs", "provenance"):
        (output_root / name).mkdir()
    created_utc = datetime.now(timezone.utc).isoformat()
    tasks = []
    for task_index, repeat in enumerate(normalized_repeats, start=1):
        tag = f"r{repeat:02d}"
        run_dir = output_root / "runs" / tag
        run_dir.mkdir()
        for filename in ("INCAR", "POTCAR"):
            shutil.copyfile(source_run / filename, run_dir / filename)
        kmesh = KPOINTS_BY_REPEAT[repeat]
        _write_kpoints(run_dir / "KPOINTS", repeat, kmesh)
        atoms = primitive.repeat((repeat, repeat, 1))
        write(run_dir / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)
        staged = read(run_dir / "POSCAR")
        if not np.array_equal(staged.numbers, atoms.numbers):
            raise ValueError("staged POSCAR changed atom ordering")
        if not np.allclose(staged.positions, atoms.positions, atol=1.0e-8):
            raise ValueError("staged POSCAR changed ideal tiled coordinates")
        if not np.allclose(staged.cell.array, atoms.cell.array, atol=1.0e-8):
            raise ValueError("staged POSCAR changed ideal tiled cell")
        geometry_hash = periodic_geometry_sha256(
            staged.positions, staged.numbers, staged.cell.array, staged.pbc
        )
        input_hashes = {
            filename: sha256(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": f"ideal-ab-graphene-{tag}",
            "scope": "energy-only-lateral-size-convergence",
            "label_kind": source_metadata["label_kind"],
            "reference_method": source_metadata["reference_method"],
            "reference_backend": source_metadata["reference_backend"],
            "boundary_condition": source_metadata["boundary_condition"],
            "expected_vasp_version": source_metadata["expected_vasp_version"],
            "periodic_geometry_sha256": geometry_hash,
            "ideal_ab_primitive_sha256": primitive_hash,
            "ideal_ab_tiling": True,
            "primitive_lattice_A": float(primitive_lattice_A),
            "interlayer_distance_A": float(interlayer_distance_A),
            "vacuum_gap_A": float(vacuum_gap_A),
            "lateral_repeat": repeat,
            "num_atoms": len(staged),
            "kmesh": kmesh,
            "ismear": 0,
            "sigma_eV": 0.10,
            "encut_eV": 400.0,
            "ediff_eV": 1.0e-6,
            "lreal": False,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append(
            {
                "task_index": task_index,
                "repeat": repeat,
                "repeat_tag": tag,
                "num_atoms": len(staged),
                "kmesh": kmesh,
                "run_dir": str(run_dir),
                "result_file": str(output_root / "results" / f"{tag}.json"),
            }
        )

    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-lateral-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "expected_repeats": normalized_repeats,
        "kmesh_by_repeat": {str(key): value for key, value in KPOINTS_BY_REPEAT.items()},
        "num_atoms_by_repeat": {str(value): 4 * value * value for value in normalized_repeats},
        "primitive_lattice_A": float(primitive_lattice_A),
        "interlayer_distance_A": float(interlayer_distance_A),
        "vacuum_gap_A": float(vacuum_gap_A),
        "ideal_ab_primitive_sha256": primitive_hash,
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "lreal": False,
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("task_index", "repeat", "repeat_tag", "num_atoms", "kmesh", "run_dir", "result_file"),
        )
        writer.writeheader()
        for task in tasks:
            writer.writerow({**task, "kmesh": "x".join(str(value) for value in task["kmesh"])})
    return preparation


def _parse_repeats(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repeats", type=_parse_repeats, default=EXPECTED_REPEATS)
    parser.add_argument("--primitive-lattice-A", type=float, default=2.465)
    parser.add_argument("--interlayer-distance-A", type=float, default=4.5)
    parser.add_argument("--vacuum-gap-A", type=float, default=30.0)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_lateral_series(
        args.source_run,
        args.output_root,
        repeats=args.repeats,
        primitive_lattice_A=args.primitive_lattice_A,
        interlayer_distance_A=args.interlayer_distance_A,
        vacuum_gap_A=args.vacuum_gap_A,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
