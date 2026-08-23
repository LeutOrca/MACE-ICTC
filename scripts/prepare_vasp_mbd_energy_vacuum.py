#!/usr/bin/env python3
"""Prepare an immutable VASP MBD energy vacuum-gap series for graphene."""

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
from ase.io import read, write

from mace_ictc.dispersion_delta import periodic_geometry_sha256


EXPECTED_VACUUM_GAPS_A = [15.0, 20.0, 25.0, 30.0, 40.0]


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


def _structure_content_sha256(atoms) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(atoms.numbers, dtype=np.int64).tobytes())
    positions = np.round(
        np.asarray(atoms.positions, dtype=np.float64).reshape(-1, 3), decimals=9
    )
    inplane_cell = np.round(
        np.asarray(atoms.cell.array[:2], dtype=np.float64).reshape(2, 3), decimals=9
    )
    digest.update(positions.tobytes())
    digest.update(inplane_cell.tobytes())
    return digest.hexdigest()


def _slab_geometry(atoms) -> tuple[float, float]:
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if not np.all(atoms.pbc):
        raise ValueError("vacuum convergence source must be periodic in all directions")
    if not np.allclose(cell[:2, 2], 0.0, atol=1.0e-12):
        raise ValueError("vacuum convergence requires in-plane vectors perpendicular to z")
    if not np.allclose(cell[2, :2], 0.0, atol=1.0e-12) or cell[2, 2] <= 0.0:
        raise ValueError("vacuum convergence requires a positive axis-aligned c vector")
    z = np.asarray(atoms.positions[:, 2], dtype=np.float64)
    slab_extent_A = float(z.max() - z.min())
    if not math.isfinite(slab_extent_A) or slab_extent_A <= 0.0:
        raise ValueError("source slab has no finite positive z extent")
    return slab_extent_A, float(cell[2, 2])


def _validate_source(source_run: Path) -> tuple[dict, object, float, float]:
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
    numeric = {"SIGMA": 0.10, "ENCUT": 400.0, "EDIFF": 1.0e-6}
    for tag, expected in numeric.items():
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
    slab_extent_A, source_cell_height_A = _slab_geometry(atoms)
    return metadata, atoms, slab_extent_A, source_cell_height_A


def _vacuum_tag(vacuum_gap_A: float) -> str:
    return f"v{round(vacuum_gap_A):03d}"


def prepare_vacuum_series(
    source_run: Path,
    output_root: Path,
    *,
    vacuum_gaps_A: list[float],
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    normalized_gaps = [float(value) for value in vacuum_gaps_A]
    if normalized_gaps != EXPECTED_VACUUM_GAPS_A:
        raise ValueError("energy vacuum convergence requires exactly 15,20,25,30,40 Angstrom")
    source_metadata, source_atoms, slab_extent_A, source_cell_height_A = _validate_source(
        source_run
    )
    source_content_hash = _structure_content_sha256(source_atoms)

    output_root.mkdir(parents=True)
    runs_root = output_root / "runs"
    results_root = output_root / "results"
    logs_root = output_root / "logs"
    provenance_root = output_root / "provenance"
    for path in (runs_root, results_root, logs_root, provenance_root):
        path.mkdir()

    created_utc = datetime.now(timezone.utc).isoformat()
    tasks = []
    for task_index, vacuum_gap_A in enumerate(normalized_gaps, start=1):
        vacuum_tag = _vacuum_tag(vacuum_gap_A)
        run_dir = runs_root / vacuum_tag
        run_dir.mkdir()
        for filename in ("INCAR", "KPOINTS", "POTCAR"):
            shutil.copyfile(source_run / filename, run_dir / filename)
        atoms = source_atoms.copy()
        target_height_A = slab_extent_A + vacuum_gap_A
        if float(atoms.positions[:, 2].min()) < -1.0e-10 or float(
            atoms.positions[:, 2].max()
        ) >= target_height_A - 1.0e-10:
            raise ValueError(
                "target cell cannot contain the unchanged Cartesian z coordinates"
            )
        cell = atoms.cell.array.copy()
        cell[2] = [0.0, 0.0, target_height_A]
        atoms.set_cell(cell, scale_atoms=False)
        write(run_dir / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)
        staged_atoms = read(run_dir / "POSCAR")
        if not np.array_equal(staged_atoms.numbers, source_atoms.numbers):
            raise ValueError("staged POSCAR changed atom ordering")
        if not np.allclose(staged_atoms.positions, source_atoms.positions, atol=1.0e-9):
            raise ValueError("staged POSCAR changed Cartesian positions")
        if _structure_content_sha256(staged_atoms) != source_content_hash:
            raise ValueError("staged POSCAR changed the physical slab content")
        staged_extent_A, staged_height_A = _slab_geometry(staged_atoms)
        actual_gap_A = staged_height_A - staged_extent_A
        if not math.isclose(actual_gap_A, vacuum_gap_A, abs_tol=1.0e-9):
            raise ValueError("staged POSCAR does not realize the requested vacuum gap")
        geometry_hash = periodic_geometry_sha256(
            staged_atoms.positions,
            staged_atoms.numbers,
            staged_atoms.cell.array,
            staged_atoms.pbc,
        )
        input_hashes = {
            filename: sha256(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": f"{source_metadata['name']}_{vacuum_tag}",
            "scope": "energy-only-vacuum-convergence",
            "label_kind": source_metadata["label_kind"],
            "reference_method": source_metadata["reference_method"],
            "reference_backend": source_metadata["reference_backend"],
            "boundary_condition": source_metadata["boundary_condition"],
            "expected_vasp_version": source_metadata["expected_vasp_version"],
            "periodic_geometry_sha256": geometry_hash,
            "structure_content_sha256": source_content_hash,
            "num_atoms": source_metadata["num_atoms"],
            "kmesh": [4, 4, 1],
            "ismear": 0,
            "sigma_eV": 0.10,
            "encut_eV": 400.0,
            "ediff_eV": 1.0e-6,
            "lreal": False,
            "slab_extent_A": staged_extent_A,
            "vacuum_gap_A": actual_gap_A,
            "cell_height_A": staged_height_A,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append({
            "task_index": task_index,
            "vacuum_gap_A": actual_gap_A,
            "vacuum_tag": vacuum_tag,
            "cell_height_A": staged_height_A,
            "run_dir": str(run_dir),
            "result_file": str(results_root / f"{vacuum_tag}.json"),
        })

    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-vacuum-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "expected_vacuum_gaps_A": normalized_gaps,
        "source_slab_extent_A": slab_extent_A,
        "source_cell_height_A": source_cell_height_A,
        "structure_content_sha256": source_content_hash,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "ediff_eV": 1.0e-6,
        "lreal": False,
        "num_atoms": source_metadata["num_atoms"],
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "task_index",
                "vacuum_gap_A",
                "vacuum_tag",
                "cell_height_A",
                "run_dir",
                "result_file",
            ),
        )
        writer.writeheader()
        writer.writerows(tasks)
    return preparation


def _parse_gaps(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--vacuum-gaps-A", type=_parse_gaps, default=EXPECTED_VACUUM_GAPS_A)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_vacuum_series(
        args.source_run,
        args.output_root,
        vacuum_gaps_A=args.vacuum_gaps_A,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
