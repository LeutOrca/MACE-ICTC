#!/usr/bin/env python3
"""Prepare an immutable VASP MBD energy smearing series."""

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

from ase.io import read

from mace_ictc.dispersion_delta import periodic_geometry_sha256


EXPECTED_SIGMAS = [0.10, 0.05, 0.03]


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
    }
    for tag, expected in required.items():
        if incar.get(tag) != expected:
            raise ValueError(f"source INCAR requires {tag}={expected}")
    if not math.isclose(float(incar.get("SIGMA", "nan")), 0.10, abs_tol=1.0e-12):
        raise ValueError("source INCAR requires SIGMA=0.10")
    if metadata.get("kmesh") != [4, 4, 1]:
        raise ValueError("source RUN.json requires the selected 4x4x1 k-mesh")
    atoms = read(source_run / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
    )
    if geometry_hash != metadata["periodic_geometry_sha256"]:
        raise ValueError("source POSCAR geometry hash mismatch")
    return metadata


def _replace_sigma(text: str, sigma_eV: float) -> str:
    lines = text.splitlines(keepends=True)
    matches = []
    for index, line in enumerate(lines):
        uncommented = line.split("!", 1)[0].split("#", 1)[0]
        if re.match(r"^\s*SIGMA\s*=", uncommented, flags=re.IGNORECASE):
            matches.append(index)
    if len(matches) != 1:
        raise ValueError("source INCAR must contain exactly one SIGMA assignment")
    index = matches[0]
    newline = "\n" if lines[index].endswith("\n") else ""
    lines[index] = f"SIGMA = {sigma_eV:g}{newline}"
    return "".join(lines)


def _sigma_tag(sigma_eV: float) -> str:
    return f"s{round(100 * sigma_eV):03d}"


def prepare_smearing_series(
    source_run: Path,
    output_root: Path,
    *,
    sigmas: list[float],
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    normalized_sigmas = [float(value) for value in sigmas]
    if normalized_sigmas != EXPECTED_SIGMAS:
        raise ValueError("energy smearing convergence requires exactly 0.10,0.05,0.03")
    source_metadata = _validate_source(source_run)

    output_root.mkdir(parents=True)
    runs_root = output_root / "runs"
    results_root = output_root / "results"
    logs_root = output_root / "logs"
    provenance_root = output_root / "provenance"
    for path in (runs_root, results_root, logs_root, provenance_root):
        path.mkdir()

    created_utc = datetime.now(timezone.utc).isoformat()
    source_incar = (source_run / "INCAR").read_text()
    tasks = []
    for task_index, sigma_eV in enumerate(normalized_sigmas, start=1):
        sigma_tag = _sigma_tag(sigma_eV)
        run_dir = runs_root / sigma_tag
        run_dir.mkdir()
        for filename in ("POSCAR", "KPOINTS", "POTCAR"):
            shutil.copyfile(source_run / filename, run_dir / filename)
        (run_dir / "INCAR").write_text(_replace_sigma(source_incar, sigma_eV))
        input_hashes = {
            filename: sha256(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": f"{source_metadata['name']}_{sigma_tag}",
            "scope": "energy-only-smearing-convergence",
            "label_kind": source_metadata["label_kind"],
            "reference_method": source_metadata["reference_method"],
            "reference_backend": source_metadata["reference_backend"],
            "boundary_condition": source_metadata["boundary_condition"],
            "expected_vasp_version": source_metadata["expected_vasp_version"],
            "periodic_geometry_sha256": source_metadata["periodic_geometry_sha256"],
            "num_atoms": source_metadata["num_atoms"],
            "kmesh": [4, 4, 1],
            "ismear": 0,
            "sigma_eV": sigma_eV,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append({
            "task_index": task_index,
            "sigma_eV": sigma_eV,
            "sigma_tag": sigma_tag,
            "run_dir": str(run_dir),
            "result_file": str(results_root / f"{sigma_tag}.json"),
        })

    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-smearing-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "expected_sigmas_eV": normalized_sigmas,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "num_atoms": source_metadata["num_atoms"],
        "periodic_geometry_sha256": source_metadata["periodic_geometry_sha256"],
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("task_index", "sigma_eV", "sigma_tag", "run_dir", "result_file"),
        )
        writer.writeheader()
        writer.writerows(tasks)
    return preparation


def _parse_sigmas(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sigmas", type=_parse_sigmas, default=EXPECTED_SIGMAS)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_smearing_series(
        args.source_run,
        args.output_root,
        sigmas=args.sigmas,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
