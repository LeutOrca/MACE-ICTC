#!/usr/bin/env python3
"""Prepare an immutable VASP MBD energy EDIFF series with LREAL disabled."""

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


EXPECTED_EDIFFS_EV = [1.0e-6, 1.0e-7]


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
    numeric = {"SIGMA": 0.10, "ENCUT": 400.0, "EDIFF": 1.0e-7}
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
    return metadata


def _replace_ediff(text: str, ediff_eV: float) -> str:
    lines = text.splitlines(keepends=True)
    matches = []
    for index, line in enumerate(lines):
        uncommented = line.split("!", 1)[0].split("#", 1)[0]
        if re.match(r"^\s*EDIFF\s*=", uncommented, flags=re.IGNORECASE):
            matches.append(index)
    if len(matches) != 1:
        raise ValueError("source INCAR must contain exactly one EDIFF assignment")
    index = matches[0]
    newline = "\n" if lines[index].endswith("\n") else ""
    lines[index] = f"EDIFF = {ediff_eV:.0e}{newline}"
    return "".join(lines)


def _ediff_tag(ediff_eV: float) -> str:
    exponent = round(-math.log10(ediff_eV))
    return f"d{exponent}"


def prepare_ediff_series(
    source_run: Path,
    output_root: Path,
    *,
    ediffs_eV: list[float],
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    normalized_ediffs = [float(value) for value in ediffs_eV]
    if normalized_ediffs != EXPECTED_EDIFFS_EV:
        raise ValueError("energy EDIFF convergence requires exactly 1e-6,1e-7")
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
    for task_index, ediff_eV in enumerate(normalized_ediffs, start=1):
        ediff_tag = _ediff_tag(ediff_eV)
        run_dir = runs_root / ediff_tag
        run_dir.mkdir()
        for filename in ("POSCAR", "KPOINTS", "POTCAR"):
            shutil.copyfile(source_run / filename, run_dir / filename)
        (run_dir / "INCAR").write_text(_replace_ediff(source_incar, ediff_eV))
        input_hashes = {
            filename: sha256(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": f"{source_metadata['name']}_{ediff_tag}",
            "scope": "energy-only-ediff-convergence",
            "label_kind": source_metadata["label_kind"],
            "reference_method": source_metadata["reference_method"],
            "reference_backend": source_metadata["reference_backend"],
            "boundary_condition": source_metadata["boundary_condition"],
            "expected_vasp_version": source_metadata["expected_vasp_version"],
            "periodic_geometry_sha256": source_metadata["periodic_geometry_sha256"],
            "num_atoms": source_metadata["num_atoms"],
            "kmesh": [4, 4, 1],
            "ismear": 0,
            "sigma_eV": 0.10,
            "encut_eV": 400.0,
            "ediff_eV": ediff_eV,
            "lreal": False,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append({
            "task_index": task_index,
            "ediff_eV": ediff_eV,
            "ediff_tag": ediff_tag,
            "run_dir": str(run_dir),
            "result_file": str(results_root / f"{ediff_tag}.json"),
        })

    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-ediff-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "expected_ediffs_eV": normalized_ediffs,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "encut_eV": 400.0,
        "lreal": False,
        "num_atoms": source_metadata["num_atoms"],
        "periodic_geometry_sha256": source_metadata["periodic_geometry_sha256"],
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("task_index", "ediff_eV", "ediff_tag", "run_dir", "result_file"),
        )
        writer.writeheader()
        writer.writerows(tasks)
    return preparation


def _parse_ediffs(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ediffs-eV", type=_parse_ediffs, default=EXPECTED_EDIFFS_EV)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_ediff_series(
        args.source_run,
        args.output_root,
        ediffs_eV=args.ediffs_eV,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
