#!/usr/bin/env python3
"""Prepare an immutable VASP MBD energy ENCUT series from POTCAR ENMAX."""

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


EXPECTED_FACTORS = [1.0, 1.2, 1.3]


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


def _potcar_enmax(path: Path) -> float:
    values = re.findall(
        r"\bENMAX\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
        path.read_text(errors="replace"),
        flags=re.IGNORECASE,
    )
    if not values:
        raise ValueError("POTCAR does not contain ENMAX")
    parsed = [float(value) for value in values]
    if any(not math.isfinite(value) or value <= 0.0 for value in parsed):
        raise ValueError("POTCAR contains invalid ENMAX")
    return max(parsed)


def _validate_source(source_run: Path) -> tuple[dict, float]:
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
        raise ValueError("source INCAR requires selected SIGMA=0.10")
    if metadata.get("kmesh") != [4, 4, 1]:
        raise ValueError("source RUN.json requires selected 4x4x1 k-mesh")
    atoms = read(source_run / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
    )
    if geometry_hash != metadata["periodic_geometry_sha256"]:
        raise ValueError("source POSCAR geometry hash mismatch")
    return metadata, _potcar_enmax(source_run / "POTCAR")


def _replace_encut(text: str, encut_eV: float) -> str:
    lines = text.splitlines(keepends=True)
    matches = []
    for index, line in enumerate(lines):
        uncommented = line.split("!", 1)[0].split("#", 1)[0]
        if re.match(r"^\s*ENCUT\s*=", uncommented, flags=re.IGNORECASE):
            matches.append(index)
    if len(matches) != 1:
        raise ValueError("source INCAR must contain exactly one ENCUT assignment")
    index = matches[0]
    newline = "\n" if lines[index].endswith("\n") else ""
    lines[index] = f"ENCUT = {encut_eV:g}{newline}"
    return "".join(lines)


def _encut_tag(encut_eV: float) -> str:
    return f"e{round(encut_eV):03d}"


def prepare_encut_series(
    source_run: Path,
    output_root: Path,
    *,
    factors: list[float],
    source_commit: str,
) -> dict:
    source_run = Path(source_run).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    normalized_factors = [float(value) for value in factors]
    if normalized_factors != EXPECTED_FACTORS:
        raise ValueError("energy ENCUT convergence requires exactly 1.0,1.2,1.3 ENMAX factors")
    source_metadata, potcar_enmax_eV = _validate_source(source_run)
    encuts_eV = [potcar_enmax_eV * factor for factor in normalized_factors]
    if len({_encut_tag(value) for value in encuts_eV}) != len(encuts_eV):
        raise ValueError("ENCUT factors do not create unique integer-eV task tags")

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
    for task_index, (factor, encut_eV) in enumerate(
        zip(normalized_factors, encuts_eV), start=1
    ):
        encut_tag = _encut_tag(encut_eV)
        run_dir = runs_root / encut_tag
        run_dir.mkdir()
        for filename in ("POSCAR", "KPOINTS", "POTCAR"):
            shutil.copyfile(source_run / filename, run_dir / filename)
        (run_dir / "INCAR").write_text(_replace_encut(source_incar, encut_eV))
        input_hashes = {
            filename: sha256(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": f"{source_metadata['name']}_{encut_tag}",
            "scope": "energy-only-encut-convergence",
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
            "encut_eV": encut_eV,
            "potcar_enmax_eV": potcar_enmax_eV,
            "encut_factor": factor,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append({
            "task_index": task_index,
            "encut_factor": factor,
            "encut_eV": encut_eV,
            "encut_tag": encut_tag,
            "run_dir": str(run_dir),
            "result_file": str(results_root / f"{encut_tag}.json"),
        })

    preparation = {
        "schema": "mace-ictc-vasp-mbd-energy-encut-preparation-v1",
        "created_utc": created_utc,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "source_commit": source_commit,
        "expected_factors": normalized_factors,
        "expected_encuts_eV": encuts_eV,
        "potcar_enmax_eV": potcar_enmax_eV,
        "kmesh": [4, 4, 1],
        "ismear": 0,
        "sigma_eV": 0.10,
        "num_atoms": source_metadata["num_atoms"],
        "periodic_geometry_sha256": source_metadata["periodic_geometry_sha256"],
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "task_index", "encut_factor", "encut_eV", "encut_tag", "run_dir", "result_file"
            ),
        )
        writer.writeheader()
        writer.writerows(tasks)
    return preparation


def _parse_factors(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--factors", type=_parse_factors, default=EXPECTED_FACTORS)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_encut_series(
        args.source_run,
        args.output_root,
        factors=args.factors,
        source_commit=args.source_commit,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
