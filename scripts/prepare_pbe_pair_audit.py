#!/usr/bin/env python3
"""Prepare nine strictly paired PBE-only VASP audit calculations.

The existing PBE+D3 (IVDW=12) runs are treated as immutable references.  This
script copies only the physical inputs into a new tree, changes IVDW to zero,
disables bulky restart outputs, and records hashes linking every new run to its
reference calculation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


AUDIT_NAMES = [
    f"src{source:02d}_sep{sep:04.1f}"
    for source in (0, 7, 8)
    for sep in (3.2, 4.5, 8.0)
]
FULL_NAMES = [
    f"src{source:02d}_sep{sep:04.1f}"
    for source in range(10)
    for sep in (3.2, 3.6, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
]
INPUT_FILES = ("POSCAR", "POTCAR", "KPOINTS")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pbe_only_incar(text: str) -> str:
    if not re.search(r"(?mi)^\s*IVDW\s*=", text):
        raise ValueError("reference INCAR has no IVDW setting")
    text = re.sub(r"(?mi)^\s*IVDW\s*=.*$", "IVDW = 0", text)
    for key, value in (("LWAVE", ".FALSE."), ("LCHARG", ".FALSE.")):
        if re.search(rf"(?mi)^\s*{key}\s*=", text):
            text = re.sub(rf"(?mi)^\s*{key}\s*=.*$", f"{key} = {value}", text)
        else:
            text = text.rstrip() + f"\n{key} = {value}\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("audit", "full"), default="audit")
    args = parser.parse_args()

    reference = args.reference.resolve()
    output = args.output.resolve()
    runs = output / "pbe-only" / "runs"
    results = output / "pbe-only" / "results"
    delta = output / "delta" / "results"
    logs = output / "logs"
    for directory in (runs, results, delta, logs):
        directory.mkdir(parents=True, exist_ok=True)

    names = AUDIT_NAMES if args.scope == "audit" else FULL_NAMES
    records = []
    for index, name in enumerate(names, start=1):
        ref_run = reference / "runs" / name
        ref_result = reference / "results" / f"{name}.json"
        if not ref_run.is_dir() or not ref_result.is_file():
            raise FileNotFoundError(f"missing reference for {name}")
        result_payload = json.loads(ref_result.read_text())
        if result_payload.get("status") != "valid" or len(result_payload.get("forces", [])) != 64:
            raise ValueError(f"reference result is not valid: {name}")

        run_dir = runs / name
        run_dir.mkdir(exist_ok=True)
        if any(run_dir.iterdir()):
            pair_path = run_dir / "PAIR.json"
            if not pair_path.is_file():
                raise FileExistsError(f"refusing to overwrite non-empty run directory: {run_dir}")
            old_pair = json.loads(pair_path.read_text())
            if old_pair.get("reference_result_sha256") != sha256(ref_result):
                raise ValueError(f"existing pair no longer matches reference: {name}")
            old_pair["audit_index"] = index
            records.append(old_pair)
            continue
        for filename in INPUT_FILES:
            shutil.copy2(ref_run / filename, run_dir / filename)
        incar = pbe_only_incar((ref_run / "INCAR").read_text())
        (run_dir / "INCAR").write_text(incar)

        pair = {
            "schema": "mace-ictc-pbe-d3-pair-v1",
            "name": name,
            "audit_index": index,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "reference_run": str(ref_run),
            "reference_result": str(ref_result),
            "reference_energy_eV": result_payload["energy_eV"],
            "reference_result_sha256": sha256(ref_result),
            "reference_outcar_sha256": sha256(ref_run / "OUTCAR"),
            "input_sha256": {
                filename: sha256(run_dir / filename)
                for filename in (*INPUT_FILES, "INCAR")
            },
        }
        (run_dir / "PAIR.json").write_text(json.dumps(pair, indent=2) + "\n")
        records.append(pair)

    stem = "audit_manifest" if args.scope == "audit" else "full_manifest"
    manifest_json = output / f"{stem}.json"
    manifest_csv = output / f"{stem}.csv"
    manifest_json.write_text(json.dumps(records, indent=2) + "\n")
    with manifest_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["audit_index", "name", "reference_energy_eV", "reference_result_sha256", "reference_outcar_sha256"])
        for record in records:
            writer.writerow([
                record["audit_index"], record["name"], record["reference_energy_eV"],
                record["reference_result_sha256"], record["reference_outcar_sha256"],
            ])
    print(f"prepared {len(records)} paired PBE-only {args.scope} runs in {output}")


if __name__ == "__main__":
    main()
