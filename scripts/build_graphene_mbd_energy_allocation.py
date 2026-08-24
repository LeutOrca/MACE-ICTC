#!/usr/bin/env python3
"""Build the immutable downstream allocation derived from the graphene 225-label release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


SOURCE_GATE_SHA256 = "fbc3a7db29890ff4e6bcb725153bd4b86dd5117e2b3467a0f556e2534bac129a"
SOURCE_RESULTS_MANIFEST_SHA256 = "4e577f2000a915870b931d9b6fe17994797e88c995bcfed1b561e3e43ebca898"
FROZEN_FAMILY_COUNTS = {
    "distance_stacking": 27,
    "strain": 4,
    "corrugation": 4,
    "multilayer": 4,
    "size_slide": 6,
    "thermal": 150,
    "ood": 30,
}
FROZEN_SPLIT_COUNTS = {"train": 189, "validation": 13, "test": 23}
PACKAGE_FILES = (
    "allocation.json",
    "allocation.csv",
    "structures_train.h5",
    "structures_validation.h5",
    "structures_test.h5",
    "physics_curves.csv",
    "strict_ood_folds.json",
    "deployment_smoke.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_sha256_manifest(path: Path, workspace_root: Path) -> dict[Path, str]:
    if sha256(path) != SOURCE_RESULTS_MANIFEST_SHA256:
        raise ValueError("frozen graphene results manifest SHA256 mismatch")
    entries = {}
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"malformed SHA256 manifest line {line_number}")
        item_path = Path(parts[1].strip())
        if not item_path.is_absolute():
            item_path = workspace_root / item_path
        item_path = item_path.resolve()
        if item_path in entries:
            raise ValueError(f"duplicate manifest path: {item_path}")
        entries[item_path] = parts[0].lower()
    if len(entries) != 226:
        raise ValueError(f"frozen results manifest must contain 226 entries, found {len(entries)}")
    return entries


def _roles(task: dict) -> list[str]:
    roles = ["main_model_matrix"]
    if task["family"] in {"distance_stacking", "strain", "corrugation", "multilayer", "size_slide"}:
        roles.append("physics_curves")
    if task["family"] == "thermal":
        roles.append("thermal_generalization")
    if task["split"] == "test":
        roles.append("locked_test")
    if task["split"] in {"validation", "test"}:
        roles.append("active_learning_threshold_calibration")
    return roles


def _strict_fold(task: dict) -> str | None:
    if task["split"] != "train":
        return None
    if task["split_group"] == "distance-path-saddle":
        return "validation"
    if task["split_group"] == "distance-path-AA":
        return "test"
    return "train"


def _relative(path: Path, workspace_root: Path) -> str:
    try:
        return path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def load_release_records(
    preparation_path: Path, results_manifest_path: Path, workspace_root: Path
) -> tuple[dict, list[dict]]:
    preparation = json.loads(preparation_path.read_text())
    if preparation.get("schema") != "mace-ictc-graphene-225-production-preparation-v1":
        raise ValueError("unsupported graphene production preparation schema")
    tasks = preparation.get("tasks", [])
    if len(tasks) != 225 or preparation.get("num_tasks") != 225:
        raise ValueError("graphene preparation does not contain exactly 225 tasks")

    manifest = read_sha256_manifest(results_manifest_path, workspace_root)
    for path, expected in manifest.items():
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"frozen result SHA256 mismatch: {path}")
    gate_path = preparation_path.parent / "results" / "production_gate.json"
    if manifest.get(gate_path.resolve()) != SOURCE_GATE_SHA256:
        raise ValueError("production gate is not the frozen gate entry")
    if sha256(gate_path) != SOURCE_GATE_SHA256:
        raise ValueError("production gate SHA256 mismatch")
    gate = json.loads(gate_path.read_text())
    if gate.get("artifact_valid") is not True or gate.get("pass") is not True:
        raise ValueError("frozen graphene production gate did not pass")

    records = []
    group_splits = defaultdict(set)
    for task in tasks:
        result_path = Path(task["result_file"]).resolve()
        result_sha = manifest.get(result_path)
        if result_sha is None or sha256(result_path) != result_sha:
            raise ValueError(f"result is not frozen by the release manifest: {result_path}")
        result = json.loads(result_path.read_text())
        if result.get("schema") != "mace-ictc-vasp-mbd-energy-label-v1" or result.get("valid") is not True:
            raise ValueError(f"invalid graphene energy label: {result_path}")
        if result.get("force_label_available") is not False or result.get("stress_label_available") is not False:
            raise ValueError(f"graphene label is not energy-only: {result_path}")
        if {"force", "forces", "stress", "stresses"} & set(result):
            raise ValueError(f"graphene label contains a force/stress payload: {result_path}")
        if result.get("ivdw") != 202 or not math.isclose(float(result.get("vdw_sr", math.nan)), 0.83):
            raise ValueError(f"graphene label method contract mismatch: {result_path}")
        if result.get("lscsgrad") is not False:
            raise ValueError(f"graphene energy label unexpectedly enabled LSCSGRAD: {result_path}")
        if result.get("name") != task["tag"]:
            raise ValueError(f"task/result tag mismatch for task {task['task_index']}")
        if result.get("periodic_geometry_sha256") != task["geometry_hash"]:
            raise ValueError(f"task/result geometry mismatch for task {task['task_index']}")

        numbers = np.asarray(result["atomic_numbers"], dtype=np.int64)
        positions = np.asarray(result["positions_A"], dtype=np.float64)
        cell = np.asarray(result["cell_A"], dtype=np.float64)
        pbc = np.asarray(result["pbc"], dtype=np.bool_)
        energy = float(result["mbd_energy_eV"])
        if positions.shape != (len(numbers), 3) or cell.shape != (3, 3) or pbc.shape != (3,):
            raise ValueError(f"invalid graphene structure shape: {result_path}")
        if len(numbers) != int(task["num_atoms"]) or not np.isfinite(positions).all() or not np.isfinite(cell).all():
            raise ValueError(f"invalid graphene structure values: {result_path}")
        if not math.isfinite(energy):
            raise ValueError(f"non-finite graphene component energy: {result_path}")

        group_splits[task["split_group"]].add(task["split"])
        records.append(
            {
                "task_index": int(task["task_index"]),
                "tag": task["tag"],
                "family": task["family"],
                "split_group": task["split_group"],
                "primary_split": task["split"],
                "strict_ood_split": _strict_fold(task),
                "structure_sha256": task["geometry_hash"],
                "result_sha256": result_sha,
                "source_result": _relative(result_path, workspace_root),
                "num_atoms": len(numbers),
                "mbd_energy_eV": energy,
                "downstream_roles": _roles(task),
                "atomic_numbers": numbers,
                "positions_A": positions,
                "cell_A": cell,
                "pbc": pbc,
            }
        )
    leaking = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) != 1}
    if leaking:
        raise ValueError(f"split_group leakage detected: {leaking}")
    if len({record["structure_sha256"] for record in records}) != 225:
        raise ValueError("graphene allocation geometry hashes are not unique")
    if Counter(record["family"] for record in records) != Counter(FROZEN_FAMILY_COUNTS):
        raise ValueError("graphene allocation family counts changed")
    if Counter(record["primary_split"] for record in records) != Counter(FROZEN_SPLIT_COUNTS):
        raise ValueError("graphene allocation split counts changed")
    return preparation, records


def _public_record(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in {"atomic_numbers", "positions_A", "cell_A", "pbc"}}


def _write_allocation_csv(path: Path, records: list[dict]) -> None:
    columns = (
        "task_index", "tag", "family", "split_group", "primary_split", "strict_ood_split",
        "structure_sha256", "result_sha256", "source_result", "num_atoms", "mbd_energy_eV",
        "downstream_roles",
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = _public_record(record)
            row["downstream_roles"] = ";".join(record["downstream_roles"])
            writer.writerow({name: row.get(name) for name in columns})


def _write_split_h5(path: Path, records: list[dict], split: str) -> None:
    selected = [record for record in records if record["primary_split"] == split]
    with h5py.File(path, "w") as handle:
        handle.attrs["schema"] = "mace-ictc-energy-component-h5-v1"
        handle.attrs["label_contract"] = "mbd-energy-component-v1"
        handle.attrs["force_label_available"] = False
        handle.attrs["stress_label_available"] = False
        handle.attrs["primary_split"] = split
        handle.attrs["num_records"] = len(selected)
        handle.attrs["source_gate_sha256"] = SOURCE_GATE_SHA256
        handle.attrs["source_results_manifest_sha256"] = SOURCE_RESULTS_MANIFEST_SHA256
        for sample_index, record in enumerate(selected):
            group = handle.create_group(f"sample_{sample_index:06d}")
            group.create_dataset("atomic_numbers", data=record["atomic_numbers"])
            group.create_dataset("positions_A", data=record["positions_A"])
            group.create_dataset("cell_A", data=record["cell_A"])
            group.create_dataset("pbc", data=record["pbc"])
            group.create_dataset("mbd_energy_eV", data=np.asarray(record["mbd_energy_eV"], dtype=np.float64))
            group.attrs["structure_sha256"] = record["structure_sha256"]
            group.attrs["result_sha256"] = record["result_sha256"]
            group.attrs["family"] = record["family"]
            group.attrs["split_group"] = record["split_group"]
            group.attrs["split"] = record["primary_split"]
            group.attrs["tag"] = record["tag"]


def _write_physics_curves(path: Path, records: list[dict]) -> None:
    selected = [record for record in records if "physics_curves" in record["downstream_roles"]]
    columns = ("task_index", "tag", "family", "split_group", "primary_split", "curve_status", "mbd_energy_eV")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in selected:
            writer.writerow(
                {
                    **{name: record[name] for name in columns if name in record},
                    "curve_status": "interpolation_diagnostic" if record["primary_split"] == "train" else "held_out",
                }
            )


def _strict_payload(records: list[dict]) -> dict:
    selected = [record for record in records if record["strict_ood_split"] is not None]
    counts = Counter(record["strict_ood_split"] for record in selected)
    expected = {"train": 171, "validation": 9, "test": 9}
    if dict(counts) != expected:
        raise ValueError(f"strict distance-path fold counts changed: {dict(counts)}")
    return {
        "schema": "mace-ictc-graphene-strict-distance-path-fold-v1",
        "claim_scope": "distance-path group OOD",
        "warning": "AA is represented in the primary training split; this is not fully unknown stacking OOD.",
        "counts": expected,
        "model_classes": ["best_local", "scalar_mbd", "l2_mbd"],
        "seeds": [0, 1, 2],
        "records": [
            {"task_index": record["task_index"], "tag": record["tag"], "split": record["strict_ood_split"]}
            for record in selected
        ],
    }


def _smoke_records(records: list[dict]) -> list[tuple[str, dict]]:
    def one(fragment: str) -> dict:
        matches = [record for record in records if record["tag"].endswith(fragment)]
        if len(matches) != 1:
            raise ValueError(f"deployment smoke selector {fragment!r} matched {len(matches)} records")
        return matches[0]

    val_thermal = min(
        (record for record in records if record["family"] == "thermal" and record["primary_split"] == "validation"),
        key=lambda record: record["task_index"],
    )
    test_thermal = min(
        (record for record in records if record["family"] == "thermal" and record["primary_split"] == "test"),
        key=lambda record: record["task_index"],
    )
    return [
        ("small-system-dense-slq-parity", one("size-r02")),
        ("equilibrium-ab", one("distance-ab-d3.35")),
        ("abca-multilayer", one("multilayer-abca")),
        ("largest-commensurate-twist", one("ood-twist-m4n3-d3.35")),
        ("lowest-index-validation-thermal", val_thermal),
        ("lowest-index-test-thermal", test_thermal),
    ]


def _write_deployment_smoke(path: Path, records: list[dict]) -> None:
    columns = ("role", "task_index", "tag", "family", "primary_split", "structure_sha256")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for role, record in _smoke_records(records):
            writer.writerow({"role": role, **{name: record[name] for name in columns if name in record}})


def semantic_summary(records: list[dict]) -> dict:
    semantic_records = []
    for record in records:
        semantic_records.append(
            {
                **_public_record(record),
                "positions_A_sha256": hashlib.sha256(record["positions_A"].tobytes()).hexdigest(),
                "cell_A_sha256": hashlib.sha256(record["cell_A"].tobytes()).hexdigest(),
                "atomic_numbers_sha256": hashlib.sha256(record["atomic_numbers"].tobytes()).hexdigest(),
                "pbc_sha256": hashlib.sha256(record["pbc"].tobytes()).hexdigest(),
            }
        )
    return {
        "schema": "mace-ictc-graphene-allocation-semantic-v1",
        "source_gate_sha256": SOURCE_GATE_SHA256,
        "source_results_manifest_sha256": SOURCE_RESULTS_MANIFEST_SHA256,
        "records": semantic_records,
    }


def build_allocation_package(
    *, preparation_path: Path, results_manifest_path: Path, workspace_root: Path, output_root: Path
) -> dict:
    preparation_path = Path(preparation_path).resolve()
    results_manifest_path = Path(results_manifest_path).resolve()
    workspace_root = Path(workspace_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite allocation package: {output_root}")
    output_root.mkdir(parents=True)

    preparation, records = load_release_records(preparation_path, results_manifest_path, workspace_root)
    semantic = semantic_summary(records)
    semantic_sha = _canonical_sha256(semantic)
    allocation = {
        "schema": "mace-ictc-graphene-mbd-energy-allocation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_preparation": _relative(preparation_path, workspace_root),
        "source_gate_sha256": SOURCE_GATE_SHA256,
        "source_results_manifest": _relative(results_manifest_path, workspace_root),
        "source_results_manifest_sha256": SOURCE_RESULTS_MANIFEST_SHA256,
        "label_contract": "mbd-energy-component-v1",
        "force_label_available": False,
        "stress_label_available": False,
        "main_model_matrix": {"seeds": [0, 1, 2], "shared_primary_split": True},
        "default_backend": {"product_backend": "ictd-bridge-u", "angular_basis": "e3nn", "cueq_enabled": False},
        "num_records": len(records),
        "family_counts": dict(Counter(record["family"] for record in records)),
        "split_counts": dict(Counter(record["primary_split"] for record in records)),
        "semantic_sha256": semantic_sha,
        "records": [_public_record(record) for record in records],
    }
    (output_root / "allocation.json").write_text(json.dumps(allocation, indent=2) + "\n")
    _write_allocation_csv(output_root / "allocation.csv", records)
    for split in ("train", "validation", "test"):
        _write_split_h5(output_root / f"structures_{split}.h5", records, split)
    _write_physics_curves(output_root / "physics_curves.csv", records)
    (output_root / "strict_ood_folds.json").write_text(json.dumps(_strict_payload(records), indent=2) + "\n")
    _write_deployment_smoke(output_root / "deployment_smoke.csv", records)

    manifest_lines = [f"{sha256(output_root / name)}  {name}" for name in PACKAGE_FILES]
    (output_root / "CONTENT_MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n")
    return {
        "schema": "mace-ictc-graphene-mbd-energy-allocation-build-v1",
        "num_records": len(records),
        "family_counts": FROZEN_FAMILY_COUNTS,
        "split_counts": FROZEN_SPLIT_COUNTS,
        "semantic_sha256": semantic_sha,
        "source_preparation_schema": preparation["schema"],
        "output_root": str(output_root),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--results-manifest", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    summary = build_allocation_package(
        preparation_path=args.preparation,
        results_manifest_path=args.results_manifest,
        workspace_root=args.workspace_root,
        output_root=args.output_root,
    )
    text = json.dumps(summary, indent=2) + "\n"
    if args.summary:
        if args.summary.exists():
            raise FileExistsError(f"refusing to overwrite build summary: {args.summary}")
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
