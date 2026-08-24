#!/usr/bin/env python3
"""Independent gate for the graphene energy-component allocation package."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


def _builder_module():
    path = Path(__file__).with_name("build_graphene_mbd_energy_allocation.py")
    spec = importlib.util.spec_from_file_location("graphene_allocation_builder", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _read_content_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for raw_line in path.read_text().splitlines():
        if not raw_line.strip():
            continue
        digest, name = raw_line.split(maxsplit=1)
        entries[name.strip()] = digest
    return entries


def _csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate_allocation_package(
    *,
    allocation_root: Path,
    preparation_path: Path,
    results_manifest_path: Path,
    workspace_root: Path,
    rebuild_root: Path,
) -> dict:
    builder = _builder_module()
    allocation_root = Path(allocation_root).resolve()
    rebuild_root = Path(rebuild_root).resolve()
    errors = []

    try:
        _, source_records = builder.load_release_records(
            Path(preparation_path).resolve(),
            Path(results_manifest_path).resolve(),
            Path(workspace_root).resolve(),
        )
    except Exception as error:
        return {
            "schema": "mace-ictc-graphene-mbd-energy-allocation-gate-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "artifact_valid": False,
            "artifact_errors": [f"source release validation failed: {error}"],
            "pass": False,
        }

    expected_public = [builder._public_record(record) for record in source_records]
    expected_by_tag = {record["tag"]: record for record in source_records}
    semantic_sha = builder._canonical_sha256(builder.semantic_summary(source_records))

    required_files = set(builder.PACKAGE_FILES) | {"CONTENT_MANIFEST.sha256"}
    missing_files = sorted(name for name in required_files if not (allocation_root / name).is_file())
    if missing_files:
        errors.append(f"allocation package is missing files: {missing_files}")

    allocation = {}
    if (allocation_root / "allocation.json").is_file():
        try:
            allocation = json.loads((allocation_root / "allocation.json").read_text())
            if allocation.get("schema") != "mace-ictc-graphene-mbd-energy-allocation-v1":
                errors.append("allocation.json schema mismatch")
            if allocation.get("force_label_available") is not False or allocation.get("stress_label_available") is not False:
                errors.append("allocation.json does not declare strict energy-only labels")
            if allocation.get("records") != expected_public:
                errors.append("allocation.json records differ from the frozen release")
            if allocation.get("semantic_sha256") != semantic_sha:
                errors.append("allocation.json semantic SHA256 mismatch")
        except Exception as error:
            errors.append(f"allocation.json could not be parsed: {error}")

    if (allocation_root / "CONTENT_MANIFEST.sha256").is_file():
        try:
            content_manifest = _read_content_manifest(allocation_root / "CONTENT_MANIFEST.sha256")
            if set(content_manifest) != set(builder.PACKAGE_FILES):
                errors.append("content manifest file set mismatch")
            for name in builder.PACKAGE_FILES:
                path = allocation_root / name
                if path.is_file() and content_manifest.get(name) != builder.sha256(path):
                    errors.append(f"content manifest SHA256 mismatch: {name}")
        except Exception as error:
            errors.append(f"content manifest could not be validated: {error}")

    h5_records = []
    forbidden = {"force", "forces", "stress", "stresses"}
    for split, expected_count in builder.FROZEN_SPLIT_COUNTS.items():
        path = allocation_root / f"structures_{split}.h5"
        if not path.is_file():
            continue
        try:
            with h5py.File(path, "r") as handle:
                if handle.attrs.get("label_contract") != "mbd-energy-component-v1":
                    errors.append(f"{path.name} label contract mismatch")
                if bool(handle.attrs.get("force_label_available", True)) or bool(
                    handle.attrs.get("stress_label_available", True)
                ):
                    errors.append(f"{path.name} does not declare force/stress unavailable")
                if len(handle) != expected_count:
                    errors.append(f"{path.name} count {len(handle)} != {expected_count}")
                for sample_name in sorted(handle):
                    group = handle[sample_name]
                    bad = forbidden & set(group.keys())
                    if bad:
                        errors.append(
                            f"{path.name}/{sample_name} contains forbidden force/stress payloads: {sorted(bad)}"
                        )
                    tag = str(group.attrs.get("tag", ""))
                    source = expected_by_tag.get(tag)
                    if source is None:
                        errors.append(f"{path.name}/{sample_name} has an unknown tag")
                        continue
                    if str(group.attrs.get("split", "")) != split:
                        errors.append(f"{path.name}/{sample_name} split attribute mismatch")
                    for attr, source_key in (
                        ("structure_sha256", "structure_sha256"),
                        ("result_sha256", "result_sha256"),
                        ("family", "family"),
                        ("split_group", "split_group"),
                    ):
                        if str(group.attrs.get(attr, "")) != str(source[source_key]):
                            errors.append(f"{path.name}/{sample_name} {attr} mismatch")
                    if not np.array_equal(group["atomic_numbers"][:], source["atomic_numbers"]):
                        errors.append(f"{path.name}/{sample_name} atomic numbers changed")
                    if not np.array_equal(group["positions_A"][:], source["positions_A"]):
                        errors.append(f"{path.name}/{sample_name} positions changed")
                    if not np.array_equal(group["cell_A"][:], source["cell_A"]):
                        errors.append(f"{path.name}/{sample_name} cell changed")
                    if not np.array_equal(group["pbc"][:], source["pbc"]):
                        errors.append(f"{path.name}/{sample_name} pbc changed")
                    energy_error = abs(float(group["mbd_energy_eV"][()]) - source["mbd_energy_eV"])
                    if not math.isfinite(energy_error) or energy_error > 1.0e-12:
                        errors.append(f"{path.name}/{sample_name} JSON-to-H5 energy error exceeds 1e-12 eV")
                    h5_records.append(tag)
        except Exception as error:
            errors.append(f"{path.name} could not be validated: {error}")
    if len(h5_records) != 225 or len(set(h5_records)) != 225:
        errors.append("H5 allocation does not contain 225 unique release tags")

    family_counts = Counter(record["family"] for record in source_records)
    split_counts = Counter(record["primary_split"] for record in source_records)
    group_splits = defaultdict(set)
    for record in source_records:
        group_splits[record["split_group"]].add(record["primary_split"])
    if dict(family_counts) != builder.FROZEN_FAMILY_COUNTS:
        errors.append("family counts differ from 27/4/4/4/6/150/30")
    if dict(split_counts) != builder.FROZEN_SPLIT_COUNTS:
        errors.append("primary split differs from 189/13/23")
    if any(len(splits) != 1 for splits in group_splits.values()):
        errors.append("a split_group crosses primary splits")

    strict_path = allocation_root / "strict_ood_folds.json"
    if strict_path.is_file():
        try:
            strict = json.loads(strict_path.read_text())
            if strict.get("counts") != {"train": 171, "validation": 9, "test": 9}:
                errors.append("strict distance-path fold counts mismatch")
            if strict.get("claim_scope") != "distance-path group OOD":
                errors.append("strict distance-path claim scope mismatch")
        except Exception as error:
            errors.append(f"strict_ood_folds.json could not be parsed: {error}")
    physics_path = allocation_root / "physics_curves.csv"
    if physics_path.is_file() and len(_csv_rows(physics_path)) != 45:
        errors.append("physics_curves.csv does not contain 45 designed structures")
    smoke_path = allocation_root / "deployment_smoke.csv"
    if smoke_path.is_file() and len(_csv_rows(smoke_path)) != 6:
        errors.append("deployment_smoke.csv does not contain six cases")

    rebuild_semantic_sha = None
    try:
        rebuilt = builder.build_allocation_package(
            preparation_path=Path(preparation_path),
            results_manifest_path=Path(results_manifest_path),
            workspace_root=Path(workspace_root),
            output_root=rebuild_root,
        )
        rebuild_semantic_sha = rebuilt["semantic_sha256"]
        if rebuild_semantic_sha != semantic_sha:
            errors.append("temporary rebuild semantic SHA256 differs from the release")
    except Exception as error:
        errors.append(f"temporary rebuild failed: {error}")

    return {
        "schema": "mace-ictc-graphene-mbd-energy-allocation-gate-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": not errors,
        "artifact_errors": errors,
        "pass": not errors,
        "num_records": len(source_records),
        "unique_geometry_count": len({record["structure_sha256"] for record in source_records}),
        "family_counts": dict(family_counts),
        "split_counts": dict(split_counts),
        "semantic_sha256": semantic_sha,
        "rebuild_semantic_sha256": rebuild_semantic_sha,
        "force_label_available": False,
        "stress_label_available": False,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation-root", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--results-manifest", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--rebuild-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite allocation gate: {args.output}")
    payload = evaluate_allocation_package(
        allocation_root=args.allocation_root,
        preparation_path=args.preparation,
        results_manifest_path=args.results_manifest,
        workspace_root=args.workspace_root,
        rebuild_root=args.rebuild_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["artifact_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
