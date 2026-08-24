from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import h5py
import pytest


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def allocation_package(tmp_path_factory):
    module = _script_module("build_graphene_mbd_energy_allocation.py")
    workspace = Path(__file__).resolve().parents[4]
    release = workspace / (
        "data/mace-ictc/public/graphene-colabfit-PRB2019/vasp-mbd-rsscs-v1/"
        "energy-only-production-v1-20260823"
    )
    output = tmp_path_factory.mktemp("allocation") / "package"
    summary = module.build_allocation_package(
        preparation_path=release / "PREPARATION.json",
        results_manifest_path=workspace
        / "dispersion-benchmark/manifests/vasp-mbd-graphene-production-v1-results.sha256",
        workspace_root=workspace,
        output_root=output,
    )
    return workspace, release, output, summary


def test_allocation_package_preserves_frozen_counts_and_energy_only_contract(allocation_package):
    _, _, output, summary = allocation_package

    assert summary["num_records"] == 225
    assert summary["family_counts"] == {
        "distance_stacking": 27,
        "strain": 4,
        "corrugation": 4,
        "multilayer": 4,
        "size_slide": 6,
        "thermal": 150,
        "ood": 30,
    }
    assert summary["split_counts"] == {"train": 189, "validation": 13, "test": 23}
    assert len(summary["semantic_sha256"]) == 64

    for split, count in (("train", 189), ("validation", 13), ("test", 23)):
        with h5py.File(output / f"structures_{split}.h5", "r") as handle:
            assert len(handle) == count
            assert handle.attrs["label_contract"] == "mbd-energy-component-v1"
            assert bool(handle.attrs["force_label_available"]) is False
            assert bool(handle.attrs["stress_label_available"]) is False
            assert not any(
                key in {"force", "forces", "stress", "stresses"}
                for group in handle.values()
                for key in group.keys()
            )


def test_allocation_roles_and_secondary_fold_are_exact(allocation_package):
    _, _, output, _ = allocation_package
    allocation = json.loads((output / "allocation.json").read_text())
    strict = json.loads((output / "strict_ood_folds.json").read_text())
    with (output / "physics_curves.csv").open(newline="") as handle:
        physics = list(csv.DictReader(handle))
    with (output / "deployment_smoke.csv").open(newline="") as handle:
        smoke = list(csv.DictReader(handle))

    assert len(allocation["records"]) == 225
    assert strict["counts"] == {"train": 171, "validation": 9, "test": 9}
    assert strict["claim_scope"] == "distance-path group OOD"
    assert len(physics) == 45
    assert all(row["curve_status"] in {"interpolation_diagnostic", "held_out"} for row in physics)
    assert len(smoke) == 6
    assert any("size-r02" in row["tag"] for row in smoke)
    assert any("distance-ab-d3.35" in row["tag"] for row in smoke)
    assert any("multilayer-abca" in row["tag"] for row in smoke)
    assert any("ood-twist-m4n3-d3.35" in row["tag"] for row in smoke)


def test_independent_gate_rebuilds_same_semantic_summary(allocation_package, tmp_path: Path):
    workspace, release, output, summary = allocation_package
    gate_module = _script_module("gate_graphene_mbd_energy_allocation.py")

    gate = gate_module.evaluate_allocation_package(
        allocation_root=output,
        preparation_path=release / "PREPARATION.json",
        results_manifest_path=workspace
        / "dispersion-benchmark/manifests/vasp-mbd-graphene-production-v1-results.sha256",
        workspace_root=workspace,
        rebuild_root=tmp_path / "rebuild",
    )

    assert gate["artifact_valid"] is True
    assert gate["pass"] is True
    assert gate["semantic_sha256"] == summary["semantic_sha256"]
    assert gate["rebuild_semantic_sha256"] == summary["semantic_sha256"]


def test_independent_gate_fails_if_force_payload_is_injected(allocation_package, tmp_path: Path):
    workspace, release, output, _ = allocation_package
    copied = tmp_path / "corrupt"
    import shutil

    shutil.copytree(output, copied)
    with h5py.File(copied / "structures_train.h5", "a") as handle:
        first = handle[sorted(handle.keys())[0]]
        first.create_dataset("force", data=[[0.0, 0.0, 0.0]] * len(first["atomic_numbers"]))

    gate_module = _script_module("gate_graphene_mbd_energy_allocation.py")
    gate = gate_module.evaluate_allocation_package(
        allocation_root=copied,
        preparation_path=release / "PREPARATION.json",
        results_manifest_path=workspace
        / "dispersion-benchmark/manifests/vasp-mbd-graphene-production-v1-results.sha256",
        workspace_root=workspace,
        rebuild_root=tmp_path / "rebuild-corrupt",
    )

    assert gate["artifact_valid"] is False
    assert gate["pass"] is False
    assert any("force/stress" in error for error in gate["artifact_errors"])
