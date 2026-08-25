from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from mace_ictc.bench.electrostatic_response_pilot import (
    build_training_stages,
    fit_atomic_reference_energies,
)


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _load_runner_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/run_electrostatic_response_pilot.py"
    spec = importlib.util.spec_from_file_location("run_electrostatic_response_pilot", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_evaluator_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/evaluate_electrostatic_response.py"
    spec = importlib.util.spec_from_file_location("evaluate_electrostatic_response", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_response_evaluator_marks_structure_id_grouping_as_fallback():
    module = _load_evaluator_module()
    group_ids, basis = module._resolve_group_ids(
        {"source_ids": {"val": [41, 42]}}, split="val", structures=2
    )

    np.testing.assert_array_equal(group_ids, [41, 42])
    assert basis == "structure_id_fallback"


def test_per_graph_force_delta_uses_only_selected_atoms():
    module = _load_evaluator_module()
    reference = np.zeros((3, 3))
    full = np.asarray([[1.0, 0.0, 0.0], [100.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    ablated = np.asarray([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

    delta, retained = module._per_graph_force_mae_delta(
        reference=reference,
        full=full,
        ablated=ablated,
        atom_counts=np.asarray([2, 1]),
        force_mask=np.asarray([True, False, True]),
    )

    np.testing.assert_allclose(delta, [1.0 / 3.0, 2.0 / 3.0])
    np.testing.assert_array_equal(retained, [0, 1])


def test_rank_ablated_batches_are_accumulated_once():
    module = _load_evaluator_module()
    accumulated = {key: [] for key in module._MATCHED_BASE_KEYS}
    batch = {
        key: np.asarray([1.0])
        for key in (*module._MATCHED_BASE_KEYS, "rank_ablated_energy", "rank_ablated_force")
    }

    module._append_matched_batch(accumulated, batch)
    module._append_matched_batch(accumulated, batch)

    assert len(accumulated["reference_energy"]) == 2
    assert len(accumulated["rank_ablated_energy"]) == 2
    assert len(accumulated["rank_ablated_force"]) == 2


def test_fixed_composition_atomic_reference_uses_recorded_minimum_norm_fit(tmp_path):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        for index, energy in enumerate((-10.0, -11.0, -9.0)):
            group = handle.create_group(f"sample_{index}")
            group.create_dataset("A", data=np.asarray([1, 1, 8], dtype=np.int64))
            group.create_dataset("y", data=np.float64(energy))

    fit = fit_atomic_reference_energies(path)

    assert fit["atomic_numbers"] == [1, 8]
    np.testing.assert_allclose(fit["atomic_energies_eV"], [-4.0, -2.0])
    assert fit["design_rank"] == 1
    assert fit["num_elements"] == 2
    assert fit["rank_deficient"] is True
    assert fit["method"] == "minimum_norm_least_squares_total_energy_vs_composition"
    np.testing.assert_allclose(fit["fit_rmse_eV"], np.sqrt(2.0 / 3.0))


def test_periodic_training_stages_share_backbone_and_use_matched_step_budget(tmp_path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "run"
    fit = {"atomic_numbers": [1, 8], "atomic_energies_eV": [-4.0, -2.0]}
    manifest = {
        "boundary": "periodic",
        "max_radius": 5.0,
        "split_counts": {"train": 1000, "val": 300, "test": 293},
    }

    stages = build_training_stages(
        python_executable=Path("/opt/ictc/bin/python"),
        data_dir=data_dir,
        output_dir=output_dir,
        manifest=manifest,
        atomic_reference_fit=fit,
    )

    assert [stage["name"] for stage in stages] == [
        "backbone",
        "SR-4-continue",
        "ES-q",
        "ES-mp1",
        "ES-mp2",
    ]
    assert [stage["expected_global_step"] for stage in stages] == [1000, 1500, 500, 500, 500]
    assert [stage["optimizer_steps_this_stage"] for stage in stages] == [1000, 500, 500, 500, 500]
    backbone_final = str(output_dir / "backbone" / "model_final.pth")
    for stage in stages:
        command = stage["command"]
        assert _option(command, "--channels") == "64"
        assert _option(command, "--num-interaction") == "4"
        assert _option(command, "--max-radius") == "5"
        assert _option(command, "--lr-scheduler") == "none"
        assert "--total-charge-conditioning" in command
        assert "--no-shuffle" in command
    assert "--resume-checkpoint" not in stages[0]["command"]
    assert _option(stages[1]["command"], "--resume-checkpoint") == backbone_final
    assert "--resume-training-state" in stages[1]["command"]
    for stage in stages[2:]:
        command = stage["command"]
        assert _option(command, "--resume-checkpoint") == backbone_final
        assert "--finetune" in command
        assert _option(command, "--long-range-boundary") == "periodic"
        assert _option(command, "--long-range-reciprocal-backend") == "mesh_fft"
        assert _option(command, "--long-range-mesh-size") == "32"
        assert _option(command, "--long-range-assignment") == "pcs"
    assert "--long-range-max-multipole-l" not in stages[2]["command"]
    assert _option(stages[3]["command"], "--long-range-max-multipole-l") == "1"
    assert _option(stages[4]["command"], "--long-range-max-multipole-l") == "2"
    for stage in stages[3:]:
        assert _option(stage["command"], "--long-range-multipole-gate-init") == "0.1"
        assert "--long-range-mesh-fft-full-ewald" in stage["command"]


def test_selected_multipole_branches_can_reuse_an_existing_backbone(tmp_path):
    external_backbone = tmp_path / "job56160" / "backbone" / "model_final.pth"
    stages = build_training_stages(
        python_executable=Path("/opt/ictc/bin/python"),
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "run",
        manifest={
            "boundary": "periodic",
            "max_radius": 5.0,
            "split_counts": {"train": 1000, "val": 300, "test": 293},
        },
        atomic_reference_fit={
            "atomic_numbers": [1, 8],
            "atomic_energies_eV": [-4.0, -2.0],
        },
        backbone_checkpoint=external_backbone,
        branches=("ES-mp1", "ES-mp2"),
    )

    assert [stage["name"] for stage in stages] == ["ES-mp1", "ES-mp2"]
    for stage in stages:
        assert _option(stage["command"], "--resume-checkpoint") == str(external_backbone)
        assert "--finetune" in stage["command"]


def test_runner_dry_run_requires_and_records_explicit_water_approval(tmp_path, monkeypatch):
    module = _load_runner_module()
    monkeypatch.setenv("MACE_ICTC_SOURCE_COMMIT", "fixture-commit")
    monkeypatch.setenv("MACE_ICTC_SOURCE_STATUS", "prevalidated-clean")
    monkeypatch.setattr(
        module,
        "_git",
        lambda command: (_ for _ in ()).throw(AssertionError("runtime git should not be used")),
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "val", "test"):
        with h5py.File(data_dir / f"processed_{split}.h5", "w") as handle:
            group = handle.create_group("sample_0")
            group.create_dataset("A", data=np.asarray([1, 1, 8], dtype=np.int64))
            group.create_dataset("y", data=np.float64(-10.0))
    manifest = {
        "processed_data_dir": str(data_dir),
        "theory_id": "revPBE0-D3",
        "boundary": "periodic",
        "max_radius": 5.0,
        "contains_explicit_water": True,
        "total_charge_schema": "per_graph_scalar_v1",
        "total_charge_e": 0.0,
        "charge_background": "none",
        "split_counts": {"train": 1, "val": 1, "test": 1},
        "natoms": 3,
        "source_sha256": "fixture",
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    output_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="approved-explicit-water"):
        module.main(
            [
                "--data-manifest", str(manifest_path),
                "--output-dir", str(output_dir),
                "--dry-run",
            ]
        )

    assert module.main(
        [
            "--data-manifest", str(manifest_path),
            "--output-dir", str(output_dir),
            "--approved-explicit-water",
            "--dry-run",
        ]
    ) == 0
    run_manifest = json.loads((output_dir / "run_manifest.json").read_text())
    commands = json.loads((output_dir / "training_commands.json").read_text())
    assert run_manifest["explicit_water_approval_recorded"] is True
    assert run_manifest["theory_id"] == "revPBE0-D3"
    assert run_manifest["source_commit"] == "fixture-commit"
    assert run_manifest["source_status"] == "prevalidated-clean"
    assert [stage["name"] for stage in commands] == [
        "backbone", "SR-4-continue", "ES-q", "ES-mp1", "ES-mp2"
    ]


def test_runner_dry_run_records_reused_backbone_and_external_controls(tmp_path, monkeypatch):
    module = _load_runner_module()
    monkeypatch.setenv("MACE_ICTC_SOURCE_COMMIT", "fixture-commit")
    monkeypatch.setenv("MACE_ICTC_SOURCE_STATUS", "prevalidated-clean")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "val", "test"):
        with h5py.File(data_dir / f"processed_{split}.h5", "w") as handle:
            group = handle.create_group("sample_0")
            group.create_dataset("A", data=np.asarray([1, 8], dtype=np.int64))
            group.create_dataset("y", data=np.float64(-3.0))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "processed_data_dir": str(data_dir),
                "theory_id": "fixture",
                "boundary": "periodic",
                "max_radius": 5.0,
                "contains_explicit_water": False,
                "total_charge_schema": "per_graph_scalar_v1",
                "split_counts": {"train": 1, "val": 1, "test": 1},
            }
        )
    )
    backbone = tmp_path / "backbone.pth"
    sr_control = tmp_path / "sr.pth"
    esq_control = tmp_path / "esq.pth"
    for path in (backbone, sr_control, esq_control):
        path.write_bytes(b"fixture")
    output_dir = tmp_path / "run"

    assert module.main(
        [
            "--data-manifest", str(manifest_path),
            "--output-dir", str(output_dir),
            "--backbone-checkpoint", str(backbone),
            "--branches", "ES-mp1,ES-mp2",
            "--evaluation-checkpoint", f"SR-4-continue={sr_control}",
            "--evaluation-checkpoint", f"ES-q={esq_control}",
            "--dry-run",
        ]
    ) == 0

    commands = json.loads((output_dir / "training_commands.json").read_text())
    run_manifest = json.loads((output_dir / "run_manifest.json").read_text())
    assert [stage["name"] for stage in commands] == ["ES-mp1", "ES-mp2"]
    assert run_manifest["reused_backbone_checkpoint"] == str(backbone.resolve())
    assert run_manifest["external_evaluation_checkpoints"] == {
        "ES-q": str(esq_control.resolve()),
        "SR-4-continue": str(sr_control.resolve()),
    }
