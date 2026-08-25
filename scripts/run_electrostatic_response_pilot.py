#!/usr/bin/env python3
"""Run the approved shared-backbone electrostatics response pilot."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from mace_ictc.bench.electrostatic_response_pilot import (
    build_training_stages,
    fit_atomic_reference_energies,
)
from mace_ictc.utils.checkpoint_metadata import get_checkpoint_e3_state_dict


SOURCE_ROOT = Path(__file__).resolve().parents[1]


def _named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=/absolute/path")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("checkpoint name and path cannot be empty")
    return name, Path(raw_path)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _git(command: list[str]) -> str:
    return subprocess.check_output(
        ["git", "-C", str(SOURCE_ROOT), *command], text=True
    ).strip()


def _source_identity() -> tuple[str, str, bool]:
    prevalidated_commit = os.environ.get("MACE_ICTC_SOURCE_COMMIT")
    if prevalidated_commit:
        status = os.environ.get("MACE_ICTC_SOURCE_STATUS", "prevalidated-clean")
        return prevalidated_commit, status, False
    status = _git(["status", "--porcelain"])
    return _git(["rev-parse", "HEAD"]), status, bool(status)


def _gpu_memory_for_pid(pid: int) -> float | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    used = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0] == str(pid):
            try:
                used.append(float(fields[1]))
            except ValueError:
                pass
    return sum(used) if used else None


def _run_monitored(command: list[str], *, env: dict[str, str]) -> dict:
    print("COMMAND " + json.dumps(command), flush=True)
    start = time.perf_counter()
    process = subprocess.Popen(command, env=env)
    peak_gpu_memory_mb = None
    while process.poll() is None:
        current = _gpu_memory_for_pid(process.pid)
        if current is not None:
            peak_gpu_memory_mb = max(peak_gpu_memory_mb or 0.0, current)
        time.sleep(2.0)
    elapsed = time.perf_counter() - start
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    return {
        "wall_seconds": elapsed,
        "peak_gpu_memory_mb_nvidia_smi": peak_gpu_memory_mb,
        "return_code": int(process.returncode),
    }


def _audit_checkpoint(path: Path, *, expected_global_step: int) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    actual_step = int(checkpoint.get("global_step", -1))
    if actual_step != int(expected_global_step):
        raise RuntimeError(
            f"checkpoint global_step mismatch for {path}: {actual_step} != {expected_global_step}"
        )
    state, state_source = get_checkpoint_e3_state_dict(checkpoint)
    nonfinite = [
        name
        for name, value in state.items()
        if torch.is_tensor(value)
        and (value.is_floating_point() or value.is_complex())
        and not torch.isfinite(value).all()
    ]
    if nonfinite:
        raise RuntimeError(f"checkpoint contains non-finite tensors: {nonfinite[:10]}")
    return {
        "path": str(path.resolve()),
        "epoch": int(checkpoint.get("epoch", -1)),
        "global_step": actual_step,
        "state_source": state_source,
        "state_tensors": len(state),
        "finite": True,
    }


def _validate_manifest(manifest: dict, *, explicit_water_approved: bool) -> Path:
    if manifest.get("theory_id") in (None, "", "mixed"):
        raise RuntimeError("pilot requires one explicit non-mixed theory_id")
    if manifest.get("boundary") not in {"nonperiodic", "periodic", "slab"}:
        raise RuntimeError("pilot requires a supported boundary")
    if manifest.get("total_charge_schema") != "per_graph_scalar_v1":
        raise RuntimeError("pilot requires canonical per-graph total_charge")
    if manifest.get("contains_explicit_water") is True:
        if not explicit_water_approved:
            raise RuntimeError("explicit-water manifest requires --approved-explicit-water")
        if manifest.get("total_charge_e") != 0.0 or manifest.get("charge_background") != "none":
            raise RuntimeError("approved Cheng-water scope requires Q_total=0 and no background")
    data_dir = Path(manifest["processed_data_dir"]).resolve()
    for split in ("train", "val", "test"):
        path = data_dir / f"processed_{split}.h5"
        if not path.is_file():
            raise FileNotFoundError(path)
    return data_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approved-explicit-water", action="store_true")
    parser.add_argument("--evaluation-splits", default="val,test")
    parser.add_argument("--backbone-checkpoint", type=Path)
    parser.add_argument(
        "--branches",
        default="SR-4-continue,ES-q,ES-mp1,ES-mp2",
        help="Comma-separated matched branches to train",
    )
    parser.add_argument(
        "--evaluation-checkpoint",
        action="append",
        type=_named_path,
        default=[],
        help="Existing NAME=PATH control to include in every response evaluation",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = args.data_manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    data_dir = _validate_manifest(
        manifest,
        explicit_water_approved=bool(args.approved_explicit_water),
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "complete.json").exists():
        raise FileExistsError(f"completed output directory already exists: {output_dir}")
    source_commit, source_status, source_dirty = _source_identity()
    if source_dirty and not args.dry_run:
        raise RuntimeError("source worktree must be clean for a real pilot run")
    backbone_checkpoint = (
        args.backbone_checkpoint.resolve() if args.backbone_checkpoint is not None else None
    )
    if backbone_checkpoint is not None and not backbone_checkpoint.is_file():
        raise FileNotFoundError(backbone_checkpoint)
    branches = tuple(value.strip() for value in args.branches.split(",") if value.strip())
    external_evaluation_checkpoints = [
        (name, path.resolve()) for name, path in args.evaluation_checkpoint
    ]
    for _, path in external_evaluation_checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    external_names = [name for name, _ in external_evaluation_checkpoints]
    if len(set(external_names)) != len(external_names):
        raise RuntimeError("external evaluation checkpoint names must be unique")

    atomic_fit = fit_atomic_reference_energies(data_dir / "processed_train.h5")
    stages = build_training_stages(
        python_executable=Path(sys.executable),
        data_dir=data_dir,
        output_dir=output_dir,
        manifest=manifest,
        atomic_reference_fit=atomic_fit,
        backbone_checkpoint=backbone_checkpoint,
        branches=branches,
    )
    trained_names = [stage["name"] for stage in stages if stage["name"] != "backbone"]
    overlap = set(external_names) & set(trained_names)
    if overlap:
        raise RuntimeError(f"evaluation checkpoint names overlap trained branches: {sorted(overlap)}")
    for stage in stages:
        Path(stage["final_checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "atomic_reference_fit.json", atomic_fit)
    _write_json(output_dir / "training_commands.json", stages)
    run_manifest = {
        "data_manifest": str(manifest_path),
        "data_source_sha256": manifest.get("source_sha256"),
        "theory_id": manifest["theory_id"],
        "boundary": manifest["boundary"],
        "contains_explicit_water": manifest.get("contains_explicit_water"),
        "explicit_water_approval_recorded": bool(args.approved_explicit_water),
        "source_root": str(SOURCE_ROOT),
        "source_commit": source_commit,
        "source_status": source_status,
        "python_executable": sys.executable,
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "stages": [stage["name"] for stage in stages],
        "reused_backbone_checkpoint": (
            str(backbone_checkpoint) if backbone_checkpoint is not None else None
        ),
        "external_evaluation_checkpoints": {
            name: str(path) for name, path in sorted(external_evaluation_checkpoints)
        },
    }
    _write_json(output_dir / "run_manifest.json", run_manifest)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "output_dir": str(output_dir)}, indent=2))
        return 0

    env = os.environ.copy()
    previous_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(SOURCE_ROOT)
        if not previous_pythonpath
        else str(SOURCE_ROOT) + os.pathsep + previous_pythonpath
    )
    if backbone_checkpoint is not None:
        _write_json(
            output_dir / "reused_backbone_audit.json",
            _audit_checkpoint(backbone_checkpoint, expected_global_step=1000),
        )
    stage_records = []
    natoms = int(manifest.get("natoms", 0))
    for stage in stages:
        record = {
            "name": stage["name"],
            "optimizer_steps_this_stage": stage["optimizer_steps_this_stage"],
            "structures_seen": stage["optimizer_steps_this_stage"],
            "atoms_seen": stage["optimizer_steps_this_stage"] * natoms if natoms else None,
            **_run_monitored(stage["command"], env=env),
        }
        record["checkpoint_audit"] = _audit_checkpoint(
            Path(stage["final_checkpoint"]),
            expected_global_step=stage["expected_global_step"],
        )
        stage_records.append(record)
        _write_json(output_dir / "training_stage_records.json", stage_records)

    evaluation_checkpoints = list(external_evaluation_checkpoints) + [
        (stage["name"], Path(stage["final_checkpoint"]))
        for stage in stages
        if stage["name"] != "backbone"
    ]
    evaluation_records = []
    evaluation_script = SOURCE_ROOT / "scripts/evaluate_electrostatic_response.py"
    splits = [value.strip() for value in args.evaluation_splits.split(",") if value.strip()]
    for split in splits:
        evaluation_dir = output_dir / "evaluation" / split
        command = [
            sys.executable,
            str(evaluation_script),
            "--data-dir", str(data_dir),
            "--data-manifest", str(manifest_path),
            "--split", split,
            "--output-dir", str(evaluation_dir),
            "--device", "cuda",
            "--batch-size", "1",
            "--num-workers", "0",
        ]
        for checkpoint_name, checkpoint_path in evaluation_checkpoints:
            command += ["--checkpoint", f"{checkpoint_name}={checkpoint_path}"]
        record = {"split": split, **_run_monitored(command, env=env)}
        completion = json.loads((evaluation_dir / "complete.json").read_text())
        if not completion.get("pass"):
            raise RuntimeError(f"response evaluation failed its completion gate: {split}")
        record["completion"] = completion
        evaluation_records.append(record)
        _write_json(output_dir / "evaluation_records.json", evaluation_records)

    completion = {
        "pass": True,
        "source_commit": source_commit,
        "training_stages": [record["name"] for record in stage_records],
        "evaluation_splits": splits,
        "training_stage_records": str(output_dir / "training_stage_records.json"),
        "evaluation_records": str(output_dir / "evaluation_records.json"),
    }
    _write_json(output_dir / "complete.json", completion)
    print(json.dumps(completion, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
