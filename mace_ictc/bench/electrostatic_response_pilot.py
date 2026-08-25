"""Command and provenance helpers for the matched short-step electrostatics pilot."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np


def fit_atomic_reference_energies(train_h5: Path) -> dict:
    """Fit and fully record the minimum-norm composition energy baseline."""
    compositions: list[dict[int, int]] = []
    energies: list[float] = []
    elements: set[int] = set()
    with h5py.File(train_h5, "r") as handle:
        for key in handle:
            atomic_numbers = np.asarray(handle[key]["A"], dtype=np.int64)
            unique, counts = np.unique(atomic_numbers, return_counts=True)
            composition = {int(z): int(count) for z, count in zip(unique, counts)}
            compositions.append(composition)
            elements.update(composition)
            energies.append(float(handle[key]["y"][()]))
    if not compositions:
        raise ValueError(f"training H5 contains no samples: {train_h5}")
    ordered = sorted(elements)
    column = {atomic_number: index for index, atomic_number in enumerate(ordered)}
    design = np.zeros((len(compositions), len(ordered)), dtype=np.float64)
    for row, composition in enumerate(compositions):
        for atomic_number, count in composition.items():
            design[row, column[atomic_number]] = count
    target = np.asarray(energies, dtype=np.float64)
    values, _, rank, singular_values = np.linalg.lstsq(design, target, rcond=None)
    residual = design @ values - target
    return {
        "atomic_numbers": ordered,
        "atomic_energies_eV": values.tolist(),
        "method": "minimum_norm_least_squares_total_energy_vs_composition",
        "num_structures": len(compositions),
        "num_elements": len(ordered),
        "design_rank": int(rank),
        "rank_deficient": bool(rank < len(ordered)),
        "singular_values": singular_values.tolist(),
        "fit_rmse_eV": float(np.sqrt(np.mean(np.square(residual)))),
        "fit_mae_eV": float(np.mean(np.abs(residual))),
    }


def _stage(
    *,
    name: str,
    common: list[str],
    output_dir: Path,
    epochs: int,
    max_steps: int,
    optimizer_steps_this_stage: int,
    extra: list[str] | None = None,
) -> dict:
    stage_dir = output_dir / name
    best = stage_dir / "model_best.pth"
    final = stage_dir / "model_final.pth"
    command = common + [
        "--epochs", str(int(epochs)),
        "--max-steps", str(int(max_steps)),
        "--checkpoint", str(best),
        "--final-checkpoint", str(final),
    ] + list(extra or [])
    return {
        "name": name,
        "command": command,
        "checkpoint": str(best),
        "final_checkpoint": str(final),
        "expected_global_step": int(max_steps),
        "optimizer_steps_this_stage": int(optimizer_steps_this_stage),
    }


def build_training_stages(
    *,
    python_executable: Path,
    data_dir: Path,
    output_dir: Path,
    manifest: dict,
    atomic_reference_fit: dict,
    backbone_steps: int = 1000,
    branch_steps: int = 500,
    batch_size: int = 1,
    seed: int = 0,
    backbone_checkpoint: Path | None = None,
    branches: tuple[str, ...] = ("SR-4-continue", "ES-q", "ES-mp1", "ES-mp2"),
) -> list[dict]:
    """Build the shared backbone and four matched branch commands."""
    boundary = str(manifest["boundary"])
    if boundary not in {"nonperiodic", "periodic", "slab"}:
        raise ValueError(f"unsupported boundary: {boundary!r}")
    radius = float(manifest.get("max_radius", manifest.get("cutoff_angstrom", 5.0)))
    train_count = int(manifest["split_counts"]["train"])
    if train_count < 1 or batch_size < 1:
        raise ValueError("train count and batch size must be positive")
    steps_per_epoch = int(math.ceil(train_count / batch_size))
    backbone_epochs = max(1, int(math.ceil(backbone_steps / steps_per_epoch)))
    branch_epochs = max(1, int(math.ceil(branch_steps / steps_per_epoch)))
    numbers = [int(value) for value in atomic_reference_fit["atomic_numbers"]]
    energies = [float(value) for value in atomic_reference_fit["atomic_energies_eV"]]
    common = [
        str(python_executable), "-m", "mace_ictc.cli.train",
        "--data-dir", str(data_dir),
        "--batch-size", str(int(batch_size)),
        "--seed", str(int(seed)),
        "--device", "cuda",
        "--dtype", "float32",
        "--channels", "64",
        "--num-interaction", "4",
        "--lmax", "2",
        "--max-ell", "2",
        "--correlation", "2",
        "--max-radius", f"{radius:g}",
        "--product-backend", "ictd-bridge-u",
        "--angular-basis", "ictd",
        "--total-charge-conditioning",
        "--atomic-energy-keys", ",".join(str(value) for value in numbers),
        "--atomic-energy-values=" + ",".join(f"{value:.17g}" for value in energies),
        "--lr-scheduler", "none",
        "--no-shuffle",
        "--num-workers", "4",
        "--log-interval", "10",
    ]
    allowed_branches = ("SR-4-continue", "ES-q", "ES-mp1", "ES-mp2")
    unknown = set(branches) - set(allowed_branches)
    if unknown:
        raise ValueError(f"unsupported branches: {sorted(unknown)}")
    if len(set(branches)) != len(branches):
        raise ValueError("branches must not contain duplicates")
    selected = set(branches)

    stages = []
    if backbone_checkpoint is None:
        stages.append(
            _stage(
                name="backbone",
                common=common,
                output_dir=output_dir,
                epochs=backbone_epochs,
                max_steps=backbone_steps,
                optimizer_steps_this_stage=backbone_steps,
            )
        )
        backbone_final = stages[0]["final_checkpoint"]
    else:
        backbone_final = str(Path(backbone_checkpoint))
    if "SR-4-continue" in selected:
        stages.append(
            _stage(
                name="SR-4-continue",
                common=common,
                output_dir=output_dir,
                epochs=backbone_epochs + branch_epochs,
                max_steps=backbone_steps + branch_steps,
                optimizer_steps_this_stage=branch_steps,
                extra=[
                    "--resume-checkpoint", backbone_final,
                    "--resume-training-state",
                ],
            )
        )
    long_range = [
        "--long-range-mode", "reciprocal-spectral-v1",
        "--long-range-boundary", boundary,
    ]
    if boundary != "nonperiodic":
        long_range += [
            "--long-range-reciprocal-backend", "mesh_fft",
            "--long-range-mesh-size", "32",
            "--long-range-assignment", "pcs",
        ]
        if boundary == "slab":
            long_range += ["--long-range-slab-padding-factor", "2"]
    warm_start = ["--resume-checkpoint", backbone_final, "--finetune"]
    if "ES-q" in selected:
        stages.append(
            _stage(
                name="ES-q",
                common=common,
                output_dir=output_dir,
                epochs=branch_epochs,
                max_steps=branch_steps,
                optimizer_steps_this_stage=branch_steps,
                extra=long_range + warm_start,
            )
        )
    for max_multipole_l in (1, 2):
        name = f"ES-mp{max_multipole_l}"
        if name not in selected:
            continue
        multipole = long_range + [
            "--long-range-max-multipole-l", str(max_multipole_l),
            "--long-range-multipole-gate-init", "0.1",
        ]
        if boundary != "nonperiodic":
            multipole.append("--long-range-mesh-fft-full-ewald")
        stages.append(
            _stage(
                name=name,
                common=common,
                output_dir=output_dir,
                epochs=branch_epochs,
                max_steps=branch_steps,
                optimizer_steps_this_stage=branch_steps,
                extra=multipole + warm_start,
            )
        )
    return stages
