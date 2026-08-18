#!/usr/bin/env python3
"""Validate one dry benchmark manifest and launch one model's 50-epoch pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


MODELS = ("SR-4", "SR-4-param", "SR-8", "ES-q", "ES-mp2")


def fit_atomic_reference_energies(train_h5: Path) -> tuple[list[int], list[float]]:
    """Least-squares composition baseline for one internally consistent theory level."""
    compositions: list[dict[int, int]] = []
    energies: list[float] = []
    elements: set[int] = set()
    with h5py.File(train_h5, "r") as handle:
        for key in handle:
            atomic_numbers = np.asarray(handle[key]["A"], dtype=np.int64)
            unique, counts = np.unique(atomic_numbers, return_counts=True)
            composition = {int(z): int(n) for z, n in zip(unique, counts)}
            compositions.append(composition)
            elements.update(composition)
            energies.append(float(handle[key]["y"][()]))
    ordered = sorted(elements)
    design = np.zeros((len(compositions), len(ordered)), dtype=np.float64)
    column = {z: index for index, z in enumerate(ordered)}
    for row, composition in enumerate(compositions):
        for z, count in composition.items():
            design[row, column[z]] = count
    values, _, rank, _ = np.linalg.lstsq(design, np.asarray(energies), rcond=None)
    if rank != len(ordered):
        raise RuntimeError(f"atomic composition fit is rank deficient ({rank} < {len(ordered)})")
    return ordered, values.tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--model-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="resume the selected model from a MACE-ICTC checkpoint",
    )
    parser.add_argument(
        "--resume-training-state",
        action="store_true",
        help="restore optimizer/global-step/epoch state with --resume-checkpoint",
    )
    parser.add_argument("--dry-run", action="store_true", help="write the resolved command without launching training")
    args = parser.parse_args()
    if args.resume_training_state and args.resume_checkpoint is None:
        parser.error("--resume-training-state requires --resume-checkpoint")
    if args.resume_checkpoint is not None and not args.resume_checkpoint.is_file():
        parser.error(f"resume checkpoint does not exist: {args.resume_checkpoint}")
    meta = json.loads(args.data_manifest.read_text())
    if meta.get("contains_explicit_water") is not False:
        raise RuntimeError("pilot requires manifest field contains_explicit_water=false")
    if meta.get("theory_id") in (None, "", "mixed"):
        raise RuntimeError("pilot requires one non-mixed theory_id")
    data_dir = Path(meta["processed_data_dir"]).resolve()
    for split in ("train", "val"):
        if not (data_dir / f"processed_{split}.h5").is_file():
            raise FileNotFoundError(data_dir / f"processed_{split}.h5")

    atomic_numbers, atomic_energies = fit_atomic_reference_energies(data_dir / "processed_train.h5")

    name = MODELS[args.model_index]
    num_interaction = 8 if name == "SR-8" else 4
    command = [
        sys.executable, "-m", "mace_ictc.cli.train",
        "--data-dir", str(data_dir),
        "--epochs", "50", "--seed", "0", "--device", "cuda", "--dtype", "float32",
        "--num-interaction", str(num_interaction), "--channels", "64",
        "--product-backend", "ictd-bridge-u", "--angular-basis", "ictd",
        "--total-charge-conditioning",
        "--atomic-energy-keys", ",".join(str(z) for z in atomic_numbers),
        "--atomic-energy-values=" + ",".join(f"{value:.17g}" for value in atomic_energies),
        "--checkpoint", str(args.output_dir / name / "model.pth"),
    ]
    if name.startswith("ES-"):
        boundary = str(meta["boundary"])
        command += ["--long-range-mode", "reciprocal-spectral-v1", "--long-range-boundary", boundary]
        if boundary == "nonperiodic":
            command += ["--long-range-reciprocal-backend", "direct_kspace"]
        else:
            command += ["--long-range-reciprocal-backend", "mesh_fft", "--long-range-mesh-size", "32"]
        if name == "ES-mp2":
            command += ["--long-range-max-multipole-l", "2"]
            if boundary != "nonperiodic":
                command += ["--long-range-mesh-fft-full-ewald"]
    if args.resume_checkpoint is not None:
        command += ["--resume-checkpoint", str(args.resume_checkpoint.resolve())]
        if args.resume_training_state:
            command += ["--resume-training-state"]
    (args.output_dir / name).mkdir(parents=True, exist_ok=True)
    (args.output_dir / "atomic_reference_fit.json").write_text(json.dumps({
        "theory_id": meta["theory_id"],
        "atomic_numbers": atomic_numbers,
        "atomic_energies_eV": atomic_energies,
        "method": "least_squares_total_energy_vs_composition_on_train_split",
    }, indent=2) + "\n")
    (args.output_dir / f"{name}.command.json").write_text(json.dumps(command, indent=2) + "\n")
    if args.dry_run:
        return 0
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
