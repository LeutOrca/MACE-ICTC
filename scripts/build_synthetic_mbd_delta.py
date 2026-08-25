#!/usr/bin/env python3
"""Build a small nonperiodic dense-MBD teacher dataset from audited 4 A/8 A graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from mace_ictc.synthetic_mbd_delta import build_synthetic_delta_h5


def select_frame_indices(num_frames: int, count: int, *, seed: int) -> list[int]:
    if num_frames <= 0:
        raise ValueError("source dataset contains no frames")
    if count <= 0 or count > num_frames:
        raise ValueError(f"count must be in [1, {num_frames}], got {count}")
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(num_frames, size=count, replace=False))


def _audit_source(path: Path, regular_cutoff: float, dispersion_cutoff: float) -> int:
    with h5py.File(path, "r") as h5:
        actual_regular = float(h5.attrs.get("regular_cutoff_A", 0.0))
        actual_dispersion = float(h5.attrs.get("dispersion_cutoff_A", 0.0))
        if abs(actual_regular - regular_cutoff) > 1.0e-9:
            raise ValueError(
                f"{path} regular_cutoff_A={actual_regular}, expected {regular_cutoff}"
            )
        if abs(actual_dispersion - dispersion_cutoff) > 1.0e-9:
            raise ValueError(
                f"{path} dispersion_cutoff_A={actual_dispersion}, expected {dispersion_cutoff}"
            )
        if not bool(h5.attrs.get("explicit_dispersion_edges", False)):
            raise ValueError(f"{path} is missing explicit dispersion edges")
        return len(h5)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-train-h5", type=Path, required=True)
    parser.add_argument("--source-val-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--regular-cutoff", type=float, default=4.0)
    parser.add_argument("--dispersion-cutoff", type=float, default=8.0)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_total = _audit_source(
        args.source_train_h5, args.regular_cutoff, args.dispersion_cutoff
    )
    val_total = _audit_source(
        args.source_val_h5, args.regular_cutoff, args.dispersion_cutoff
    )
    train_indices = select_frame_indices(train_total, args.train_count, seed=args.seed)
    val_indices = select_frame_indices(val_total, args.val_count, seed=args.seed + 1)
    train_report = build_synthetic_delta_h5(
        args.source_train_h5,
        args.output_dir / "processed_train.h5",
        frame_indices=train_indices,
    )
    val_report = build_synthetic_delta_h5(
        args.source_val_h5,
        args.output_dir / "processed_val.h5",
        frame_indices=val_indices,
    )
    report = {
        "schema": "mace-ictc-synthetic-mbd-delta-build-v1",
        "purpose": "nonperiodic MBD identifiability gate; not a physical reference",
        "regular_cutoff_A": args.regular_cutoff,
        "dispersion_cutoff_A": args.dispersion_cutoff,
        "selection_seed": args.seed,
        "train_indices": train_indices,
        "validation_indices": val_indices,
        "train": train_report,
        "validation": val_report,
    }
    (args.output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "train_frames": len(train_indices),
        "validation_frames": len(val_indices),
    }, indent=2))


if __name__ == "__main__":
    main()
