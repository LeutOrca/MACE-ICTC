#!/usr/bin/env python3
"""Generate synthetic benzene MD data for MBD stability study.

Uses ASE + EMT calculator to generate a short MD trajectory of benzene (C6H6),
saves as extended XYZ, then preprocesses to H5 format for training.

Usage:
    conda activate ictc
    python scripts/generate_md17_data.py --n-steps 200 --data-dir ../data/mace-ictc/real/md17-benzene
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Ensure mace_ictc is importable
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo not in sys.path:
    sys.path.insert(0, _repo)


def parse_hin(hin):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--max-radius", type=float, default=5.0)
    ap.add_argument("--data-dir", default="../data/mace-ictc/real/md17-benzene")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(hin)


def run_md(n_steps, timestep=0.5, temperature=300):
    """ASE NVE MD with EMT."""
    from ase.build import molecule
    from ase.calculators.emt import EMT
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase import units

    atoms = molecule("C6H6")
    atoms.center(vacuum=3.0)
    atoms.calc = EMT()

    # Initial velocities from Maxwell-Boltzmann (ASE >= 3.23 API)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

    dyn = VelocityVerlet(atoms, timestep * units.fs)

    frames = []
    for step in range(n_steps):
        dyn.run(1)
        # Collect snapshot
        atoms_copy = atoms.copy()
        frames.append(atoms_copy)

    return frames


def frames_to_xyz(frames, path):
    """Save list of ASE Atoms to extended XYZ."""
    from ase.io import write
    write(path, frames, format="extxyz", write_results=False)
    # Rewrite with force/energy in comment line (ASE extended XYZ default)
    # ASE >= 3.22 writes forces automatically
    print(f"Saved {len(frames)} frames to {path}")


def preprocess_data(data_dir, prefix, max_radius):
    """Run the MACE-ICTC preprocessing pipeline on an XYZ file."""
    from mace_ictc.data.preprocessing import (
        extract_data_blocks,
        save_set,
        save_to_h5_parallel,
    )

    xyz_path = os.path.join(data_dir, f"{prefix}.xyz")
    print(f"Reading {xyz_path}...")
    blocks, raw_E, correction_E, cell_list, pbc_list, stress_list = extract_data_blocks(xyz_path)

    print(f"Extracted {len(blocks)} frames")
    print(f"Saving intermediate files to {data_dir}/...")
    save_set(
        prefix=prefix,
        indices=list(range(len(blocks))),
        blocks=blocks,
        raw_E=raw_E,
        correction_E=correction_E,
        cell_list=cell_list,
        pbc_list=pbc_list,
        stress_list=stress_list,
        output_dir=data_dir,
    )

    print(f"Generating processed_{prefix}.h5 (max_radius={max_radius})...")
    save_to_h5_parallel(
        prefix=prefix,
        max_radius=max_radius,
        num_workers=4,
        data_dir=data_dir,
    )
    print(f"Done: {os.path.join(data_dir, f'processed_{prefix}.h5')}")


def main(argv=None):
    args = parse_hin(argv)

    os.makedirs(args.data_dir, exist_ok=True)
    np.random.seed(args.seed)

    # Generate MD trajectory
    print(f"Running ASE EMT MD: {args.n_steps} steps...")
    all_frames = run_md(n_steps=args.n_steps)

    # Split train/val
    train_frames = all_frames[: args.n_train]
    val_frames = all_frames[args.n_train : args.n_train + args.n_val]

    # Save XYZ files
    frames_to_xyz(train_frames, os.path.join(args.data_dir, "train.xyz"))
    frames_to_xyz(val_frames, os.path.join(args.data_dir, "val.xyz"))

    # Preprocess
    print("Preprocessing train set...")
    preprocess_data(args.data_dir, "train", args.max_radius)
    print("Preprocessing val set...")
    preprocess_data(args.data_dir, "val", args.max_radius)

    print("Data generation complete!")


if __name__ == "__main__":
    main()
