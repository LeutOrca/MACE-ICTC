#!/usr/bin/env python3
"""Generate multi-system MD data for MBD stability study.

Generates MD trajectories for ethanol, uracil, aspirin (benzene already done),
combines into a multi-system dataset, fits E0 energies, and preprocesses to H5.

Systems: benzene (C6H6, 12 atoms), ethanol (C2H5OH, 9 atoms),
         uracil (C4H4N2O2, 12 atoms), aspirin (C9H8O4, 21 atoms)

Usage:
    conda activate ictc
    python scripts/generate_multisystem_data.py --n-steps 200 --data-dir ../data/mace-ictc/real/md17-multi
"""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np

_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo not in sys.path:
    sys.path.insert(0, _repo)

# ASE G2 database molecule names (verified available in environment)
# Together H/C/N/O coverage: C6H6(H,C) + C2H6CHOH(H,C,O) + C4H4NH(H,C,N)
SYSTEMS = {
    "benzene": "C6H6",         # 12 atoms, H/C
    "ethanol": "C2H6CHOH",     # 12 atoms, H/C/O
    "pyrrole": "C4H4NH",       # 10 atoms, H/C/N
}

def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--n-train-per", type=int, default=40)
    ap.add_argument("--n-val-per", type=int, default=10)
    ap.add_argument("--max-radius", type=float, default=5.0)
    ap.add_argument("--data-dir", default="../data/mace-ictc/real/md17-multi")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def run_md_for_molecule(mol_name, n_steps, timestep=0.5, temperature=300):
    """ASE NVE MD with EMT for a specific molecule."""
    from ase.build import molecule
    from ase.calculators.emt import EMT
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase import units

    atoms = molecule(mol_name)
    atoms.center(vacuum=3.0)
    atoms.calc = EMT()
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)
    dyn = VelocityVerlet(atoms, timestep * units.fs)

    frames = []
    for step in range(n_steps):
        dyn.run(1)
        frames.append(atoms.copy())
    return frames


def frames_to_xyz(frames, path):
    from ase.io import write
    write(path, frames, format="extxyz", write_results=False)
    print(f"  Saved {len(frames)} frames to {path}")


def preprocess_system(data_dir, system_name, prefix, max_radius):
    """Run preprocessing on a single system's XYZ."""
    from mace_ictc.data.preprocessing import extract_data_blocks, save_set, save_to_h5_parallel

    xyz_path = os.path.join(data_dir, "by_system", system_name, f"{prefix}.xyz")
    blocks, raw_E, correction_E, cell_list, pbc_list, stress_list = extract_data_blocks(xyz_path)
    print(f"  {system_name} {prefix}: {len(blocks)} frames, E range: {min(raw_E):.3f} - {max(raw_E):.3f}")

    out_dir = os.path.join(data_dir, "by_system", system_name)
    save_set(prefix=prefix, indices=list(range(len(blocks))), blocks=blocks,
             raw_E=raw_E, correction_E=correction_E, cell_list=cell_list,
             pbc_list=pbc_list, stress_list=stress_list, output_dir=out_dir)
    save_to_h5_parallel(prefix=prefix, max_radius=max_radius, num_workers=1, data_dir=out_dir)


def merge_h5_files(input_dirs, output_path, split_indices):
    """Merge multiple per-system H5 files into one multi-system file.

    Adds a 'system_id' attribute to each sample for tracking.
    """
    import h5py

    sample_idx = 0
    max_edges = 0
    max_atoms = 0
    node_counts = []
    edge_counts = []
    system_ids = []
    system_boundaries = []

    with h5py.File(output_path, "w") as f_out:
        for sys_id, (sys_name, h5_dir) in enumerate(input_dirs):
            h5_path = os.path.join(h5_dir, f"processed_{split_indices}.h5")
            if not os.path.exists(h5_path):
                print(f"  WARNING: {h5_path} not found, skipping {sys_name}")
                continue

            with h5py.File(h5_path, "r") as f_in:
                keys = sorted(f_in.keys(), key=lambda k: int(k.split("_", 1)[1]))
                n_frames = len(keys)
                for local_idx, key in enumerate(keys):
                    g_in = f_in[key]
                    g_out = f_out.create_group(f"sample_{sample_idx}")
                    for ds_name in g_in:
                        dset = g_in[ds_name]
                        if dset.shape == ():  # scalar
                            g_out.create_dataset(ds_name, data=dset[()])
                        else:
                            g_out.create_dataset(ds_name, data=dset[:])
                    # Add system metadata
                    g_out.attrs["system"] = sys_name
                    g_out.attrs["system_id"] = sys_id
                    g_out.attrs["local_idx"] = local_idx

                    n_e = int(g_in["edge_src"].shape[0])
                    n_a = int(g_in["pos"].shape[0])
                    max_edges = max(max_edges, n_e)
                    max_atoms = max(max_atoms, n_a)
                    node_counts.append(n_a)
                    edge_counts.append(n_e)
                    system_ids.append(sys_id)
                    sample_idx += 1

                if n_frames > 0:
                    system_boundaries.append((sys_name, sample_idx - n_frames, sample_idx - 1))

        f_out.attrs["max_edges"] = max_edges
        f_out.attrs["max_atoms"] = max_atoms
        f_out.attrs["num_systems"] = len(input_dirs)
        f_out.attrs["total_samples"] = sample_idx

        np.savez(output_path + ".counts.npz",
                 node_counts=np.array(node_counts, dtype=np.int64),
                 edge_counts=np.array(edge_counts, dtype=np.int64),
                 system_ids=np.array(system_ids, dtype=np.int64))

    print(f"Merged {sample_idx} samples from {len(input_dirs)} systems -> {output_path}")
    for name, start, end in system_boundaries:
        print(f"  {name}: samples {start}-{end} ({end - start + 1} frames)")


def fit_e0_from_h5(h5_path, atomic_numbers):
    """Fit atomic reference energies E0 from multi-system H5 data.

    Solves: min ||y_i - sum_j count_i(j) * E0_j||^2
    subject to E0_j <= 0 (optional bound).
    """
    import h5py

    z_list = sorted(set(atomic_numbers))
    z_to_idx = {z: i for i, z in enumerate(z_list)}
    n_z = len(z_list)

    rows = []
    targets = []
    with h5py.File(h5_path, "r") as f:
        for k in f.keys():
            A = f[k]["A"][:]
            y = float(f[k]["y"][()])
            row = np.zeros(n_z, dtype=np.float64)
            for a in A:
                a_int = int(a)
                if a_int in z_to_idx:
                    row[z_to_idx[a_int]] += 1
            rows.append(row)
            targets.append(y)

    M = np.array(rows, dtype=np.float64)
    b = np.array(targets, dtype=np.float64)

    # Unconstrained least squares (ensure 2D for single-system edge case)
    M = np.atleast_2d(M)
    b = np.atleast_1d(b)
    e0, residuals, rank, sv = np.linalg.lstsq(M, b, rcond=None)
    # Clamp to <= 0 (physical: atomic energies are negative)
    e0 = np.minimum(e0, 0.0)

    e0_dict = {z: float(e0[z_to_idx[z]]) for z in z_list}
    return e0_dict, z_list, [float(e0[z_to_idx[z]]) for z in z_list]


def main(argv=None):
    args = parse_args(argv)

    os.makedirs(args.data_dir, exist_ok=True)
    np.random.seed(args.seed)

    # Map of system name -> ASE G2 molecule identifier
    system_map = {
        "benzene": "C6H6",         # 12 atoms, H/C
        "ethanol": "C2H6CHOH",     # 12 atoms, H/C/O
        "pyrrole": "C4H4NH",       # 10 atoms, H/C/N
    }

    # Step 1: Generate MD trajectories
    print("=" * 60)
    print("Step 1: Generating MD trajectories")
    print("=" * 60)
    for sys_name, mol_id in system_map.items():
        if sys_name == "benzene":
            print(f"Skipping {sys_name} (already generated in Phase 1)")
            continue
        sys_dir = os.path.join(args.data_dir, "by_system", sys_name)
        os.makedirs(sys_dir, exist_ok=True)

        print(f"Generating {sys_name} ({mol_id})...")
        try:
            frames = run_md_for_molecule(mol_id, args.n_steps)
        except Exception as e:
            print(f"  ERROR building {mol_id}: {e}, skipping")
            continue

        train_frames = frames[:args.n_train_per]
        val_frames = frames[args.n_train_per:args.n_train_per + args.n_val_per]

        frames_to_xyz(train_frames, os.path.join(sys_dir, "train.xyz"))
        frames_to_xyz(val_frames, os.path.join(sys_dir, "val.xyz"))

    # Step 2: Preprocess each system
    print("\n" + "=" * 60)
    print("Step 2: Preprocessing per-system H5 files")
    print("=" * 60)
    for sys_name in system_map:
        sys_dir = os.path.join(args.data_dir, "by_system", sys_name)
        if not os.path.exists(os.path.join(sys_dir, "train.xyz")):
            continue
        for prefix in ["train", "val"]:
            try:
                preprocess_system(args.data_dir, sys_name, prefix, args.max_radius)
            except Exception as e:
                print(f"  ERROR preprocessing {sys_name}/{prefix}: {e}")

    # Step 3: Merge into multi-system H5
    print("\n" + "=" * 60)
    print("Step 3: Merging into multi-system H5")
    print("=" * 60)

    input_dirs = [(name, os.path.join(args.data_dir, "by_system", name))
                  for name in system_map
                  if os.path.exists(os.path.join(args.data_dir, "by_system", name,
                                                 "processed_train.h5"))]

    merge_h5_files(input_dirs,
                   os.path.join(args.data_dir, "processed_train.h5"),
                   "train")
    merge_h5_files(input_dirs,
                   os.path.join(args.data_dir, "processed_val.h5"),
                   "val")

    # Step 4: Fit E0
    print("\n" + "=" * 60)
    print("Step 4: Fitting E0 energies")
    print("=" * 60)
    train_h5 = os.path.join(args.data_dir, "processed_train.h5")
    atomic_numbers = [1, 6, 7, 8]
    e0_dict, keys, values = fit_e0_from_h5(train_h5, atomic_numbers)
    print(f"E0 fit: {e0_dict}")
    print(f"Atomic energy keys: {keys}")
    print(f"Atomic energy values: {values}")
    print(f"\nUse CLI args: --atomic-energy-keys \"{','.join(map(str,keys))}\" "
          f"--atomic-energy-values \"{','.join(f'{v:.4f}' for v in values)}\"")

    print("\n" + "=" * 60)
    print("Multi-system data generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
