#!/usr/bin/env python3
"""Split ColabFit graphene frames by layer spacing (sep) into train/val/test
extxyz files, then preprocess train/val via the project H5 pipeline.

Windows:
  train : sep <= 4.5 A  (bilayer + twisted + graphite + monolayer reference)
  val   : 4.5 < sep <= 5.0
  test  : 5.0 < sep <= 8.0   (dispersion-dominated window)
"""
import re
import os
import argparse
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

SEP_RE = re.compile(r"sep([\d.]+)")


def parse_frame_block(lines):
    """lines: [natoms, comment, atom...] -> (atoms, sep, cls) or None"""
    natoms = int(lines[0].strip())
    comment = lines[1]
    atoms = []
    for ln in lines[2 : 2 + natoms]:
        parts = ln.split()
        atoms.append((parts[0], [float(x) for x in parts[1:4]], [float(x) for x in parts[4:7]]))
    return natoms, comment, atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-xyz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-max-sep", type=float, default=4.5)
    ap.add_argument("--val-max-sep", type=float, default=5.0)
    ap.add_argument("--test-max-sep", type=float, default=8.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}

    lines = open(args.in_xyz).read().split("\n")
    i, n = 0, len(lines)
    while i < n - 2:
        try:
            natoms = int(lines[i].strip())
        except ValueError:
            i += 1
            continue
        if not lines[i + 1].startswith("Lattice"):
            i += 1
            continue
        block = lines[i : i + 2 + natoms]
        natoms, comment, atom_data = parse_frame_block(block)
        sep_m = SEP_RE.search(comment)
        sep = float(sep_m.group(1)) if sep_m else float("inf")
        cls = "monolayer" if "monolayer" in comment else ("graphite" if "graphite" in comment else "bilayer")

        cell = re.search(r'Lattice="([^"]+)"', comment)
        lat = [float(x) for x in cell.group(1).split()] if cell else None
        symbols = [a[0] for a in atom_data]
        pos = [a[1] for a in atom_data]
        frc = [a[2] for a in atom_data]
        energy = float(re.search(r"energy=(-?[\d.eE+-]+)", comment).group(1))

        atoms = Atoms(symbols=symbols, positions=pos,
                      cell=[lat[:3], lat[3:6], lat[6:9]] if lat else None, pbc=True)
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=frc)
        atoms.info["sep"] = sep
        atoms.info["class"] = cls

        if sep <= args.train_max_sep:
            split = "train"
        elif sep <= args.val_max_sep:
            split = "val"
        elif sep <= args.test_max_sep:
            split = "test"
        else:
            split = None  # sep > 8 excluded
        if split:
            out[split].append(atoms)
            counts[split] += 1
        i += natoms + 2

    for split, frames in out.items():
        path = os.path.join(args.out_dir, f"frames_{split}.xyz")
        write(path, frames, format="extxyz")
        seps = [f.info["sep"] for f in frames if f.info.get("sep", float("inf")) < 1e9]
        print(f"{split}: {len(frames)} frames -> {path} | sep {min(seps) if seps else '-'}..{max(seps) if seps else '-'}")


if __name__ == "__main__":
    main()
