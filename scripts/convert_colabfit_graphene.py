#!/usr/bin/env python3
"""Convert ColabFit parquet (multilayer graphene PRB2019) to extxyz with
energy + forces + layer-spacing annotation.

Usage:
  convert_colabfit_graphene.py --parquet co_0.parquet --out-xyz frames.xyz --out-csv info.csv
"""
import re
import argparse
import numpy as np
import pandas as pd
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write


def parse_sep(name: str):
    m = re.search(r"sep([\d.]+)", name)
    return float(m.group(1)) if m else None


def classify(name: str) -> str:
    n = name.lower()
    if "monolayer" in n:
        return "monolayer"
    if "bilayer" in n:
        return "twisted_bilayer" if "twist" in n else "bilayer"
    if "graphite" in n:
        return "graphite"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-xyz", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    co = pd.read_parquet(args.parquet)
    if args.max_frames:
        co = co.head(args.max_frames)

    frames = []
    rows = []
    for i, r in co.iterrows():
        name = r["names"][0] if isinstance(r["names"], (list, np.ndarray)) else r["names"]
        if isinstance(name, bytes):
            name = name.decode()
        name = str(name).strip().strip("'\"")
        cell = np.array(r["cell"].tolist(), dtype=float).reshape(3, 3)
        pos = np.array(r["positions"].tolist(), dtype=float).reshape(-1, 3)
        z = np.array(r["atomic_numbers"], dtype=int)
        energy = float(r["energy"])
        forces = np.array(r["atomic_forces"].tolist(), dtype=float).reshape(-1, 3)
        if not (len(z) == len(pos) == len(forces)):
            continue
        atoms = Atoms(positions=pos, numbers=z, cell=cell, pbc=True)
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        sep = parse_sep(name)
        cls = classify(name)
        atoms.info["sep"] = sep if sep is not None else float("nan")
        atoms.info["class"] = cls
        atoms.info["src_name"] = name
        frames.append(atoms)
        rows.append((name, sep, cls, len(pos), energy))

    write(args.out_xyz, frames, format="extxyz")
    df = pd.DataFrame(rows, columns=["name", "sep", "class", "nsites", "energy"])
    df.to_csv(args.out_csv, index=False)
    print(f"wrote {len(frames)} frames -> {args.out_xyz}")
    if df["sep"].notna().any():
        s = df["sep"].dropna()
        print(f"csv: {args.out_csv} | sep {s.min():.2f}-{s.max():.2f} "
              f"({s.nunique()} unique) | classes: {df['class'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
