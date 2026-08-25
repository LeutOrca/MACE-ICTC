#!/usr/bin/env python3
"""Audit that an H5 split carries separate, geometrically valid edge graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def _keys(h5: h5py.File):
    return sorted(h5.keys(), key=lambda key: int(key.rsplit("_", 1)[1]))


def _lengths(group, prefix: str) -> np.ndarray:
    names = (f"{prefix}_src", f"{prefix}_dst", f"{prefix}_shifts")
    if not all(name in group for name in names):
        raise ValueError(f"{group.name}: incomplete {prefix} graph")
    pos, cell = group["pos"][:], group["cell"][:]
    src, dst, shifts = (group[name][:] for name in names)
    if len(src) != len(dst) or shifts.shape != (len(src), 3):
        raise ValueError(f"{group.name}: malformed {prefix} graph shapes")
    if len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= len(pos) or dst.max() >= len(pos)):
        raise ValueError(f"{group.name}: {prefix} atom index out of bounds")
    return np.linalg.norm(pos[dst] - pos[src] + shifts @ cell, axis=1)


def audit(path: Path) -> dict:
    with h5py.File(path, "r") as h5:
        sample_count = len(_keys(h5))
        short_cutoff = float(h5.attrs["regular_cutoff_A"])
        dispersion_cutoff = float(h5.attrs["dispersion_cutoff_A"])
        if not bool(h5.attrs.get("explicit_dispersion_edges", False)):
            raise ValueError(f"{path}: explicit_dispersion_edges attribute is absent")
        above, short_edges, dispersion_edges = 0, 0, 0
        short_max, dispersion_max = 0.0, 0.0
        for key in _keys(h5):
            group = h5[key]
            short = _lengths(group, "edge")
            dispersion = _lengths(group, "dispersion_edge")
            if short.size and float(short.max()) > short_cutoff + 1e-6:
                raise ValueError(f"{path}/{key}: short edge exceeds cutoff")
            if dispersion.size and float(dispersion.max()) > dispersion_cutoff + 1e-6:
                raise ValueError(f"{path}/{key}: dispersion edge exceeds cutoff")
            if np.array_equal(group["edge_src"][:], group["dispersion_edge_src"][:]):
                raise ValueError(f"{path}/{key}: short and dispersion source arrays are identical")
            above += int(np.count_nonzero(dispersion > short_cutoff + 1e-6))
            short_edges += len(short)
            dispersion_edges += len(dispersion)
            short_max = max(short_max, float(short.max(initial=0.0)))
            dispersion_max = max(dispersion_max, float(dispersion.max(initial=0.0)))
    if above == 0:
        raise ValueError(f"{path}: no dispersion edge lies outside short cutoff")
    return {
        "path": str(path.resolve()), "samples": sample_count,
        "short_cutoff_A": short_cutoff, "dispersion_cutoff_A": dispersion_cutoff,
        "short_edge_count": short_edges, "dispersion_edge_count": dispersion_edges,
        "dispersion_edges_beyond_short": above,
        "short_max_length_A": short_max, "dispersion_max_length_A": dispersion_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", default="train,valid,test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {split: audit(args.data_dir / f"processed_{split}.h5") for split in args.splits.split(",")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
