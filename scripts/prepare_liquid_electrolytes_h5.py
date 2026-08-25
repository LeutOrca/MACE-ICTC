#!/usr/bin/env python3
"""Convert the dry Liquid Electrolytes parquet dataset to canonical processed H5.

The source's ``charge`` column is explicitly mapped to graph ``total_charge``.
Only singlets with non-zero total charge are selected.  The OOD test split uses
larger clusters than train/validation, making long-distance response measurable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq


HARTREE_TO_EV = 27.211386245988


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directed_edges(pos: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    distance2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=-1)
    mask = (distance2 <= cutoff * cutoff) & (~np.eye(len(pos), dtype=bool))
    return np.nonzero(mask)


def _write_split(path: Path, rows: list[dict], cutoff: float, attrs: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    max_atoms = max_edges = 0
    counts_n, counts_e = [], []
    with h5py.File(path, "w") as out:
        for key, value in attrs.items():
            out.attrs[key] = value
        for index, row in enumerate(rows):
            pos = np.asarray(row["positions"], dtype=np.float64)
            atomic_numbers = np.asarray(row["atomicNumbers"], dtype=np.int64)
            gradient = np.asarray(row["gradient"], dtype=np.float64)
            src, dst = _directed_edges(pos, cutoff)
            group = out.create_group(f"sample_{index}")
            group.create_dataset("pos", data=pos)
            group.create_dataset("A", data=atomic_numbers)
            group.create_dataset("y", data=np.float64(row["totalEnergy"] * HARTREE_TO_EV))
            group.create_dataset("force", data=-gradient * HARTREE_TO_EV)
            group.create_dataset("edge_src", data=np.asarray(src, dtype=np.int64))
            group.create_dataset("edge_dst", data=np.asarray(dst, dtype=np.int64))
            group.create_dataset("edge_shifts", data=np.zeros((len(src), 3), dtype=np.float64))
            group.create_dataset("cell", data=np.zeros((3, 3), dtype=np.float64))
            group.create_dataset("stress", data=np.zeros((3, 3), dtype=np.float64))
            group.create_dataset("total_charge", data=np.float64(row["charge"]))
            group.attrs["source_id"] = int(row["id"])
            max_atoms = max(max_atoms, len(pos))
            max_edges = max(max_edges, len(src))
            counts_n.append(len(pos))
            counts_e.append(len(src))
        out.attrs["max_atoms"] = max_atoms
        out.attrs["max_edges"] = max_edges
    np.savez(str(path) + ".counts.npz", node_counts=counts_n, edge_counts=counts_e)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--train-count", type=int, default=40000)
    parser.add_argument("--val-count", type=int, default=5000)
    parser.add_argument("--test-count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260817)
    args = parser.parse_args()

    paths = sorted(args.source_dir.glob("*.parquet"))
    if len(paths) != 2:
        raise FileNotFoundError(f"expected two parquet shards in {args.source_dir}, found {len(paths)}")
    columns = ["id", "positions", "atomicNumbers", "charge", "multiplicity", "totalEnergy", "gradient"]
    table = pq.read_table(paths, columns=columns)
    records = table.to_pylist()
    small = [i for i, row in enumerate(records) if row["charge"] != 0 and row["multiplicity"] == 1 and len(row["atomicNumbers"]) <= 30]
    large = [i for i, row in enumerate(records) if row["charge"] != 0 and row["multiplicity"] == 1 and len(row["atomicNumbers"]) > 30]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(small)
    rng.shuffle(large)
    required_small = args.train_count + args.val_count
    if len(small) < required_small or len(large) < args.test_count:
        raise ValueError(f"insufficient eligible rows: small={len(small)}, large={len(large)}")
    split_indices = {
        "train": small[: args.train_count],
        "val": small[args.train_count : required_small],
        "test": large[: args.test_count],
    }
    hashes = {path.name: _sha256(path) for path in paths}
    common_attrs = {
        "source": "molssiai-hub/liquid-electrolytes battery_round7",
        "theory_id": "psi4-1.3-wB97X-D3BJ-def2-TZVPD",
        "energy_unit": "eV",
        "force_unit": "eV/angstrom",
        "boundary": "nonperiodic",
        "contains_explicit_water": False,
        "total_charge_schema": "per_graph_scalar_v1",
        "legacy_charge_mapping": "explicit: source charge -> total_charge",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, indices in split_indices.items():
        _write_split(
            args.output_dir / f"processed_{split}.h5",
            [records[i] for i in indices],
            args.cutoff,
            {**common_attrs, "split": split},
        )
    manifest = {
        **common_attrs,
        "processed_data_dir": str(args.output_dir.resolve()),
        "source_sha256": hashes,
        "split_rule": "charge!=0, multiplicity=1; train/val N<=30; OOD test N>30; seeded shuffle",
        "split_counts": {key: len(value) for key, value in split_indices.items()},
        "source_ids": {key: [int(records[i]["id"]) for i in value] for key, value in split_indices.items()},
        "cutoff_angstrom": args.cutoff,
        "seed": args.seed,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: manifest[key] for key in ("split_counts", "processed_data_dir", "source_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
