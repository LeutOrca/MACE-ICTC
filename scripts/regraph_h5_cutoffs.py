#!/usr/bin/env python3
"""Rebuild independent short-range and dispersion graphs in an H5 split.

The source labels and split ordering are copied byte-for-byte at the dataset
level.  Only the graph datasets are regenerated.  The destination must not
exist, which makes this safe for benchmark directories containing checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from matscipy.neighbours import neighbour_list


GRAPH_KEYS = {
    "edge_src",
    "edge_dst",
    "edge_shifts",
    "dispersion_edge_src",
    "dispersion_edge_dst",
    "dispersion_edge_shifts",
    "disp_edge_src",
    "disp_edge_dst",
    "disp_edge_shifts",
}

STRUCTURE_KEYS = ("A", "pos", "cell")
LABEL_KEYS = ("y", "force", "stress")


def update_digest(digest, group_name: str, dataset_name: str, dataset) -> None:
    """Hash ordered sample identity without depending on HDF5 byte layout."""
    value = np.asarray(dataset[()])
    digest.update(group_name.encode())
    digest.update(b"\0")
    digest.update(dataset_name.encode())
    digest.update(b"\0")
    digest.update(value.dtype.str.encode())
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(value).tobytes())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_keys(handle: h5py.File) -> list[str]:
    return sorted(handle.keys(), key=lambda value: int(value.rsplit("_", 1)[1]))


def graph(positions, cell, pbc, cutoff):
    src, dst, shifts = neighbour_list(
        "ijS", positions=positions, cell=cell, pbc=pbc, cutoff=cutoff
    )
    shifts = np.asarray(shifts, dtype=np.float64)
    vectors = positions[dst] - positions[src] + shifts @ cell
    lengths = np.linalg.norm(vectors, axis=1)
    if lengths.size and float(lengths.max()) > cutoff + 1.0e-6:
        raise ValueError(f"edge length {lengths.max():.9g} exceeds cutoff {cutoff}")
    return src.astype(np.int64), dst.astype(np.int64), shifts, lengths


def rebuild(source: Path, destination: Path, short_cutoff: float, dispersion_cutoff: float) -> dict:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    short_counts, dispersion_counts = [], []
    short_min, short_max = float("inf"), 0.0
    dispersion_min, dispersion_max = float("inf"), 0.0
    dispersion_beyond_short = 0
    max_atoms = 0
    node_counts = []
    source_structure_digest = hashlib.sha256()
    destination_structure_digest = hashlib.sha256()
    source_label_digest = hashlib.sha256()
    destination_label_digest = hashlib.sha256()

    with h5py.File(source, "r") as src_h5, h5py.File(destination, "x") as dst_h5:
        for name, value in src_h5.attrs.items():
            dst_h5.attrs[name] = value
        for key in ordered_keys(src_h5):
            src_group = src_h5[key]
            dst_group = dst_h5.create_group(key)
            for name, value in src_group.attrs.items():
                dst_group.attrs[name] = value
            for name in src_group.keys():
                if name not in GRAPH_KEYS:
                    src_h5.copy(src_group[name], dst_group, name=name)

            for name in STRUCTURE_KEYS:
                update_digest(source_structure_digest, key, name, src_group[name])
                update_digest(destination_structure_digest, key, name, dst_group[name])
            for name in LABEL_KEYS:
                update_digest(source_label_digest, key, name, src_group[name])
                update_digest(destination_label_digest, key, name, dst_group[name])

            positions = np.asarray(src_group["pos"][:], dtype=np.float64)
            cell = np.asarray(src_group["cell"][:], dtype=np.float64)
            # MD22 molecular data are explicitly nonperiodic.  For compatibility
            # with periodic datasets, infer PBC only when the cell is not the
            # preprocessing sentinel 100 A cube.
            sentinel = np.eye(3, dtype=np.float64) * 100.0
            pbc = [not np.allclose(cell, sentinel, atol=1.0e-10)] * 3
            s_src, s_dst, s_shift, s_len = graph(positions, cell, pbc, short_cutoff)
            d_src, d_dst, d_shift, d_len = graph(positions, cell, pbc, dispersion_cutoff)

            dst_group.create_dataset("edge_src", data=s_src)
            dst_group.create_dataset("edge_dst", data=s_dst)
            dst_group.create_dataset("edge_shifts", data=s_shift)
            dst_group.create_dataset("dispersion_edge_src", data=d_src)
            dst_group.create_dataset("dispersion_edge_dst", data=d_dst)
            dst_group.create_dataset("dispersion_edge_shifts", data=d_shift)

            max_atoms = max(max_atoms, len(positions))
            node_counts.append(len(positions))
            short_counts.append(len(s_src))
            dispersion_counts.append(len(d_src))
            if s_len.size:
                short_min = min(short_min, float(s_len.min()))
                short_max = max(short_max, float(s_len.max()))
            if d_len.size:
                dispersion_min = min(dispersion_min, float(d_len.min()))
                dispersion_max = max(dispersion_max, float(d_len.max()))
                dispersion_beyond_short += int(np.count_nonzero(d_len > short_cutoff + 1.0e-6))

        dst_h5.attrs["max_atoms"] = max_atoms
        dst_h5.attrs["max_edges"] = max(short_counts, default=0)
        dst_h5.attrs["regular_cutoff_A"] = short_cutoff
        dst_h5.attrs["dispersion_cutoff_A"] = dispersion_cutoff
        dst_h5.attrs["explicit_dispersion_edges"] = True
        dst_h5.attrs["graph_schema"] = "independent-short-dispersion-v1"

    if dispersion_beyond_short == 0:
        destination.unlink()
        raise ValueError("dispersion graph contains no edges beyond the short-range cutoff")

    source_structure_sha256 = source_structure_digest.hexdigest()
    destination_structure_sha256 = destination_structure_digest.hexdigest()
    source_label_sha256 = source_label_digest.hexdigest()
    destination_label_sha256 = destination_label_digest.hexdigest()
    if source_structure_sha256 != destination_structure_sha256:
        destination.unlink()
        raise ValueError("source/destination ordered structure hashes differ")
    if source_label_sha256 != destination_label_sha256:
        destination.unlink()
        raise ValueError("source/destination ordered label hashes differ")

    np.savez(
        str(destination) + ".counts.npz",
        node_counts=np.asarray(node_counts, dtype=np.int64),
        edge_counts=np.asarray(short_counts, dtype=np.int64),
    )
    return {
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "source_sha256": sha256(source),
        "destination_sha256": sha256(destination),
        "samples": len(short_counts),
        "ordered_structure_sha256": {
            "source": source_structure_sha256,
            "destination": destination_structure_sha256,
            "match": True,
        },
        "ordered_label_sha256": {
            "source": source_label_sha256,
            "destination": destination_label_sha256,
            "match": True,
        },
        "short_cutoff_A": short_cutoff,
        "dispersion_cutoff_A": dispersion_cutoff,
        "short_edges": {
            "min_per_frame": min(short_counts, default=0),
            "max_per_frame": max(short_counts, default=0),
            "min_length_A": None if short_min == float("inf") else short_min,
            "max_length_A": short_max,
        },
        "dispersion_edges": {
            "min_per_frame": min(dispersion_counts, default=0),
            "max_per_frame": max(dispersion_counts, default=0),
            "min_length_A": None if dispersion_min == float("inf") else dispersion_min,
            "max_length_A": dispersion_max,
            "count_beyond_short_cutoff": dispersion_beyond_short,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--short-cutoff", type=float, required=True)
    parser.add_argument("--dispersion-cutoff", type=float, default=8.0)
    parser.add_argument("--splits", default="train,valid,test")
    args = parser.parse_args()
    if args.short_cutoff <= 0 or args.dispersion_cutoff <= args.short_cutoff:
        raise ValueError("require 0 < short cutoff < dispersion cutoff")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to use non-empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for split in args.splits.split(","):
        split = split.strip()
        results.append(
            rebuild(
                args.source_dir / f"processed_{split}.h5",
                args.output_dir / f"processed_{split}.h5",
                args.short_cutoff,
                args.dispersion_cutoff,
            )
        )
    summary = {
        "schema": "mace-ictc-cutoff-regraph-v1",
        "short_cutoff_A": args.short_cutoff,
        "effective_two_interaction_receptive_field_A_approx": 2.0 * args.short_cutoff,
        "dispersion_cutoff_A": args.dispersion_cutoff,
        "splits": results,
    }
    (args.output_dir / "graph_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
