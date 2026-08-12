#!/usr/bin/env python3
"""Build H5 datasets with exact D3 delta labels and explicit long-range edges.

Inputs are paired-result JSON files produced by parse_pbe_pair.py.  The regular
message-passing graph is built at 3 A.  A second, independent graph is written
to dispersion_edge_* at 12 A, preventing accidental long-range extrapolation
from a short training graph.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from ase.io import read
from matscipy.neighbours import neighbour_list

from mace_ictc.data.preprocessing import extract_data_blocks, save_set, save_to_h5_parallel


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_extxyz(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for record in records:
            atoms = read(record["poscar"], format="vasp")
            positions = np.asarray(atoms.positions, dtype=float)
            forces = np.asarray(record["delta"]["delta_forces_eV_A"], dtype=float)
            if positions.shape != forces.shape or positions.shape != (64, 3):
                raise ValueError(f"invalid position/force shape for {record['name']}")
            lattice = " ".join(f"{value:.12g}" for value in np.asarray(atoms.cell).reshape(-1))
            handle.write("64\n")
            handle.write(
                f'Lattice="{lattice}" pbc="T T T" '
                'Properties=species:S:1:pos:R:3:force:R:3 '
                f'energy={record["delta"]["delta_energy_eV"]:.16g} '
                f'name={record["name"]} source={record["source"]} sep={record["sep"]:.1f}\n'
            )
            for position, force in zip(positions, forces):
                handle.write(
                    "C " + " ".join(f"{value:.16g}" for value in (*position, *force)) + "\n"
                )


def add_dispersion_edges(h5_path: Path, cutoff: float) -> dict:
    maximum = 0.0
    minimum = float("inf")
    above_regular = 0
    counts = []
    with h5py.File(h5_path, "r+") as h5:
        for key in sorted(h5.keys(), key=lambda value: int(value.split("_")[-1])):
            group = h5[key]
            positions = group["pos"][:]
            cell = group["cell"][:]
            src, dst, shifts = neighbour_list(
                "ijS", positions=positions, cell=cell, pbc=[True, True, True], cutoff=cutoff
            )
            vectors = positions[dst] - positions[src] + shifts @ cell
            lengths = np.linalg.norm(vectors, axis=1)
            if len(lengths) == 0 or float(lengths.max()) > cutoff + 1.0e-6:
                raise ValueError(f"invalid dispersion graph in {key}")
            for dataset in ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"):
                if dataset in group:
                    raise ValueError(f"refusing to overwrite {key}/{dataset}")
            group.create_dataset("dispersion_edge_src", data=src.astype(np.int64))
            group.create_dataset("dispersion_edge_dst", data=dst.astype(np.int64))
            group.create_dataset("dispersion_edge_shifts", data=shifts.astype(np.float64))
            maximum = max(maximum, float(lengths.max()))
            minimum = min(minimum, float(lengths.min()))
            above_regular += int(np.count_nonzero(lengths > 3.0 + 1.0e-6))
            counts.append(len(lengths))
        h5.attrs["dispersion_cutoff_A"] = float(cutoff)
        h5.attrs["explicit_dispersion_edges"] = True
    if above_regular == 0:
        raise ValueError("explicit graph contains no edges beyond the regular cutoff")
    return {
        "min_length_A": minimum,
        "max_length_A": maximum,
        "edges_above_3A": above_regular,
        "min_edges_per_frame": min(counts),
        "max_edges_per_frame": max(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regular-cutoff", type=float, default=3.0)
    parser.add_argument("--dispersion-cutoff", type=float, default=12.0)
    parser.add_argument("--expect-count", type=int, default=110)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    records = []
    for path in sorted((args.paired_dir / "delta" / "results").glob("src*_sep*.json")):
        delta = json.loads(path.read_text())
        if not delta.get("valid"):
            raise ValueError(f"invalid delta result: {path}")
        name = delta["name"]
        source = int(name[3:5])
        sep = float(name.split("_sep", 1)[1])
        poscar = args.reference_dir / "runs" / name / "POSCAR"
        records.append({"name": name, "source": source, "sep": sep, "delta": delta, "delta_path": path, "poscar": poscar})
    if len(records) != args.expect_count:
        raise ValueError(f"expected {args.expect_count} valid paired results, found {len(records)}")

    split_records = {
        "train77": [record for record in records if record["source"] <= 6],
        "heldout33": [record for record in records if record["source"] >= 7],
    }
    if args.expect_count == 110 and tuple(map(len, split_records.values())) != (77, 33):
        raise ValueError("source split is not 77/33")

    graph_stats = {}
    label_rows = []
    for prefix, subset in split_records.items():
        xyz = args.output / f"frames_{prefix}.xyz"
        write_extxyz(xyz, subset)
        blocks, raw_energy, correction_energy, cells, pbcs, stresses = extract_data_blocks(str(xyz))
        save_set(
            prefix=prefix, indices=list(range(len(blocks))), blocks=blocks,
            raw_E=raw_energy, correction_E=correction_energy, cell_list=cells,
            pbc_list=pbcs, stress_list=stresses, output_dir=str(args.output),
        )
        save_to_h5_parallel(prefix, args.regular_cutoff, 1, str(args.output))
        processed = args.output / f"processed_{prefix}.h5"
        graph_stats[prefix] = add_dispersion_edges(processed, args.dispersion_cutoff)
        for index, record in enumerate(subset):
            label_rows.append({
                "split": prefix, "index": index, "name": record["name"],
                "source": record["source"], "sep": record["sep"],
                "delta_energy_eV": record["delta"]["delta_energy_eV"],
                "delta_force_rms_eV_A": float(np.sqrt(np.mean(np.square(record["delta"]["delta_forces_eV_A"])))),
                "delta_json_sha256": sha256(record["delta_path"]),
                "poscar_sha256": sha256(record["poscar"]),
            })

    # Compatibility alias for the established checkpoint loader, which expects
    # processed_train.h5 when reconstructing normalization metadata.
    shutil.copy2(args.output / "processed_train77.h5", args.output / "processed_train.h5")

    with (args.output / "dataset_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(label_rows[0]))
        writer.writeheader()
        writer.writerows(label_rows)
    energies = np.asarray([row["delta_energy_eV"] / 64.0 for row in label_rows if row["split"] == "train77"])
    force_rms = np.asarray([row["delta_force_rms_eV_A"] for row in label_rows if row["split"] == "train77"])
    summary = {
        "schema": "mace-ictc-d3-delta-dataset-v1",
        "regular_cutoff_A": args.regular_cutoff,
        "dispersion_cutoff_A": args.dispersion_cutoff,
        "counts": {key: len(value) for key, value in split_records.items()},
        "train_energy_per_atom_std_eV": float(energies.std()),
        "train_force_rms_median_eV_A": float(np.median(force_rms)),
        "graph_stats": graph_stats,
    }
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
