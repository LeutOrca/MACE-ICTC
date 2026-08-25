#!/usr/bin/env python3
"""Build strict 4 A / 12 A Graphene H5 files from VASP MBD@rsSCS deltas."""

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
from mace_ictc.dispersion_delta import paired_geometry_sha256, periodic_geometry_sha256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_map(path: Path) -> dict[str, str]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    result = {row["name"]: row["split"] for row in rows}
    if len(result) != len(rows):
        raise ValueError("split manifest contains duplicate structure names")
    return result


def write_extxyz(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for record in records:
            atoms = read(record["poscar"], format="vasp")
            forces = np.asarray(record["result"]["delta_forces_eV_A"], dtype=float)
            if forces.shape != (len(atoms), 3):
                raise ValueError(f"invalid delta-force shape for {record['name']}")
            lattice = " ".join(f"{value:.16g}" for value in atoms.cell.array.reshape(-1))
            handle.write(f"{len(atoms)}\n")
            handle.write(
                f'Lattice="{lattice}" pbc="T T T" '
                'Properties=species:S:1:pos:R:3:force:R:3 '
                f'energy={record["result"]["delta_energy_eV"]:.16g} '
                f'name={record["name"]}\n'
            )
            for symbol, position, force in zip(atoms.symbols, atoms.positions, forces):
                handle.write(
                    f"{symbol} "
                    + " ".join(f"{value:.16g}" for value in (*position, *force))
                    + "\n"
                )


def add_strict_provenance_and_edges(
    h5_path: Path,
    records: list[dict],
    *,
    regular_cutoff: float,
    dispersion_cutoff: float,
    settings_hash: str,
) -> dict:
    minimum = float("inf")
    maximum = 0.0
    above_regular = 0
    counts = []
    with h5py.File(h5_path, "r+") as handle:
        handle.attrs["label_kind"] = "vasp-mbd-rsscs"
        handle.attrs["base_method"] = "PBE"
        handle.attrs["reference_method"] = "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)"
        handle.attrs["reference_backend"] = "VASP-6.4.1-kspace-MBD@rsSCS"
        handle.attrs["reference_settings_sha256"] = settings_hash
        handle.attrs["boundary_condition"] = "periodic"
        handle.attrs["regular_cutoff_A"] = float(regular_cutoff)
        handle.attrs["dispersion_cutoff_A"] = float(dispersion_cutoff)
        handle.attrs["explicit_dispersion_edges"] = True
        keys = sorted(handle.keys(), key=lambda value: int(value.rsplit("_", 1)[-1]))
        if len(keys) != len(records):
            raise ValueError("processed H5 order/count differs from the result manifest")
        for key, record in zip(keys, records):
            group = handle[key]
            positions = np.asarray(group["pos"][:], dtype=float)
            numbers = np.asarray(group["A"][:], dtype=np.int64).reshape(-1)
            cell = np.asarray(group["cell"][:], dtype=float).reshape(3, 3)
            geometry_hash = periodic_geometry_sha256(
                positions, numbers, cell, [True, True, True]
            )
            if geometry_hash != record["result"]["periodic_geometry_sha256"]:
                raise ValueError(f"periodic geometry hash mismatch for {record['name']}")
            src, dst, shifts = neighbour_list(
                "ijS",
                positions=positions,
                cell=cell,
                pbc=[True, True, True],
                cutoff=dispersion_cutoff,
            )
            vectors = positions[dst] - positions[src] + shifts @ cell
            lengths = np.linalg.norm(vectors, axis=1)
            if len(lengths) == 0 or float(lengths.max()) > dispersion_cutoff + 1.0e-6:
                raise ValueError(f"invalid dispersion graph for {record['name']}")
            group.create_dataset("dispersion_edge_src", data=src.astype(np.int64))
            group.create_dataset("dispersion_edge_dst", data=dst.astype(np.int64))
            group.create_dataset("dispersion_edge_shifts", data=shifts.astype(np.float64))
            group.attrs["name"] = record["name"]
            group.attrs["paired_geometry_sha256"] = paired_geometry_sha256(positions, numbers)
            group.attrs["periodic_geometry_sha256"] = geometry_hash
            group.attrs["paired_result_sha256"] = sha256(record["result_path"])
            group.attrs["normal_antisymmetric_delta_fz_eV_A"] = float(
                record["result"]["normal_antisymmetric_delta_fz_eV_A"]
            )
            minimum = min(minimum, float(lengths.min()))
            maximum = max(maximum, float(lengths.max()))
            above_regular += int(np.count_nonzero(lengths > regular_cutoff + 1.0e-6))
            counts.append(len(lengths))
    if above_regular == 0:
        raise ValueError("explicit dispersion graph has no edges beyond the regular cutoff")
    return {
        "min_length_A": minimum,
        "max_length_A": maximum,
        "edges_above_regular_cutoff": above_regular,
        "min_edges_per_frame": min(counts),
        "max_edges_per_frame": max(counts),
    }


def build_dataset(args) -> dict:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    split_map = load_split_map(args.split_manifest)
    records = []
    for result_path in sorted(args.results_dir.glob("src*_sep*.json")):
        result = json.loads(result_path.read_text())
        if not result.get("valid"):
            raise ValueError(f"invalid MBD result: {result_path}")
        name = str(result["name"])
        if name not in split_map:
            raise ValueError(f"MBD result is absent from split manifest: {name}")
        poscar = args.poscar_root / name / "POSCAR"
        if not poscar.is_file():
            raise FileNotFoundError(poscar)
        records.append({
            "name": name,
            "split": split_map[name],
            "result": result,
            "result_path": result_path,
            "poscar": poscar,
        })
    if len(records) != args.expect_count:
        raise ValueError(f"expected {args.expect_count} valid MBD results, found {len(records)}")
    settings_hashes = {record["result"]["common_settings_sha256"] for record in records}
    if len(settings_hashes) != 1:
        raise ValueError("MBD production results do not share one settings hash")
    settings_hash = settings_hashes.pop()
    split_records = {
        "train77": [record for record in records if record["split"] == "train77"],
        "heldout33": [record for record in records if record["split"] == "heldout33"],
    }
    if args.expect_count == 110 and tuple(map(len, split_records.values())) != (77, 33):
        raise ValueError("expected the established 77/33 Graphene split")

    graph_stats = {}
    manifest_rows = []
    for prefix, subset in split_records.items():
        xyz = args.output / f"frames_{prefix}.xyz"
        write_extxyz(xyz, subset)
        blocks, raw_energy, correction_energy, cells, pbcs, stresses = extract_data_blocks(str(xyz))
        save_set(
            prefix=prefix,
            indices=list(range(len(blocks))),
            blocks=blocks,
            raw_E=raw_energy,
            correction_E=correction_energy,
            cell_list=cells,
            pbc_list=pbcs,
            stress_list=stresses,
            output_dir=str(args.output),
        )
        save_to_h5_parallel(prefix, args.regular_cutoff, 1, str(args.output))
        processed = args.output / f"processed_{prefix}.h5"
        graph_stats[prefix] = add_strict_provenance_and_edges(
            processed,
            subset,
            regular_cutoff=args.regular_cutoff,
            dispersion_cutoff=args.dispersion_cutoff,
            settings_hash=settings_hash,
        )
        for index, record in enumerate(subset):
            manifest_rows.append({
                "split": prefix,
                "index": index,
                "name": record["name"],
                "delta_energy_eV": record["result"]["delta_energy_eV"],
                "delta_force_rms_eV_A": float(np.sqrt(np.mean(np.square(record["result"]["delta_forces_eV_A"])))),
                "normal_antisymmetric_delta_fz_eV_A": record["result"]["normal_antisymmetric_delta_fz_eV_A"],
                "result_sha256": sha256(record["result_path"]),
                "periodic_geometry_sha256": record["result"]["periodic_geometry_sha256"],
                "common_settings_sha256": settings_hash,
            })

    shutil.copy2(args.output / "processed_train77.h5", args.output / "processed_train.h5")
    shutil.copy2(args.output / "processed_heldout33.h5", args.output / "processed_val.h5")
    with (args.output / "dataset_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {
        "schema": "mace-ictc-vasp-mbd-rsscs-delta-dataset-v1",
        "label_kind": "vasp-mbd-rsscs",
        "regular_cutoff_A": args.regular_cutoff,
        "dispersion_cutoff_A": args.dispersion_cutoff,
        "reference_settings_sha256": settings_hash,
        "counts": {name: len(values) for name, values in split_records.items()},
        "graph_stats": graph_stats,
    }
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--poscar-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regular-cutoff", type=float, default=4.0)
    parser.add_argument("--dispersion-cutoff", type=float, default=12.0)
    parser.add_argument("--expect-count", type=int, default=110)
    return parser


def main(argv=None) -> None:
    summary = build_dataset(build_arg_parser().parse_args(argv))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
