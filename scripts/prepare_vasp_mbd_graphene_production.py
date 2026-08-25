#!/usr/bin/env python3
"""Prepare the frozen 225-geometry graphene VASP IVDW=202 label batch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.io import read, write

from mace_ictc.dispersion_delta import periodic_geometry_sha256


FROZEN_COUNTS = {
    "distance_stacking": 27,
    "strain": 4,
    "corrugation": 4,
    "multilayer": 4,
    "size_slide": 6,
    "thermal": 150,
    "ood": 30,
}
TEMPERATURE_SEEDS = {100: 10001, 300: 30001, 500: 50001}
STACKING_SHIFTS = {
    "A": (0.0, 0.0),
    "B": (1.0 / 3.0, 2.0 / 3.0),
    "AA": (0.0, 0.0),
    "AB": (1.0 / 3.0, 2.0 / 3.0),
    "C": (2.0 / 3.0, 1.0 / 3.0),
    "saddle": (1.0 / 6.0, 1.0 / 3.0),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primitive_vectors(lattice_A: float = 2.465) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([lattice_A, 0.0, 0.0]),
        np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0]),
    )


def _layer_positions(
    repeat: int, shift: tuple[float, float], z_A: float, lattice_A: float
) -> np.ndarray:
    a1, a2 = _primitive_vectors(lattice_A)
    basis = ((0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0))
    positions = []
    for i in range(repeat):
        for j in range(repeat):
            for u, v in basis:
                xy = (i + u + shift[0]) * a1 + (j + v + shift[1]) * a2
                positions.append([xy[0], xy[1], z_A])
    return np.asarray(positions)


def ensure_net_vacuum(atoms: Atoms, vacuum_gap_A: float = 30.0) -> Atoms:
    atoms = atoms.copy()
    extent = float(np.ptp(atoms.positions[:, 2]))
    height = extent + vacuum_gap_A
    atoms.positions[:, 2] += 0.5 * (height - extent) - float(atoms.positions[:, 2].min())
    cell = atoms.cell.array.copy()
    cell[2] = [0.0, 0.0, height]
    atoms.set_cell(cell, scale_atoms=False)
    atoms.pbc = True
    return atoms


def build_bilayer(
    *,
    repeat: int,
    stacking: str,
    distance_A: float,
    lattice_A: float = 2.465,
    vacuum_gap_A: float = 30.0,
    continuous_shift_fraction: float | None = None,
) -> Atoms:
    if repeat <= 0 or distance_A <= 0.0 or stacking not in {"AB", "AA", "saddle"}:
        raise ValueError("invalid bilayer geometry contract")
    a1, a2 = _primitive_vectors(lattice_A)
    lower = _layer_positions(repeat, STACKING_SHIFTS["A"], 15.0, lattice_A)
    shift = np.asarray(STACKING_SHIFTS[stacking], dtype=np.float64)
    if continuous_shift_fraction is not None:
        fraction = float(continuous_shift_fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError("continuous slide fraction must lie strictly between zero and one")
        shift = (1.0 - fraction) * np.asarray(STACKING_SHIFTS["AB"])
    upper = _layer_positions(repeat, tuple(shift), 15.0 + distance_A, lattice_A)
    atoms = Atoms(
        "C" * (len(lower) + len(upper)),
        positions=np.vstack([lower, upper]),
        cell=np.asarray([repeat * a1, repeat * a2, [0.0, 0.0, distance_A + vacuum_gap_A]]),
        pbc=True,
    )
    atoms.wrap()
    return ensure_net_vacuum(atoms, vacuum_gap_A)


def build_multilayer(
    sequence: str,
    *,
    repeat: int = 4,
    distance_A: float = 3.35,
    lattice_A: float = 2.465,
) -> Atoms:
    if not (3 <= len(sequence) <= 4) or any(symbol not in "ABC" for symbol in sequence):
        raise ValueError("multilayer sequence must contain three or four A/B/C layers")
    a1, a2 = _primitive_vectors(lattice_A)
    layers = [
        _layer_positions(repeat, STACKING_SHIFTS[symbol], 15.0 + index * distance_A, lattice_A)
        for index, symbol in enumerate(sequence)
    ]
    atoms = Atoms(
        "C" * sum(len(layer) for layer in layers),
        positions=np.vstack(layers),
        cell=np.asarray([repeat * a1, repeat * a2, [0.0, 0.0, (len(sequence) - 1) * distance_A + 30.0]]),
        pbc=True,
    )
    atoms.wrap()
    return ensure_net_vacuum(atoms)


def build_commensurate_twist(
    *, m: int, n: int, distance_A: float, lattice_A: float = 2.465
) -> tuple[Atoms, dict]:
    if m <= n <= 0 or math.gcd(m, n) != 1:
        raise ValueError("twist indices require coprime positive m > n")
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    primitive = Atoms(
        "C2",
        scaled_positions=[[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]],
        cell=np.asarray([a1, a2, [0.0, 0.0, 30.0]]),
        pbc=True,
    )
    p_lower = np.asarray([[m, n, 0], [-n, m + n, 0], [0, 0, 1]])
    p_upper = np.asarray([[n, m, 0], [-m, m + n, 0], [0, 0, 1]])
    lower = make_supercell(primitive, p_lower, wrap=True)
    upper = make_supercell(primitive, p_upper, wrap=True)
    lower_v = lower.cell.array[0, :2]
    upper_v = upper.cell.array[0, :2]
    rotation_angle = math.atan2(
        lower_v[1] * upper_v[0] - lower_v[0] * upper_v[1],
        float(np.dot(lower_v, upper_v)),
    )
    c, s = math.cos(rotation_angle), math.sin(rotation_angle)
    rotation = np.asarray([[c, -s], [s, c]])
    upper_xy = upper.positions[:, :2] @ rotation.T
    upper_cell_xy = upper.cell.array[:2, :2] @ rotation.T
    if not np.allclose(upper_cell_xy, lower.cell.array[:2, :2], atol=1.0e-8):
        raise ValueError("commensurate twist construction did not close its shared cell")
    positions = np.vstack([
        np.column_stack([lower.positions[:, :2], np.full(len(lower), 15.0)]),
        np.column_stack([upper_xy, np.full(len(upper), 15.0 + distance_A)]),
    ])
    cell = lower.cell.array.copy()
    cell[2] = [0.0, 0.0, distance_A + 30.0]
    atoms = Atoms("C" * len(positions), positions=positions, cell=cell, pbc=True)
    atoms.wrap()
    atoms = ensure_net_vacuum(atoms)
    formula_cos = (m * m + 4 * m * n + n * n) / (2 * (m * m + m * n + n * n))
    return atoms, {
        "commensurate": True,
        "m": m,
        "n": n,
        "twist_angle_deg": math.degrees(math.acos(formula_cos)),
        "num_atoms_per_layer": len(lower),
    }


def _geometry_hash(atoms: Atoms) -> str:
    return periodic_geometry_sha256(atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc)


def _split_for_group(group: str) -> str:
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def _row(atoms: Atoms, *, tag: str, family: str, split_group: str, kmesh: int, metadata=None) -> dict:
    atoms = ensure_net_vacuum(atoms)
    return {
        "atoms": atoms,
        "tag": tag,
        "family": family,
        "split_group": split_group,
        "split": _split_for_group(split_group),
        "kmesh": [int(kmesh), int(kmesh), 1],
        "metadata": metadata or {},
        "geometry_hash": _geometry_hash(atoms),
    }


def family_counts(records: list[dict]) -> dict[str, int]:
    counts = Counter(row["family"] for row in records)
    return {name: counts.get(name, 0) for name in FROZEN_COUNTS}


def build_production_geometry_records(thermal_families: dict[int, list[Atoms]]) -> list[dict]:
    for temperature, seed in TEMPERATURE_SEEDS.items():
        frames = thermal_families.get(temperature, [])
        if len(frames) != 50:
            raise ValueError(f"{temperature} K requires exactly 50 thermal frames")
        for index, atoms in enumerate(frames):
            if atoms.info.get("trajectory_seed") != seed or atoms.info.get("trajectory_burst_index") != index:
                raise ValueError(f"{temperature} K thermal metadata mismatch at burst {index}")
            if atoms.info.get("force_label_available") is not False or atoms.info.get("stress_label_available") is not False:
                raise ValueError("thermal geometry unexpectedly contains force/stress labels")

    rows = []
    distances = [3.0, 3.2, 3.35, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0]
    for stacking in ("AB", "saddle", "AA"):
        for distance in distances:
            rows.append(_row(
                build_bilayer(repeat=4, stacking=stacking, distance_A=distance),
                tag=f"distance-{stacking.lower()}-d{distance:.2f}", family="distance_stacking",
                split_group=f"distance-path-{stacking}", kmesh=4,
                metadata={"stacking": stacking, "interlayer_distance_A": distance},
            ))

    for stacking in ("AB", "AA"):
        for strain in (-0.02, 0.02):
            atoms = build_bilayer(repeat=4, stacking=stacking, distance_A=3.35)
            cell = atoms.cell.array.copy(); cell[:2] *= 1.0 + strain
            atoms.set_cell(cell, scale_atoms=True)
            rows.append(_row(atoms, tag=f"strain-{stacking.lower()}-{strain:+.3f}", family="strain",
                             split_group=f"strain-{stacking}", kmesh=4,
                             metadata={"stacking": stacking, "in_plane_strain": strain}))

    for harmonic in (1, 2):
        for amplitude in (0.05, 0.10):
            atoms = build_bilayer(repeat=4, stacking="AB", distance_A=3.35)
            scaled = atoms.get_scaled_positions(wrap=True)
            half = len(atoms) // 2
            wave = amplitude * np.sin(2.0 * np.pi * harmonic * scaled[:, 0])
            atoms.positions[:half, 2] -= 0.5 * wave[:half]
            atoms.positions[half:, 2] += 0.5 * wave[half:]
            rows.append(_row(atoms, tag=f"corrugation-h{harmonic}-a{amplitude:.2f}", family="corrugation",
                             split_group=f"corrugation-h{harmonic}", kmesh=4,
                             metadata={"harmonic": harmonic, "amplitude_A": amplitude}))

    for sequence in ("ABA", "ABC", "ABAB", "ABCA"):
        rows.append(_row(build_multilayer(sequence), tag=f"multilayer-{sequence.lower()}", family="multilayer",
                         split_group=f"multilayer-{sequence}", kmesh=4, metadata={"sequence": sequence}))

    for repeat, mesh in ((2, 8), (3, 5), (5, 3)):
        rows.append(_row(build_bilayer(repeat=repeat, stacking="AB", distance_A=3.35),
                         tag=f"size-r{repeat:02d}", family="size_slide", split_group=f"size-r{repeat}",
                         kmesh=mesh, metadata={"lateral_repeat": repeat}))
    # Avoid 0.50 because the exact AB-to-AA midpoint is already the frozen
    # saddle member of the distance/stacking family.
    for fraction in (0.20, 0.40, 0.80):
        rows.append(_row(build_bilayer(repeat=4, stacking="AB", distance_A=3.35,
                                      continuous_shift_fraction=fraction),
                         tag=f"slide-f{fraction:.2f}", family="size_slide", split_group="continuous-slide",
                         kmesh=4, metadata={"slide_fraction_AB_to_AA": fraction}))

    for temperature, frames in thermal_families.items():
        for index, atoms in enumerate(frames):
            rows.append(_row(atoms, tag=f"thermal-{temperature}K-b{index:02d}", family="thermal",
                             split_group=f"thermal-{temperature}K-burst-{index:02d}", kmesh=4,
                             metadata={"temperature_K": temperature, "burst_index": index,
                                       "burst_seed": TEMPERATURE_SEEDS[temperature] + index}))

    for m, n in ((2, 1), (3, 2), (4, 3)):
        for distance in (3.35, 4.5):
            atoms, twist_meta = build_commensurate_twist(m=m, n=n, distance_A=distance)
            mesh = max(2, round(16 / math.sqrt(m * m + m * n + n * n)))
            rows.append(_row(atoms, tag=f"ood-twist-m{m}n{n}-d{distance:.2f}", family="ood",
                             split_group=f"ood-twist-m{m}n{n}", kmesh=mesh,
                             metadata={**twist_meta, "interlayer_distance_A": distance, "ood_kind": "twist"}))
    for stacking in ("AB", "AA"):
        for distance in (7.0, 9.0, 11.0, 12.0):
            rows.append(_row(build_bilayer(repeat=4, stacking=stacking, distance_A=distance),
                             tag=f"ood-long-{stacking.lower()}-d{distance:.1f}", family="ood",
                             split_group=f"ood-long-{stacking}", kmesh=4,
                             metadata={"ood_kind": "long_distance", "stacking": stacking,
                                       "interlayer_distance_A": distance}))
    for sequence in ("ABA", "ABC", "ABAB", "ABCA"):
        for distance in (3.0, 4.0):
            rows.append(_row(build_multilayer(sequence, distance_A=distance),
                             tag=f"ood-multilayer-{sequence.lower()}-d{distance:.1f}", family="ood",
                             split_group=f"ood-multilayer-{sequence}", kmesh=4,
                             metadata={"ood_kind": "multilayer", "sequence": sequence,
                                       "interlayer_distance_A": distance}))
    for stacking in ("AB", "AA"):
        for strain in (-0.06, -0.04, 0.04, 0.06):
            atoms = build_bilayer(repeat=4, stacking=stacking, distance_A=3.35)
            cell = atoms.cell.array.copy(); cell[:2] *= 1.0 + strain
            atoms.set_cell(cell, scale_atoms=True)
            rows.append(_row(atoms, tag=f"ood-load-{stacking.lower()}-{strain:+.3f}", family="ood",
                             split_group=f"ood-load-{stacking}", kmesh=4,
                             metadata={"ood_kind": "load", "stacking": stacking,
                                       "in_plane_strain": strain}))

    if len(rows) != 225 or family_counts(rows) != FROZEN_COUNTS:
        raise RuntimeError(f"frozen production matrix mismatch: {len(rows)} {family_counts(rows)}")
    hashes = [row["geometry_hash"] for row in rows]
    if len(set(hashes)) != len(hashes):
        duplicates = [value for value, count in Counter(hashes).items() if count > 1]
        duplicate_tags = {
            value: [row["tag"] for row in rows if row["geometry_hash"] == value]
            for value in duplicates[:5]
        }
        raise ValueError(f"production geometry hashes are not unique: {duplicate_tags}")
    if {row["split"] for row in rows} != {"train", "validation", "test"}:
        raise ValueError("deterministic group split did not populate all three partitions")
    return rows


def _parse_incar(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if line and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip().strip(".").upper()
    return values


def _validate_source(source_run: Path) -> dict:
    metadata = json.loads((source_run / "RUN.json").read_text())
    for name, expected in metadata["input_sha256"].items():
        if sha256(source_run / name) != expected:
            raise ValueError(f"source input hash mismatch for {name}")
    incar = _parse_incar(source_run / "INCAR")
    required = {"IVDW": "202", "LSCSGRAD": "FALSE", "NSW": "0", "IBRION": "-1",
                "ISMEAR": "0", "LREAL": "FALSE"}
    for key, expected in required.items():
        if incar.get(key) != expected:
            raise ValueError(f"selected source requires {key}={expected}")
    for key, expected in {"SIGMA": 0.10, "ENCUT": 400.0, "EDIFF": 1.0e-6}.items():
        if not math.isclose(float(incar.get(key, "nan")), expected, rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError(f"selected source requires numeric {key}={expected:g}")
    return metadata


def _write_kpoints(path: Path, mesh: list[int], tag: str) -> None:
    path.write_text(f"Graphene production {tag}, Gamma-centered\n0\nGamma\n{mesh[0]} {mesh[1]} 1\n0 0 0\n")


def prepare_production_batch(
    source_run: Path, trajectory_root: Path, output_root: Path, *, source_commit: str
) -> dict:
    source_run = Path(source_run).resolve(); trajectory_root = Path(trajectory_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite production root: {output_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    source_metadata = _validate_source(source_run)
    gate = json.loads((trajectory_root / "trajectory_gate.json").read_text())
    if gate.get("schema") != "mace-ictc-graphene-short-trajectories-gate-v2" or gate.get("pass") is not True:
        raise ValueError("thermal trajectory gate is not a v2 scientific pass")
    thermal = {temperature: read(trajectory_root / f"trajectory_{temperature}K.extxyz", index=":")
               for temperature in TEMPERATURE_SEEDS}
    records = build_production_geometry_records(thermal)
    for name in ("runs", "results", "logs", "provenance"):
        (output_root / name).mkdir(parents=True, exist_ok=False)
    created_utc = datetime.now(timezone.utc).isoformat()
    tasks = []
    for task_index, row in enumerate(records, start=1):
        tag = f"g{task_index:03d}-{row['tag']}"
        run_dir = output_root / "runs" / tag
        run_dir.mkdir()
        shutil.copyfile(source_run / "INCAR", run_dir / "INCAR")
        shutil.copyfile(source_run / "POTCAR", run_dir / "POTCAR")
        _write_kpoints(run_dir / "KPOINTS", row["kmesh"], tag)
        write(run_dir / "POSCAR", row["atoms"], format="vasp", direct=True, vasp5=True, sort=False)
        staged = read(run_dir / "POSCAR")
        staged_hash = _geometry_hash(staged)
        input_hashes = {name: sha256(run_dir / name) for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}
        run_metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v1",
            "name": tag,
            "scope": "graphene-225-production-energy-component",
            "label_kind": "mbd_energy_component",
            "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
            "reference_backend": "VASP k-space MBD@rsSCS",
            "boundary_condition": "periodic-3d graphene slab",
            "expected_vasp_version": source_metadata["expected_vasp_version"],
            "periodic_geometry_sha256": staged_hash,
            "pre_staging_periodic_geometry_sha256": row["geometry_hash"],
            "family": row["family"],
            "split_group": row["split_group"],
            "split": row["split"],
            "geometry_metadata": row["metadata"],
            "num_atoms": len(staged),
            "kmesh": row["kmesh"],
            "ismear": 0,
            "sigma_eV": 0.10,
            "encut_eV": 400.0,
            "ediff_eV": 1.0e-6,
            "lreal": False,
            "force_label_available": False,
            "stress_label_available": False,
            "input_sha256": input_hashes,
            "source_run": str(source_run),
            "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
            "trajectory_gate_sha256": sha256(trajectory_root / "trajectory_gate.json"),
            "source_commit": source_commit,
            "created_utc": created_utc,
        }
        (run_dir / "RUN.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
        tasks.append({
            "task_index": task_index, "tag": tag, "family": row["family"],
            "split_group": row["split_group"], "split": row["split"],
            "num_atoms": len(staged), "kmesh": "x".join(map(str, row["kmesh"])),
            "geometry_hash": staged_hash, "run_dir": str(run_dir),
            "result_file": str(output_root / "results" / f"{tag}.json"),
        })
    preparation = {
        "schema": "mace-ictc-graphene-225-production-preparation-v1",
        "created_utc": created_utc,
        "source_commit": source_commit,
        "source_run": str(source_run),
        "source_run_manifest_sha256": sha256(source_run / "RUN.json"),
        "trajectory_root": str(trajectory_root),
        "trajectory_gate_sha256": sha256(trajectory_root / "trajectory_gate.json"),
        "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
        "label_contract": "energy component only; no force or stress labels",
        "family_counts": family_counts(records),
        "split_counts": dict(Counter(row["split"] for row in records)),
        "num_tasks": len(tasks),
        "tasks": tasks,
    }
    (output_root / "PREPARATION.json").write_text(json.dumps(preparation, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tasks[0].keys())
        writer.writeheader(); writer.writerows(tasks)
    return preparation


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = prepare_production_batch(
        args.source_run, args.trajectory_root, args.output_root, source_commit=args.source_commit
    )
    print(json.dumps({key: payload[key] for key in (
        "schema", "source_commit", "reference_method", "label_contract", "family_counts",
        "split_counts", "num_tasks",
    )}, indent=2))


if __name__ == "__main__":
    main()
