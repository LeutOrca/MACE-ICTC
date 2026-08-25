#!/usr/bin/env python3
"""Build cutoff-controlled remote-force cases and optional GFN2-xTB labels."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread, write
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.units import Bohr, Hartree


def connected_components(atoms: Atoms) -> list[np.ndarray]:
    cutoffs = natural_cutoffs(atoms, mult=1.15)
    neighbors = NeighborList(
        cutoffs,
        skin=0.0,
        self_interaction=False,
        bothways=True,
    )
    neighbors.update(atoms)
    seen: set[int] = set()
    components: list[np.ndarray] = []
    for start in range(len(atoms)):
        if start in seen:
            continue
        stack = [start]
        component: list[int] = []
        seen.add(start)
        while stack:
            index = stack.pop()
            component.append(index)
            linked, _ = neighbors.get_neighbors(index)
            for neighbor in linked.tolist():
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(np.asarray(sorted(component), dtype=int))
    return sorted(components, key=len, reverse=True)


def minimum_distance(a: np.ndarray, b: np.ndarray) -> float:
    delta = a[:, None, :] - b[None, :, :]
    return float(np.linalg.norm(delta, axis=-1).min())


def closest_component_pair(
    atoms: Atoms,
    components: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    candidates = [component for component in components if len(component) >= 5]
    if len(candidates) < 2:
        raise RuntimeError(
            f"Expected at least two molecular components, found "
            f"{[len(c) for c in components]}"
        )
    return min(
        combinations(candidates, 2),
        key=lambda pair: minimum_distance(
            atoms.positions[pair[0]], atoms.positions[pair[1]]
        ),
    )


def rotation_matrix_y(angle_degrees: float) -> np.ndarray:
    angle = np.deg2rad(angle_degrees)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )


def center_positions(atoms: Atoms) -> np.ndarray:
    masses = atoms.get_masses()
    center = np.average(atoms.positions, axis=0, weights=masses)
    return atoms.positions - center


def translate_to_gap(
    fixed: np.ndarray,
    moving_centered: np.ndarray,
    direction: np.ndarray,
    target_gap: float,
) -> np.ndarray:
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)

    def gap(distance: float) -> float:
        return minimum_distance(
            fixed,
            moving_centered + direction[None, :] * distance,
        )

    previous_distance = 0.0
    previous_gap = gap(previous_distance)
    bracket = None
    for distance in np.linspace(0.1, 80.0, 800):
        current_gap = gap(float(distance))
        if previous_gap < target_gap <= current_gap:
            bracket = (previous_distance, float(distance))
            break
        previous_distance = float(distance)
        previous_gap = current_gap
    if bracket is None:
        raise RuntimeError(f"Could not place component at gap {target_gap}")

    low, high = bracket
    for _ in range(80):
        midpoint = 0.5 * (low + high)
        if gap(midpoint) < target_gap:
            low = midpoint
        else:
            high = midpoint
    placed = moving_centered + direction[None, :] * high
    actual = minimum_distance(fixed, placed)
    if abs(actual - target_gap) > 1.0e-6:
        raise RuntimeError(
            f"Gap placement failed: target={target_gap}, actual={actual}"
        )
    return placed


def build_case(
    source: Atoms,
    first: np.ndarray,
    second: np.ndarray,
    gap: float,
    angle_degrees: float,
) -> Atoms:
    atoms_a = source[first].copy()
    atoms_b = source[second].copy()
    positions_a = center_positions(atoms_a)
    positions_b = center_positions(atoms_b)
    positions_b = positions_b @ rotation_matrix_y(angle_degrees).T
    positions_b = translate_to_gap(
        positions_a,
        positions_b,
        np.asarray([1.0, 0.0, 0.0]),
        gap,
    )
    pair = atoms_a + atoms_b
    pair.positions[: len(atoms_a)] = positions_a
    pair.positions[len(atoms_a) :] = positions_b
    pair.set_cell(np.eye(3) * 100.0)
    pair.set_pbc(False)
    pair.arrays["component_id"] = np.concatenate(
        [
            np.zeros(len(atoms_a), dtype=int),
            np.ones(len(atoms_b), dtype=int),
        ]
    )
    pair.arrays["target_mask"] = np.concatenate(
        [
            np.ones(len(atoms_a), dtype=int),
            np.zeros(len(atoms_b), dtype=int),
        ]
    )
    return pair


def tblite_singlepoint(atoms: Atoms) -> tuple[float, np.ndarray]:
    from tblite.interface import Calculator

    calculator = Calculator(
        "GFN2-xTB",
        atoms.get_atomic_numbers().astype(np.int32),
        atoms.positions / Bohr,
    )
    result = calculator.singlepoint().dict()
    energy_ev = float(result["energy"]) * Hartree
    forces_ev_per_a = -np.asarray(result["gradient"]) * Hartree / Bohr
    ev_to_kcal_mol = 23.06054783061903
    return energy_ev * ev_to_kcal_mol, forces_ev_per_a * ev_to_kcal_mol


def parse_system(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path.xyz")
    name, path = value.split("=", 1)
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--system",
        action="append",
        type=parse_system,
        required=True,
        help="Repeat NAME=/absolute/path.xyz for each source system.",
    )
    parser.add_argument("--frames-per-system", type=int, default=3)
    parser.add_argument("--near-gap", type=float, default=6.5)
    parser.add_argument("--far-gap", type=float, default=9.5)
    parser.add_argument("--rotation-degrees", type=float, default=90.0)
    parser.add_argument("--short-cutoff", type=float, default=6.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-reference", action="store_true")
    args = parser.parse_args()

    if args.near_gap <= args.short_cutoff:
        raise ValueError("near-gap must remain outside the short-range cutoff")
    if args.far_gap <= args.near_gap:
        raise ValueError("far-gap must be greater than near-gap")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.output_dir / "remote_force_cases.extxyz"
    if cases_path.exists():
        cases_path.unlink()

    manifest: list[dict] = []
    reference_force_rows: list[dict] = []
    reference_energy_rows: list[dict] = []
    orientations = [
        ("axial", 0.0),
        ("rotated", args.rotation_degrees),
    ]

    for system_name, source_path in args.system:
        for frame_index, source in enumerate(
            iread(source_path, index=f":{args.frames_per_system}")
        ):
            components = connected_components(source)
            first, second = closest_component_pair(source, components)
            source_direction = (
                source.positions[second].mean(axis=0)
                - source.positions[first].mean(axis=0)
            )
            if np.linalg.norm(source_direction) < 1.0e-12:
                source_direction = np.asarray([1.0, 0.0, 0.0])
            for orientation, angle_degrees in orientations:
                for distance_label, gap in [
                    ("near", args.near_gap),
                    ("far", args.far_gap),
                ]:
                    case_id = (
                        f"{system_name}_f{frame_index:03d}_"
                        f"{orientation}_{distance_label}"
                    )
                    case = build_case(
                        source,
                        first,
                        second,
                        gap,
                        angle_degrees,
                    )
                    case.info.update(
                        {
                            "case_id": case_id,
                            "system": system_name,
                            "source_frame": frame_index,
                            "orientation": orientation,
                            "distance_label": distance_label,
                            "minimum_intercomponent_gap_A": gap,
                            "target_atoms": len(first),
                        }
                    )
                    write(cases_path, case, append=True, format="extxyz")
                    record = {
                        "case_id": case_id,
                        "system": system_name,
                        "source_path": str(source_path),
                        "source_frame": frame_index,
                        "orientation": orientation,
                        "distance_label": distance_label,
                        "minimum_intercomponent_gap_A": gap,
                        "target_atoms": len(first),
                        "remote_atoms": len(second),
                        "component_sizes": [len(c) for c in components],
                    }
                    if args.run_reference:
                        energy, forces = tblite_singlepoint(case)
                        record["reference_energy_kcal_mol"] = energy
                        reference_energy_rows.append(
                            {
                                "case_id": case_id,
                                "energy_kcal_mol": energy,
                            }
                        )
                        for atom_index, force in enumerate(forces):
                            reference_force_rows.append(
                                {
                                    "case_id": case_id,
                                    "atom_index": atom_index,
                                    "fx_kcal_mol_A": force[0],
                                    "fy_kcal_mol_A": force[1],
                                    "fz_kcal_mol_A": force[2],
                                }
                            )
                    manifest.append(record)

    with (args.output_dir / "manifest.json").open("w") as handle:
        json.dump(
            {
                "near_gap_A": args.near_gap,
                "far_gap_A": args.far_gap,
                "short_cutoff_A": args.short_cutoff,
                "rotation_degrees": args.rotation_degrees,
                "model_native_units": {
                    "energy": "kcal/mol",
                    "force": "kcal/mol/Angstrom",
                },
                "reference": (
                    "GFN2-xTB via tblite, converted from atomic units"
                    if args.run_reference
                    else None
                ),
                "cases": manifest,
            },
            handle,
            indent=2,
        )

    if args.run_reference:
        for filename, rows in [
            ("reference_energies.csv", reference_energy_rows),
            ("reference_forces.csv", reference_force_rows),
        ]:
            with (args.output_dir / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    print(
        json.dumps(
            {
                "systems": [name for name, _ in args.system],
                "cases": len(manifest),
                "reference": args.run_reference,
                "output_dir": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
