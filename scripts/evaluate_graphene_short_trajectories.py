#!/usr/bin/env python3
"""Artifact and scientific gate for three graphene short NVT families."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read

from mace_ictc.dispersion_delta import periodic_geometry_sha256


EXPECTED_TEMPERATURES = [100, 300, 500]
EXPECTED_SEEDS = {100: 10001, 300: 30001, 500: 50001}


def audit_trajectory_families(
    families: dict[int, list],
    *,
    expected_num_atoms: int = 64,
    expected_frames_per_family: int = 50,
) -> dict:
    errors = []
    hashes = set()
    rows = []
    if sorted(families) != EXPECTED_TEMPERATURES:
        errors.append(f"temperature set mismatch: {sorted(families)}")
    for temperature_K in EXPECTED_TEMPERATURES:
        frames = families.get(temperature_K, [])
        if len(frames) != expected_frames_per_family:
            errors.append(
                f"{temperature_K} K frame count {len(frames)} != {expected_frames_per_family}"
            )
            continue
        temperatures = []
        max_forces = []
        steps = []
        burst_indices = []
        burst_seeds = []
        family_ids = set()
        for frame_index, atoms in enumerate(frames):
            if len(atoms) != expected_num_atoms or not np.all(atoms.numbers == 6):
                errors.append(f"{temperature_K} K frame {frame_index} is not C{expected_num_atoms}")
            if not np.all(atoms.pbc) or not np.isfinite(atoms.positions).all():
                errors.append(f"{temperature_K} K frame {frame_index} has invalid PBC/positions")
            target = atoms.info.get("temperature_target_K")
            seed = atoms.info.get("trajectory_seed")
            if target != temperature_K or seed != EXPECTED_SEEDS[temperature_K]:
                errors.append(f"{temperature_K} K frame {frame_index} metadata mismatch")
            if atoms.info.get("force_label_available") is not False:
                errors.append(f"{temperature_K} K frame {frame_index} exposes a force label")
            if atoms.info.get("stress_label_available") is not False:
                errors.append(f"{temperature_K} K frame {frame_index} exposes a stress label")
            family_ids.add(atoms.info.get("family_id"))
            steps.append(atoms.info.get("trajectory_step"))
            burst_indices.append(atoms.info.get("trajectory_burst_index"))
            burst_seeds.append(atoms.info.get("trajectory_burst_seed"))
            instantaneous = float(atoms.info.get("temperature_instantaneous_K", float("nan")))
            temperatures.append(instantaneous)
            if "max_abs_force_eV_A" in atoms.info:
                max_forces.append(float(atoms.info["max_abs_force_eV_A"]))
            lower = atoms.positions[:, 2] < np.median(atoms.positions[:, 2])
            separation = float(atoms.positions[~lower, 2].mean() - atoms.positions[lower, 2].mean())
            if not math.isclose(separation, 3.35, abs_tol=1.0e-8):
                errors.append(f"{temperature_K} K frame {frame_index} layer centers drifted")
            distances = atoms.get_all_distances(mic=True)
            distances += np.eye(len(atoms)) * 1.0e6
            nearest = distances.min(axis=1)
            if float(nearest.min()) < 0.8 or float(nearest.max()) > 2.2:
                errors.append(f"{temperature_K} K frame {frame_index} has broken C geometry")
            geometry_hash = periodic_geometry_sha256(
                atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
            )
            if geometry_hash in hashes:
                errors.append(f"duplicate geometry: {temperature_K} K frame {frame_index}")
            hashes.add(geometry_hash)
        expected_family = (
            f"short-range-nvt-bursts-{temperature_K}K-seed{EXPECTED_SEEDS[temperature_K]}"
        )
        if family_ids != {expected_family}:
            errors.append(f"{temperature_K} K family id mismatch: {sorted(str(x) for x in family_ids)}")
        if steps != [20] * expected_frames_per_family:
            errors.append(f"{temperature_K} K burst lengths are not the frozen 20-step sequence")
        if burst_indices != list(range(expected_frames_per_family)):
            errors.append(f"{temperature_K} K burst indices are not complete and ordered")
        expected_burst_seeds = [
            EXPECTED_SEEDS[temperature_K] + index for index in range(expected_frames_per_family)
        ]
        if burst_seeds != expected_burst_seeds:
            errors.append(f"{temperature_K} K burst seeds are not the frozen sequence")
        mean_temperature = float(np.mean(temperatures))
        if not np.isfinite(temperatures).all():
            errors.append(f"{temperature_K} K contains a non-finite sampled temperature")
        if not (0.5 * temperature_K <= mean_temperature <= 1.5 * temperature_K):
            errors.append(f"{temperature_K} K mean sampled temperature is {mean_temperature}")
        if len(max_forces) != expected_frames_per_family:
            errors.append(f"{temperature_K} K is missing per-frame force stability metadata")
        elif not np.isfinite(max_forces).all() or max(max_forces) > 100.0:
            errors.append(f"{temperature_K} K force stability threshold failed")
        rows.append({
            "temperature_K": temperature_K,
            "seed": EXPECTED_SEEDS[temperature_K],
            "family_id": expected_family,
            "num_frames": len(frames),
            "mean_instantaneous_temperature_K": mean_temperature,
            "max_recorded_force_eV_A": max(max_forces) if max_forces else None,
        })
    expected_total = len(EXPECTED_TEMPERATURES) * expected_frames_per_family
    if len(hashes) != expected_total:
        errors.append(f"unique geometry count {len(hashes)} != {expected_total}")
    return {
        "schema": "mace-ictc-graphene-short-trajectories-gate-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_valid": not errors,
        "artifact_errors": errors,
        "pass": not errors,
        "expected_temperatures_K": EXPECTED_TEMPERATURES,
        "expected_frames_per_family": expected_frames_per_family,
        "expected_num_atoms": expected_num_atoms,
        "sampling_contract": "50 independent 20-step NVT bursts",
        "total_frames": sum(len(frames) for frames in families.values()),
        "unique_geometry_count": len(hashes),
        "families": rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite trajectory gate: {args.output}")
    families = {
        temperature_K: read(
            args.trajectory_root / f"trajectory_{temperature_K}K.extxyz", index=":"
        )
        for temperature_K in EXPECTED_TEMPERATURES
    }
    payload = audit_trajectory_families(families)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["artifact_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
