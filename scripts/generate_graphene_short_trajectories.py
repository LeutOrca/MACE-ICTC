#!/usr/bin/env python3
"""Generate one audited short-range graphene NVT trajectory family."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from mace_ictc.dispersion_delta import periodic_geometry_sha256


KCAL_MOL_TO_EV = units.kcal / units.mol
TEMPERATURE_SEEDS = {100: 10001, 300: 30001, 500: 50001}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class KcalMolToEVCalculator(Calculator):
    """Expose a training-unit calculator to ASE dynamics in eV units."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, base: Calculator):
        super().__init__()
        self.base = base

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces"),
        system_changes=all_changes,
    ):
        super().calculate(atoms, properties, system_changes)
        self.base.calculate(atoms, properties, system_changes)
        self.results = {
            "energy": float(self.base.results["energy"]) * KCAL_MOL_TO_EV,
            "forces": np.asarray(self.base.results["forces"], dtype=np.float64)
            * KCAL_MOL_TO_EV,
        }


def build_ideal_ab_supercell(
    *, repeat: int = 4, lattice_A: float = 2.465, interlayer_distance_A: float = 3.35,
    vacuum_gap_A: float = 30.0,
) -> Atoms:
    a1 = np.asarray([lattice_A, 0.0, 0.0])
    a2 = np.asarray([-0.5 * lattice_A, np.sqrt(3.0) * 0.5 * lattice_A, 0.0])
    height = interlayer_distance_A + vacuum_gap_A
    lower_z = 15.0
    primitive = Atoms(
        "C4",
        scaled_positions=np.asarray([
            [0.0, 0.0, lower_z / height],
            [1.0 / 3.0, 2.0 / 3.0, lower_z / height],
            [1.0 / 3.0, 2.0 / 3.0, (lower_z + interlayer_distance_A) / height],
            [2.0 / 3.0, 1.0 / 3.0, (lower_z + interlayer_distance_A) / height],
        ]),
        cell=np.asarray([a1, a2, [0.0, 0.0, height]]),
        pbc=True,
    )
    return primitive.repeat((repeat, repeat, 1))


def recenter_layers(
    atoms: Atoms,
    lower_mask: np.ndarray,
    upper_mask: np.ndarray,
    *,
    lower_target_z: float,
    upper_target_z: float,
) -> None:
    positions = atoms.positions
    positions[lower_mask, 2] += lower_target_z - float(positions[lower_mask, 2].mean())
    positions[upper_mask, 2] += upper_target_z - float(positions[upper_mask, 2].mean())
    atoms.positions = positions


def _load_short_range_calculator(checkpoint: Path, data_dir: Path, device: torch.device):
    from evaluate_remote_force_models import load_calculator

    base = load_calculator(
        "short_range",
        checkpoint,
        device,
        data_dir=data_dir,
        channels=128,
        num_interaction=2,
        correlation=3,
    )
    return KcalMolToEVCalculator(base)


def run_short_trajectory(
    *,
    checkpoint: Path,
    data_dir: Path,
    output_root: Path,
    temperature_K: int,
    seed: int,
    device: torch.device,
    num_frames: int = 50,
    burst_steps: int = 20,
    timestep_fs: float = 0.5,
    friction_per_fs: float = 0.01,
) -> dict:
    if temperature_K not in TEMPERATURE_SEEDS or seed != TEMPERATURE_SEEDS[temperature_K]:
        raise ValueError("temperature/seed must use the frozen 100/300/500 K contract")
    if (num_frames, burst_steps, timestep_fs) != (50, 20, 0.5):
        raise ValueError("trajectory sampling contract is frozen at 50 independent 20-step bursts")
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_root / f"trajectory_{temperature_K}K.extxyz"
    summary_path = output_root / f"trajectory_{temperature_K}K.json"
    if trajectory_path.exists() or summary_path.exists():
        raise FileExistsError(f"refusing to overwrite trajectory family {temperature_K} K")
    checkpoint = Path(checkpoint).resolve()
    data_dir = Path(data_dir).resolve()
    calculator = _load_short_range_calculator(checkpoint, data_dir, device)
    frames = []
    frame_records = []
    geometry_hashes = set()
    family_id = f"short-range-nvt-bursts-{temperature_K}K-seed{seed}"
    initial_energy = None
    initial_max_force = None
    for frame_index in range(num_frames):
        burst_seed = seed + frame_index
        rng = np.random.default_rng(burst_seed)
        atoms = build_ideal_ab_supercell()
        lower_mask = atoms.positions[:, 2] < np.median(atoms.positions[:, 2])
        upper_mask = ~lower_mask
        lower_target_z = float(atoms.positions[lower_mask, 2].mean())
        upper_target_z = float(atoms.positions[upper_mask, 2].mean())
        atoms.calc = calculator
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=temperature_K, force_temp=True, rng=rng
        )
        Stationary(atoms, preserve_temperature=True)
        dyn = Langevin(
            atoms,
            timestep_fs * units.fs,
            temperature_K=temperature_K,
            friction=friction_per_fs / units.fs,
            rng=rng,
            fixcm=False,
        )

        def maintain_layer_centers():
            recenter_layers(
                atoms,
                lower_mask,
                upper_mask,
                lower_target_z=lower_target_z,
                upper_target_z=upper_target_z,
            )

        dyn.attach(maintain_layer_centers, interval=1)
        burst_initial_energy = float(atoms.get_potential_energy())
        burst_initial_forces = np.asarray(atoms.get_forces())
        if not math.isfinite(burst_initial_energy) or not np.isfinite(burst_initial_forces).all():
            raise RuntimeError(f"non-finite initial state for burst {frame_index}")
        if initial_energy is None:
            initial_energy = burst_initial_energy
            initial_max_force = float(np.abs(burst_initial_forces).max())
        dyn.run(burst_steps)
        energy_eV = float(atoms.get_potential_energy())
        forces_eV_A = np.asarray(atoms.get_forces())
        instantaneous_temperature_K = float(atoms.get_temperature())
        if not (
            math.isfinite(energy_eV)
            and np.isfinite(forces_eV_A).all()
            and math.isfinite(instantaneous_temperature_K)
        ):
            raise RuntimeError(f"non-finite trajectory state at frame {frame_index}")
        frame = atoms.copy()
        frame.calc = None
        step = burst_steps
        frame.info.update(
            temperature_target_K=temperature_K,
            temperature_instantaneous_K=instantaneous_temperature_K,
            trajectory_seed=seed,
            trajectory_step=step,
            trajectory_burst_index=frame_index,
            trajectory_burst_seed=burst_seed,
            timestep_fs=timestep_fs,
            family_id=family_id,
            source_model="graphene-short-range-model_sr",
            source_model_checkpoint_sha256=sha256(checkpoint),
            source_model_unit_conversion="kcal/mol to eV",
            source_model_energy_eV=energy_eV,
            max_abs_force_eV_A=float(np.abs(forces_eV_A).max()),
            force_label_available=False,
            stress_label_available=False,
        )
        geometry_hash = periodic_geometry_sha256(
            frame.positions, frame.numbers, frame.cell.array, frame.pbc
        )
        if geometry_hash in geometry_hashes:
            raise RuntimeError("duplicate geometry within trajectory family")
        geometry_hashes.add(geometry_hash)
        frames.append(frame)
        frame_records.append({
            "frame_index": frame_index,
            "trajectory_step": step,
            "trajectory_burst_seed": burst_seed,
            "periodic_geometry_sha256": geometry_hash,
            "temperature_instantaneous_K": instantaneous_temperature_K,
            "energy_eV": energy_eV,
            "max_abs_force_eV_A": float(np.abs(forces_eV_A).max()),
        })
    write(trajectory_path, frames, format="extxyz")
    summary = {
        "schema": "mace-ictc-graphene-short-trajectory-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "temperature_K": temperature_K,
        "seed": seed,
        "family_id": family_id,
        "device": str(device),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "training_data_dir": str(data_dir),
        "training_h5_sha256": sha256(data_dir / "processed_train.h5"),
        "unit_conversion_kcal_mol_to_eV": KCAL_MOL_TO_EV,
        "num_frames": num_frames,
        "sampling_contract": "50 independent 20-step NVT bursts",
        "burst_steps": burst_steps,
        "timestep_fs": timestep_fs,
        "friction_per_fs": friction_per_fs,
        "initial_energy_eV": initial_energy,
        "initial_max_abs_force_eV_A": initial_max_force,
        "trajectory_file": str(trajectory_path),
        "trajectory_sha256": sha256(trajectory_path),
        "frames": frame_records,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--temperature-K", type=int, choices=[100, 300, 500], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    payload = run_short_trajectory(
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        output_root=args.output_root,
        temperature_K=args.temperature_K,
        seed=args.seed,
        device=torch.device(args.device),
    )
    print(json.dumps({key: payload[key] for key in (
        "temperature_K", "seed", "family_id", "num_frames", "trajectory_sha256"
    )}, indent=2))


if __name__ == "__main__":
    main()
