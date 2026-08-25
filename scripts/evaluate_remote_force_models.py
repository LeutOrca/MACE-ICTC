#!/usr/bin/env python3
"""Evaluate cutoff-controlled remote-force responses for trained checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ase.io import iread

from mace_ictc.cli.train import build_arg_parser
from mace_ictc.cli.train_mbd_monitor import (
    _atomic_inter_scale_shift_from_h5,
    _avg_num_neighbors_from_h5,
    build_model_from_args,
)
from mace_ictc.evaluation.calculator import MyE3NNCalculator
from mace_ictc.training.train_loop import _DEFAULT_E0_KEYS, _DEFAULT_E0_VALUES
from mace_ictc.utils.checkpoint_metadata import (
    get_arch_metadata,
    get_checkpoint_e3_state_dict,
    load_checkpoint_model_state,
    resolve_checkpoint_build_architecture,
    resolve_checkpoint_model_statistics,
)


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path")
    name, path = value.split("=", 1)
    return name, Path(path)


def load_reference_forces(path: Path) -> dict[str, np.ndarray]:
    grouped: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            grouped[row["case_id"]].append(
                (
                    int(row["atom_index"]),
                    np.asarray(
                        [
                            float(row["fx_kcal_mol_A"]),
                            float(row["fy_kcal_mol_A"]),
                            float(row["fz_kcal_mol_A"]),
                        ]
                    ),
                )
            )
    result: dict[str, np.ndarray] = {}
    for case_id, values in grouped.items():
        values.sort(key=lambda item: item[0])
        result[case_id] = np.stack([value for _, value in values])
    return result


def load_reference_energies(path: Path) -> dict[str, float]:
    with path.open() as handle:
        return {
            row["case_id"]: float(row["energy_kcal_mol"])
            for row in csv.DictReader(handle)
        }


def load_monitored_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
    """Load old monitored checkpoints without hiding architecture mismatches.

    Checkpoints created before energy scale/shift became persistent buffers do
    not carry those two keys.  The monitored builder reconstructs their values
    from the frozen training dataset immediately before this call.  No other
    missing or unexpected key is accepted.
    """
    result = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {"energy_output_scale", "energy_output_shift"}
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    if unexpected or not missing.issubset(allowed_missing):
        raise RuntimeError(
            "unsupported checkpoint mismatch: "
            f"missing={sorted(missing)} unexpected={sorted(unexpected)}"
        )


def load_calculator(
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
    data_dir: Path | None = None,
    channels: int = 128,
    num_interaction: int = 2,
    correlation: int = 3,
) -> MyE3NNCalculator:
    """Rebuild the exact monitored-training architecture and load its weights.

    The monitored checkpoints predate complete ``model_hyperparameters``
    serialization.  The generic LAMMPS checkpoint loader therefore falls back
    to a 64-channel architecture and the wrong message normalizer.  Reusing the
    monitored trainer's own builder is the only strict, non-lossy reconstruction
    path for these four checkpoints.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if data_dir is None:
        raise ValueError(
            "data_dir is required to reproduce the checkpoint's training statistics"
        )
    data_dir = Path(data_dir)
    state_dict, state_source = get_checkpoint_e3_state_dict(checkpoint)
    architecture = resolve_checkpoint_build_architecture(
        checkpoint,
        state_dict=state_dict,
        fallback_channels=channels,
        fallback_num_interaction=num_interaction,
        fallback_correlation=correlation,
    )
    parser = build_arg_parser()
    max_radius = architecture["max_radius"]
    metadata = get_arch_metadata(checkpoint)
    disp_cutoff = float(
        checkpoint.get("dispersion_cutoff", metadata.get("dispersion_cutoff", 8.0))
    )
    disp_switch_start = float(
        checkpoint.get(
            "dispersion_switch_start",
            metadata.get("dispersion_switch_start", 0.0),
        )
    )
    model_args = [
        "--data-dir", str(data_dir),
        "--channels", str(architecture["channels"]),
        "--lmax", str(architecture["lmax"]),
        "--max-ell", str(architecture["max_ell"]),
        "--num-interaction", str(architecture["num_interaction"]),
        "--correlation", str(architecture["correlation"]),
        "--function-type", architecture["function_type"],
        "--product-backend", architecture["product_backend"],
        "--max-radius", str(max_radius),
        "--dtype", architecture["dtype"],
        "--device", str(device),
        "--scaling", "rms_forces_scaling",
    ]
    if model_name == "pairwise_c6":
        model_args += [
            "--long-range-dispersion-mode", "pairwise-c6",
            "--dispersion-cutoff", str(disp_cutoff),
            "--dispersion-switch-start", str(disp_switch_start),
        ]
    elif model_name in {"isotropic_mbd", "anisotropic_mbd"}:
        model_args += [
            "--long-range-dispersion-mode", "mbd-slq",
            "--dispersion-cutoff", str(disp_cutoff),
            "--dispersion-switch-start", str(disp_switch_start),
            "--mbd-operator-backend", "edge_sparse",
            "--dispersion-slq-num-probes", "8",
            "--dispersion-slq-lanczos-steps", "16",
        ]
        if model_name == "anisotropic_mbd":
            model_args.append("--mbd-anisotropic")
    elif model_name != "short_range":
        raise ValueError(f"Unknown model name: {model_name}")
    args = parser.parse_args(model_args)

    keys_raw = checkpoint.get("atomic_energy_keys", _DEFAULT_E0_KEYS)
    values_raw = checkpoint.get("atomic_energy_values", _DEFAULT_E0_VALUES)
    keys = (
        keys_raw.detach().cpu().tolist()
        if torch.is_tensor(keys_raw)
        else list(keys_raw)
    )
    values = (
        values_raw.detach().cpu().tolist()
        if torch.is_tensor(values_raw)
        else list(values_raw)
    )
    atomic_energies = {
        int(key): float(value) for key, value in zip(keys, values)
    }

    train_h5 = data_dir / "processed_train.h5"
    fallback_avg_num_neighbors = _avg_num_neighbors_from_h5(str(train_h5))
    fallback_scale, fallback_shift = _atomic_inter_scale_shift_from_h5(
        str(train_h5),
        atomic_energy_keys=keys,
        atomic_energy_values=values,
        scaling=args.scaling,
    )
    statistics = resolve_checkpoint_model_statistics(
        checkpoint,
        fallback_avg_num_neighbors=fallback_avg_num_neighbors,
        fallback_energy_output_scale=fallback_scale,
        fallback_energy_output_shift=fallback_shift,
    )
    avg_num_neighbors = statistics["avg_num_neighbors"]
    scale = statistics["energy_output_scale"]
    shift = statistics["energy_output_shift"]
    dtype = getattr(torch, architecture["dtype"])
    model = build_model_from_args(
        args,
        device,
        dtype,
        avg_num_neighbors,
        scale,
        shift,
        keys,
    )
    state_dict, state_source = get_checkpoint_e3_state_dict(checkpoint)
    load_monitored_state_dict(model, state_dict)
    print(
        f"Loaded {model_name}: state={state_source} "
        f"avg_num_neighbors={avg_num_neighbors:.6f} "
        f"scale={scale:.6f} shift={shift:.6f}",
        flush=True,
    )
    return MyE3NNCalculator(
        model=model,
        atomic_energies_dict=atomic_energies,
        device=device,
        max_radius=max_radius,
    )


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm < 1.0e-20:
        return math.nan
    return float(np.dot(first.ravel(), second.ravel()) / norm)


def response_metrics(
    model_delta: np.ndarray,
    reference_delta: np.ndarray,
) -> dict[str, float]:
    difference = model_delta - reference_delta
    reference_norm = float(np.linalg.norm(reference_delta))
    model_norm = float(np.linalg.norm(model_delta))
    return {
        "reference_response_norm": reference_norm,
        "model_response_norm": model_norm,
        "response_mae": float(np.abs(difference).mean()),
        "response_rmse": float(np.sqrt(np.square(difference).mean())),
        "response_cosine": cosine_similarity(model_delta, reference_delta),
        "relative_norm_error": float(
            np.linalg.norm(difference) / max(reference_norm, 1.0e-20)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-forces", type=Path, required=True)
    parser.add_argument("--reference-energies", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_named_path,
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text())
    manifest_by_id = {
        case["case_id"]: case for case in manifest["cases"]
    }
    cases = {
        atoms.info["case_id"]: atoms
        for atoms in iread(args.cases, index=":")
    }
    reference_forces = load_reference_forces(args.reference_forces)
    reference_energies = load_reference_energies(args.reference_energies)

    energy_rows: list[dict] = []
    force_rows: list[dict] = []
    predictions: dict[str, dict[str, tuple[float, np.ndarray]]] = {}

    for model_name, checkpoint_path in args.checkpoint:
        calculator = load_calculator(
            model_name, checkpoint_path, device, data_dir=args.data_dir
        )
        predictions[model_name] = {}
        for case_id, atoms in cases.items():
            evaluated = atoms.copy()
            evaluated.calc = calculator
            energy = float(evaluated.get_potential_energy())
            forces = np.asarray(evaluated.get_forces())
            if not np.isfinite(energy) or not np.isfinite(forces).all():
                raise RuntimeError(
                    f"Non-finite prediction for {model_name} {case_id}"
                )
            predictions[model_name][case_id] = (energy, forces)
            energy_rows.append(
                {
                    "model": model_name,
                    "case_id": case_id,
                    "energy_kcal_mol": energy,
                    "reference_energy_kcal_mol": reference_energies[case_id],
                }
            )
            for atom_index, force in enumerate(forces):
                force_rows.append(
                    {
                        "model": model_name,
                        "case_id": case_id,
                        "atom_index": atom_index,
                        "fx_kcal_mol_A": force[0],
                        "fy_kcal_mol_A": force[1],
                        "fz_kcal_mol_A": force[2],
                    }
                )
        del calculator
        if device.type == "cuda":
            torch.cuda.empty_cache()

    response_rows: list[dict] = []
    for model_name, model_predictions in predictions.items():
        for case in manifest["cases"]:
            if case["distance_label"] != "near":
                continue
            near_id = case["case_id"]
            far_id = near_id.removesuffix("_near") + "_far"
            target_atoms = int(case["target_atoms"])
            model_near_energy, model_near_forces = model_predictions[near_id]
            model_far_energy, model_far_forces = model_predictions[far_id]
            reference_delta = (
                reference_forces[near_id][:target_atoms]
                - reference_forces[far_id][:target_atoms]
            )
            model_delta = (
                model_near_forces[:target_atoms]
                - model_far_forces[:target_atoms]
            )
            metrics = response_metrics(model_delta, reference_delta)
            mean_model = model_delta.mean(axis=0)
            mean_reference = reference_delta.mean(axis=0)
            metrics.update(
                {
                    "model": model_name,
                    "system": case["system"],
                    "source_frame": case["source_frame"],
                    "orientation": case["orientation"],
                    "near_case_id": near_id,
                    "far_case_id": far_id,
                    "target_atoms": target_atoms,
                    "model_delta_energy_kcal_mol": (
                        model_near_energy - model_far_energy
                    ),
                    "reference_delta_energy_kcal_mol": (
                        reference_energies[near_id]
                        - reference_energies[far_id]
                    ),
                    "mean_model_dfx": mean_model[0],
                    "mean_model_dfy": mean_model[1],
                    "mean_model_dfz": mean_model[2],
                    "mean_reference_dfx": mean_reference[0],
                    "mean_reference_dfy": mean_reference[1],
                    "mean_reference_dfz": mean_reference[2],
                }
            )
            response_rows.append(metrics)

    for filename, rows in [
        ("model_energies.csv", energy_rows),
        ("model_forces.csv", force_rows),
        ("remote_response.csv", response_rows),
    ]:
        with (args.output_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    grouped_metrics: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in response_rows:
        grouped_metrics[
            (row["model"], row["system"], row["orientation"])
        ].append(row)
    summary_rows = []
    for (model, system, orientation), rows in sorted(grouped_metrics.items()):
        summary_rows.append(
            {
                "model": model,
                "system": system,
                "orientation": orientation,
                "cases": len(rows),
                "mean_response_mae": float(
                    np.mean([row["response_mae"] for row in rows])
                ),
                "mean_response_rmse": float(
                    np.mean([row["response_rmse"] for row in rows])
                ),
                "mean_response_cosine": float(
                    np.nanmean([row["response_cosine"] for row in rows])
                ),
                "mean_relative_norm_error": float(
                    np.mean([row["relative_norm_error"] for row in rows])
                ),
                "mean_model_response_norm": float(
                    np.mean([row["model_response_norm"] for row in rows])
                ),
                "mean_reference_response_norm": float(
                    np.mean(
                        [row["reference_response_norm"] for row in rows]
                    )
                ),
            }
        )
    with (args.output_dir / "remote_response_summary.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    short_rows = [
        row for row in response_rows if row["model"] == "short_range"
    ]
    completion = {
        "models": [name for name, _ in args.checkpoint],
        "cases": len(cases),
        "response_comparisons": len(response_rows),
        "short_range_max_response_norm": max(
            row["model_response_norm"] for row in short_rows
        ),
        "short_range_locality_pass": max(
            row["model_response_norm"] for row in short_rows
        )
        < 1.0e-8,
        "finite": all(
            np.isfinite(
                [
                    row["response_mae"],
                    row["response_rmse"],
                    row["relative_norm_error"],
                ]
            ).all()
            for row in response_rows
        ),
    }
    completion["pass"] = bool(
        completion["short_range_locality_pass"] and completion["finite"]
    )
    (args.output_dir / "model_evaluation_complete.json").write_text(
        json.dumps(completion, indent=2) + "\n"
    )
    print(json.dumps(completion, indent=2))
    if not completion["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
