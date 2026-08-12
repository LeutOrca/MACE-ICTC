#!/usr/bin/env python3
"""Evaluate paired-D3 C6 models on held-out sources with energy and force gates."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read

sys.path.insert(0, "scripts")
from evaluate_remote_force_models import load_calculator


TASK_LABELS = {
    1: "seed0",
    2: "seed1",
    3: "seed2",
    4: "shuffle",
    5: "fixed-prior",
    6: "energy-only",
    7: "no-long-edge",
}


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    for value in np.unique(values):
        mask = values == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) < 1.0e-12 or np.std(second) < 1.0e-12:
        return float("nan")
    return float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])


def ratio(prediction: np.ndarray, reference: np.ndarray) -> float:
    threshold = max(float(np.max(np.abs(reference))) * 1.0e-3, 1.0e-8)
    mask = np.abs(reference) >= threshold
    return float(np.median(np.abs(prediction[mask]) / np.abs(reference[mask])))


def layer_normal(forces: np.ndarray, positions: np.ndarray) -> float:
    upper = positions[:, 2] > np.median(positions[:, 2])
    return float(0.5 * (forces[upper, 2].mean() - forces[~upper, 2].mean()))


def checkpoint_map(checkpoint_dir: Path, training_job: str) -> dict[str, Path]:
    output = {}
    for task, label in TASK_LABELS.items():
        pattern = checkpoint_dir / f"c6_d3delta_job{training_job}_task{task}_{label}.pth"
        matches = glob.glob(str(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one checkpoint for {label}: {pattern}")
        output[label] = Path(matches[0])
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--training-job", required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = list(read(args.data_dir / "frames_heldout33.xyz", index=":", format="extxyz"))
    manifest = list(__import__("csv").DictReader((args.data_dir / "dataset_manifest.csv").open()))
    heldout_rows = [row for row in manifest if row["split"] == "heldout33"]
    if len(frames) != 33 or len(heldout_rows) != 33:
        raise ValueError("held-out dataset is not 33 frames")
    for atoms, row in zip(frames, heldout_rows):
        atoms.info["source"] = int(row["source"])
        atoms.info["sep"] = float(row["sep"])

    backbone = load_calculator(
        "short_range", args.backbone_checkpoint, device, data_dir=args.data_dir,
        channels=128, num_interaction=2, correlation=3,
    )
    models = checkpoint_map(args.checkpoint_dir, args.training_job)
    report = {"schema": "mace-ictc-d3delta-acceptance-v1", "models": {}}
    for label, checkpoint in models.items():
        calculator = load_calculator(
            "pairwise_c6", checkpoint, device, data_dir=args.data_dir,
            channels=128, num_interaction=2, correlation=3,
        )
        calculator.dispersion_radius = 12.0
        predictions = []
        for atoms, row in zip(frames, heldout_rows):
            reference_force = atoms.arrays.get("force", atoms.arrays.get("forces"))
            if reference_force is None:
                raise ValueError("held-out frame has no D3-delta force")
            first = atoms.copy(); first.calc = calculator
            full_energy = float(first.get_potential_energy())
            full_force = np.asarray(first.get_forces())
            second = atoms.copy(); second.calc = backbone
            short_energy = float(second.get_potential_energy())
            short_force = np.asarray(second.get_forces())
            pred_energy = full_energy - short_energy
            pred_force = full_force - short_force
            predictions.append({
                "source": int(row["source"]), "sep": float(row["sep"]),
                "ref_energy": float(row["delta_energy_eV"]), "pred_energy": pred_energy,
                "ref_force": np.asarray(reference_force), "pred_force": pred_force,
                "positions": np.asarray(atoms.positions),
            })

        per_source = {}
        all_force_error = []
        for source in (7, 8, 9):
            subset = sorted((item for item in predictions if item["source"] == source), key=lambda item: item["sep"])
            ref_energy = np.asarray([item["ref_energy"] for item in subset])
            pred_energy = np.asarray([item["pred_energy"] for item in subset])
            ref_energy_centered = ref_energy - ref_energy.mean()
            pred_energy_centered = pred_energy - pred_energy.mean()
            ref_normal = np.asarray([layer_normal(item["ref_force"], item["positions"]) for item in subset])
            pred_normal = np.asarray([layer_normal(item["pred_force"], item["positions"]) for item in subset])
            force_error = np.concatenate([(item["pred_force"] - item["ref_force"]).reshape(-1) for item in subset])
            all_force_error.append(force_error)
            per_source[f"src{source:02d}"] = {
                "seps": [item["sep"] for item in subset],
                "energy_spearman": spearman(pred_energy_centered, ref_energy_centered),
                "energy_ratio": ratio(pred_energy_centered, ref_energy_centered),
                "normal_force_direction_rate": float(np.mean(np.sign(pred_normal) == np.sign(ref_normal))),
                "normal_force_spearman": spearman(pred_normal, ref_normal),
                "normal_force_ratio": ratio(pred_normal, ref_normal),
                "atomic_force_rmse_eV_A": float(np.sqrt(np.mean(np.square(force_error)))),
                "ref_energy_centered_eV": ref_energy_centered.tolist(),
                "pred_energy_centered_eV": pred_energy_centered.tolist(),
                "ref_normal_force_eV_A": ref_normal.tolist(),
                "pred_normal_force_eV_A": pred_normal.tolist(),
            }
        values = list(per_source.values())
        aggregate = {
            "median_direction_rate": float(np.median([value["normal_force_direction_rate"] for value in values])),
            "median_spearman": float(np.median([value["normal_force_spearman"] for value in values])),
            "median_ratio": float(np.median([value["normal_force_ratio"] for value in values])),
            "atomic_force_rmse_eV_A": float(np.sqrt(np.mean(np.square(np.concatenate(all_force_error))))),
        }
        aggregate["individual_gate_pass"] = bool(
            aggregate["median_direction_rate"] >= 0.90
            and aggregate["median_spearman"] >= 0.80
            and 0.50 <= aggregate["median_ratio"] <= 2.00
        )
        report["models"][label] = {
            "checkpoint": str(checkpoint), "per_source": per_source, "aggregate": aggregate,
        }
        del calculator
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    main_labels = ("seed0", "seed1", "seed2")
    seeds_pass = all(report["models"][label]["aggregate"]["individual_gate_pass"] for label in main_labels)
    learned_rmse = float(np.median([report["models"][label]["aggregate"]["atomic_force_rmse_eV_A"] for label in main_labels]))
    shuffle_pass = report["models"]["shuffle"]["aggregate"]["individual_gate_pass"]
    prior_rmse = report["models"]["fixed-prior"]["aggregate"]["atomic_force_rmse_eV_A"]
    report["gate"] = {
        "three_seeds_pass": seeds_pass,
        "shuffle_control_fails": not shuffle_pass,
        "learned_force_rmse_better_than_fixed_prior": learned_rmse < prior_rmse,
    }
    report["gate"]["paper_gate_pass"] = all(report["gate"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["gate"], indent=2))
    if not report["gate"]["paper_gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
