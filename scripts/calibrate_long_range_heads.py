#!/usr/bin/env python3
"""Find constant-head long-range configurations with measurable remote response."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from ase.io import iread

from evaluate_remote_force_models import (
    load_calculator,
    load_reference_forces,
    response_metrics,
)


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path")
    name, path = value.split("=", 1)
    return name, Path(path)


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("softplus target must be positive")
    if value > 30.0:
        return value
    return math.log(math.expm1(value))


def make_constant(head: torch.nn.Sequential, value: float) -> None:
    final = head[-1]
    if not isinstance(final, torch.nn.Linear):
        raise TypeError(f"Expected final Linear layer, got {type(final)!r}")
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(inverse_softplus(value))


def remote_metrics(calculator, cases, manifest, reference_forces) -> dict[str, float]:
    predictions = {}
    for case_id, atoms in cases.items():
        evaluated = atoms.copy()
        evaluated.calc = calculator
        predictions[case_id] = np.asarray(evaluated.get_forces())
    norms, refs, rmses, maes = [], [], [], []
    for case in manifest["cases"]:
        if case["distance_label"] != "near":
            continue
        near_id = case["case_id"]
        far_id = near_id.removesuffix("_near") + "_far"
        n = int(case["target_atoms"])
        delta = predictions[near_id][:n] - predictions[far_id][:n]
        ref = reference_forces[near_id][:n] - reference_forces[far_id][:n]
        metrics = response_metrics(delta, ref)
        norms.append(metrics["model_response_norm"])
        refs.append(metrics["reference_response_norm"])
        rmses.append(metrics["response_rmse"])
        maes.append(metrics["response_mae"])
    mean_norm = float(np.mean(norms))
    mean_ref = float(np.mean(refs))
    return {
        "mean_model_response_norm": mean_norm,
        "mean_reference_response_norm": mean_ref,
        "response_norm_fraction": mean_norm / max(mean_ref, 1.0e-20),
        "mean_response_mae": float(np.mean(maes)),
        "mean_response_rmse": float(np.mean(rmses)),
    }


def pairwise_grid(term):
    for c6, r0 in itertools.product(
        (1.0, 10.0, 100.0, 1000.0, 10000.0),
        (0.5, 1.0, 2.0, 4.0),
    ):
        make_constant(term.c6_head, c6)
        make_constant(term.r0_head, max(r0 - float(term.r0_floor), 1.0e-8))
        with torch.no_grad():
            term.s6.fill_(1.0)
        yield {"c6": c6, "r0_A": r0, "s6": 1.0}


def mbd_grid(term):
    for alpha, omega, coupling in itertools.product(
        (0.001, 0.01, 0.1, 1.0, 10.0),
        (0.01, 0.1, 1.0),
        (0.03, 0.3, 1.0),
    ):
        make_constant(
            term.alpha_head,
            max(alpha - float(term.alpha_floor), 1.0e-12),
        )
        make_constant(
            term.omega_head,
            max(omega - float(term.omega_floor), 1.0e-12),
        )
        with torch.no_grad():
            term.coupling_scale.fill_(coupling)
        yield {"alpha": alpha, "omega": omega, "coupling_scale": coupling}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", type=parse_named_path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-forces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cases = {a.info["case_id"]: a for a in iread(args.cases, index=":")}
    manifest = json.loads(args.manifest.read_text())
    reference_forces = load_reference_forces(args.reference_forces)
    rows = []

    for name, checkpoint in args.checkpoint:
        calculator = load_calculator(name, checkpoint, device)
        term = calculator.model.dispersion.term
        original = {key: value.detach().clone() for key, value in term.state_dict().items()}
        grid = pairwise_grid(term) if hasattr(term, "s6") else mbd_grid(term)
        for index, config in enumerate(grid):
            row = {"model": name, "candidate": index, **config}
            try:
                metrics = remote_metrics(
                    calculator, cases, manifest, reference_forces
                )
                row.update(metrics)
                row["finite"] = all(math.isfinite(v) for v in metrics.values())
                row["error"] = ""
            except Exception as exc:
                row.update({
                    "mean_model_response_norm": math.nan,
                    "mean_reference_response_norm": math.nan,
                    "response_norm_fraction": math.nan,
                    "mean_response_mae": math.nan,
                    "mean_response_rmse": math.nan,
                    "finite": False,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            rows.append(row)
            print(json.dumps(row), flush=True)
        term.load_state_dict(original)
        del calculator
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fieldnames = sorted({key for row in rows for key in row})
    with (args.output_dir / "constant_head_grid.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    finite = [row for row in rows if row["finite"]]
    ranked = sorted(
        finite,
        key=lambda row: abs(math.log10(max(row["response_norm_fraction"], 1.0e-30))),
    )
    completion = {
        "candidates": len(rows),
        "finite_candidates": len(finite),
        "best_by_response_fraction": ranked[:10],
        "pass": bool(finite and ranked[0]["response_norm_fraction"] >= 1.0e-3),
    }
    (args.output_dir / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(completion, indent=2), flush=True)
    if not completion["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
