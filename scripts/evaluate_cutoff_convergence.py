#!/usr/bin/env python3
"""Matched cutoff/switch diagnostic for the fixed-C6 MD22 pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from evaluate_fixed_c6_pilot import evaluate_remote_sweep, evaluate_split_components
from evaluate_remote_force_models import load_calculator, load_reference_forces


CONFIGS = (
    ("hard_8A", 8.0, 0.0),
    ("hard_10A", 10.0, 0.0),
    ("hard_12A", 12.0, 0.0),
    ("hard_16A", 16.0, 0.0),
    ("switch_10_12A", 12.0, 10.0),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-forces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    calculator = load_calculator(
        "pairwise_c6", args.checkpoint, device, data_dir=args.data_dir
    )
    wrapper = calculator.model.dispersion
    manifest = json.loads(args.manifest.read_text())
    reference_forces = load_reference_forces(args.reference_forces)
    summaries = []
    sweep_rows = []

    for label, cutoff, switch_start in CONFIGS:
        calculator.model.dispersion_cutoff = float(cutoff)
        calculator.model.dispersion_switch_start = float(switch_start)
        wrapper.cutoff = float(cutoff)
        wrapper.switch_start = float(switch_start)
        calculator.dispersion_radius = float(cutoff)
        cached_summary = args.output_dir / label / "test" / "component_summary.json"
        if cached_summary.exists():
            summary = json.loads(cached_summary.read_text())
        else:
            summary = evaluate_split_components(
                label, calculator, args.data_dir, args.output_dir, args.batch_size, "test"
            )
        summary["cutoff_A"] = cutoff
        summary["switch_start_A"] = switch_start
        summaries.append(summary)
        evaluate_remote_sweep(
            label,
            calculator,
            args.cases,
            manifest,
            reference_forces,
            [1.0],
            sweep_rows,
        )

    (args.output_dir / "cutoff_component_summaries.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    with (args.output_dir / "cutoff_remote_response.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0]))
        writer.writeheader()
        writer.writerows(sweep_rows)

    finite = all(
        math.isfinite(s["with_long_range"]["force_rmse"])
        and math.isfinite(s["with_long_range"]["energy_rmse_per_atom"])
        for s in summaries
    ) and all(math.isfinite(r["mean_model_response_norm"]) for r in sweep_rows)
    completion = {
        "configs": [
            {"label": label, "cutoff_A": cutoff, "switch_start_A": start}
            for label, cutoff, start in CONFIGS
        ],
        "summaries": len(summaries),
        "remote_rows": len(sweep_rows),
        "finite": finite,
        "pass": finite and len(summaries) == len(CONFIGS) and len(sweep_rows) == len(CONFIGS),
    }
    (args.output_dir / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(completion, indent=2), flush=True)
    if not completion["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
