#!/usr/bin/env python3
"""Evaluate pilot/production complex-electrostatics gates from a JSON result."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _finite(*values: float) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def evaluate(metrics: dict, stage: str) -> dict:
    if stage == "pilot":
        sr = float(metrics["SR-4"]["ood_force_rmse"])
        es = float(metrics["candidate"]["ood_force_rmse"])
        sr_id = float(metrics["SR-4"]["id_force_rmse"])
        es_id = float(metrics["candidate"]["id_force_rmse"])
        checks = {
            "ood_improvement_ge_10pct": (sr - es) / sr >= 0.10,
            "response_cosine_ge_0p8": float(metrics["candidate"]["response_cosine"]) >= 0.8,
            "response_metrics_complete": bool(
                metrics["candidate"].get("response_metrics_complete", False)
            ),
            "id_degradation_le_2pct": (es_id - sr_id) / sr_id <= 0.02,
            "charge_conservation": bool(metrics["candidate"]["charge_conservation"]),
            "no_nan_or_instability": bool(metrics["candidate"]["stable"]) and _finite(sr, es, sr_id, es_id),
        }
    else:
        sr = float(metrics["SR-4-param"]["ood_force_rmse"])
        es = float(metrics["candidate"]["ood_force_rmse"])
        sr8 = float(metrics["SR-8"]["ood_force_rmse"])
        checks = {
            "ood_improvement_ge_15pct": (sr - es) / sr >= 0.15,
            "within_SR8_2pct": abs(es - sr8) / sr8 <= 0.02,
            "throughput_speedup_ge_1p5": float(metrics["candidate"]["throughput_N2048"]) / float(metrics["SR-8"]["throughput_N2048"]) >= 1.5,
            "peak_memory_reduction_ge_25pct": 1.0 - float(metrics["candidate"]["peak_memory"]) / float(metrics["SR-8"]["peak_memory"]) >= 0.25,
            "response_cosine_ge_0p8": float(metrics["candidate"]["response_cosine"]) >= 0.8,
            "response_ratio_in_range": 0.5 <= float(metrics["candidate"]["response_ratio"]) <= 2.0,
        }
    return {"stage": stage, "passed": all(checks.values()), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--stage", choices=("pilot", "production"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(json.loads(args.metrics.read_text()), args.stage)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
