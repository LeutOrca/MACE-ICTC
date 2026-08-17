#!/usr/bin/env python3
"""Summarize Stage-A cutoff pilots without authorizing a later stage."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


BASELINE_TEST_FORCE_RMSE = 0.2888  # historical 5 A short-range checkpoint
RMSE = re.compile(r"RMSE: Frmse=([0-9.eE+-]+).*Ermse=([0-9.eE+-]+)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for run in sorted(args.root.glob("c*_job*_task*")):
        audit = json.loads((run / "edge_audit.json").read_text())
        text = (run / "test_eval.log").read_text()
        match = RMSE.search(text)
        if not match:
            raise RuntimeError(f"missing eval RMSE in {run}/test_eval.log")
        force, energy = map(float, match.groups())
        rows.append({
            "run": run.name,
            "short_cutoff_A": audit["test"]["short_cutoff_A"],
            "test_force_rmse": force,
            "test_energy_rmse_per_atom": energy,
            "relative_to_historical_5A": force / BASELINE_TEST_FORCE_RMSE,
            "finite_test_metrics": bool(force >= 0.0 and energy >= 0.0),
        })
    result = {
        "historical_5A_test_force_rmse": BASELINE_TEST_FORCE_RMSE,
        "runs": rows,
        "stage_A_ready_for_human_review": len(rows) == 3 and all(row["finite_test_metrics"] for row in rows),
        "note": (
            "The historical 5 A ratio is descriptive only: these are 10-epoch pilots, "
            "whereas the historical baseline trained for 200 epochs. The 15% ordinary-accuracy "
            "criterion applies to the matched Stage-B/complete comparison, not Stage A. "
            "Stage B remains a separate explicit decision."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
