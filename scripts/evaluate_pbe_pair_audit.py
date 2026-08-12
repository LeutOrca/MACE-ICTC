#!/usr/bin/env python3
"""Evaluate the hard gates for the nine-point paired PBE/D3 audit."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delta-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.delta_dir.glob("src*_sep*.json"))
    rows = [json.loads(path.read_text()) for path in files]
    groups: dict[str, list[tuple[float, dict]]] = {}
    for row in rows:
        match = re.fullmatch(r"(src\d+)_sep([\d.]+)", row["name"])
        if not match:
            raise ValueError(row["name"])
        groups.setdefault(match.group(1), []).append((float(match.group(2)), row))

    checks = {
        "nine_results_present": len(rows) == 9,
        "three_sources_present": len(groups) == 3 and all(len(values) == 3 for values in groups.values()),
        "all_results_valid": bool(rows) and all(row["valid"] for row in rows),
        "geometry_exact": bool(rows) and max(row["position_max_abs_diff_A"] for row in rows) <= 2.0e-6,
        "edisp_energy_match": bool(rows) and all(
            row["edisp_abs_error_eV"] is not None and row["edisp_abs_error_eV"] <= 2.0e-4
            for row in rows
        ),
        "net_force_conservation": bool(rows) and max(row["net_delta_force_norm_eV_A"] for row in rows) <= 2.0e-4,
    }
    monotonic = {}
    attractive = {}
    for source, values in groups.items():
        ordered = [row for _, row in sorted(values)]
        energies = np.asarray([row["delta_energy_eV"] for row in ordered])
        normal = np.asarray([row["normal_antisymmetric_delta_fz_eV_A"] for row in ordered])
        monotonic[source] = bool(np.all(np.diff(energies) > 0.0))
        attractive[source] = bool(np.all(normal < 0.0) or np.all(normal > 0.0))
    checks["d3_energy_monotonic"] = len(monotonic) == 3 and all(monotonic.values())
    checks["normal_force_direction_consistent"] = len(attractive) == 3 and all(attractive.values())

    report = {
        "schema": "mace-ictc-d3-pair-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_pass": all(checks.values()),
        "checks": checks,
        "per_source_energy_monotonic": monotonic,
        "per_source_force_direction_consistent": attractive,
        "max_position_abs_diff_A": max((row["position_max_abs_diff_A"] for row in rows), default=None),
        "max_edisp_abs_error_eV": max((row["edisp_abs_error_eV"] for row in rows if row["edisp_abs_error_eV"] is not None), default=None),
        "max_net_delta_force_norm_eV_A": max((row["net_delta_force_norm_eV_A"] for row in rows), default=None),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gate_pass": report["gate_pass"], "checks": checks}, indent=2))
    if not report["gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
