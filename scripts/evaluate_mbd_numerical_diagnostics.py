#!/usr/bin/env python3
"""Apply the preregistered MBD operator and covariance diagnostics gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mace_ictc.dispersion_delta_eval import numerical_diagnostics_gate


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-rho-m", type=float, default=1.0)
    parser.add_argument("--minimum-eigenvalue", type=float, default=1.0e-8)
    parser.add_argument("--maximum-slq-relative-error", type=float, default=0.02)
    parser.add_argument("--maximum-force-fd-error", type=float, default=1.0e-4)
    parser.add_argument("--maximum-covariance-error", type=float, default=1.0e-6)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostics result: {args.output}")
    diagnostics = json.loads(args.diagnostics.read_text())
    gate = numerical_diagnostics_gate(
        diagnostics,
        maximum_rho_m=args.maximum_rho_m,
        minimum_eigenvalue=args.minimum_eigenvalue,
        maximum_slq_relative_error=args.maximum_slq_relative_error,
        maximum_force_fd_error=args.maximum_force_fd_error,
        maximum_covariance_error=args.maximum_covariance_error,
    )
    report = {
        "schema": "mace-ictc-mbd-numerical-diagnostics-evaluation-v1",
        "input": str(args.diagnostics.resolve()),
        "gate": gate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(gate, indent=2))
    if not gate["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
