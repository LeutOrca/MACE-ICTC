#!/usr/bin/env python3
"""Apply the preregistered normalized MBD size-effect gate.

The input JSON must contain seed-level ``baseline`` and ``connected`` arrays
for ``response_reference_ratio``, ``response_cosine``, and ``E3_error`` plus
the exposure/update controls.  Absolute response norms may be reported by the
caller but are deliberately ignored here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mace_ictc.dispersion_delta_eval import size_effect_gate


def evaluate(path: Path, *, n_resamples: int) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("schema") != "mace-ictc-mbd-size-effect-comparison-v1":
        raise ValueError("unsupported or missing size-effect comparison schema")
    gate = size_effect_gate(
        payload["baseline"],
        payload["connected"],
        atom_exposure_matched=bool(payload.get("atom_exposure_matched")),
        optimizer_updates_matched=bool(payload.get("optimizer_updates_matched")),
        connected_series_kind=str(payload.get("connected_series_kind", "")),
        n_resamples=n_resamples,
        seed=int(payload.get("bootstrap_seed", 0)),
    )
    return {
        "schema": "mace-ictc-mbd-size-effect-evaluation-v1",
        "input": str(path.resolve()),
        "gate": gate,
        "important": "absolute response norm is excluded from the pass decision",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite size-effect result: {args.output}")
    report = evaluate(args.comparison, n_resamples=args.bootstrap_resamples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["gate"], indent=2))
    if not report["gate"]["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
