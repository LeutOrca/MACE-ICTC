#!/usr/bin/env python3
"""Train C6 or MBD heads on strictly paired MBD-delta labels."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_dispersion_d3_delta import (  # noqa: E402
    boundary_for_label_kind,
    build_arg_parser as _build_arg_parser,
    main as _main,
    resolve_runtime_contract,
    runtime_model_cli_args,
    validate_required_backbone_cutoff,
    validate_backbone_load_result,
)


def build_arg_parser():
    return _build_arg_parser(legacy_d3=False)


def main(argv=None):
    return _main(argv, legacy_d3=False)


if __name__ == "__main__":
    main()
