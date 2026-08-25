#!/usr/bin/env python3
"""Recompute one checkpoint's MBD diagnostics with production edge masking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diagnose_long_range_channel import load_calculator
from mace_ictc.cli.train_mbd_monitor import _collect_l2_diagnostics
from mace_ictc.data import H5Dataset, collate_fn_h5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["isotropic_mbd", "anisotropic_mbd"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    calculator = load_calculator(
        args.mode, args.checkpoint, device, data_dir=args.data_dir
    )
    batch = next(iter(DataLoader(
        H5Dataset(prefix="valid", data_dir=str(args.data_dir)),
        batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_fn_h5,
    )))
    extras = batch[10]
    required = ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts")
    if not all(key in extras for key in required):
        raise RuntimeError("explicit dispersion_edge_* required")
    payload = {
        "pos": batch[0].to(device), "A": batch[1].to(device),
        "batch_idx": batch[2].to(device), "edge_src": batch[5].to(device),
        "edge_dst": batch[6].to(device), "edge_shifts": batch[7].to(device),
        "cell": batch[8].to(device),
        "dispersion_edges": tuple(extras[key].to(device) for key in required),
    }
    diag = _collect_l2_diagnostics(calculator.model, payload)
    diag.pop("l2_norm_per_atom", None)
    diag.pop("l2_channel_norm", None)
    diag["mode"] = args.mode
    diag["checkpoint"] = str(args.checkpoint.resolve())
    diag["production_same_graph_canonical_mask"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps(diag, indent=2), flush=True)


if __name__ == "__main__":
    main()
