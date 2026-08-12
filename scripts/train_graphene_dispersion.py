#!/usr/bin/env python3
"""Train graphene-flexscan dispersion models: module-level vs whole-model.

Protocols
---------
joint (whole-model level)
    Backbone + dispersion head trained together on the small-d training set.
    ``--dispersion-lr`` gives the dispersion module its own learning rate.

module (module level)
    Backbone frozen from a short-range checkpoint; ONLY the dispersion
    module is trained (residual fitting: the frozen backbone supplies the
    short-range energy, the head learns the interlayer response).

Modes
-----
sr         short-range backbone only (baseline / backbone checkpoint source)
c6         learned pairwise-C6 dispersion
mbd        isotropic MBD (mbd-slq, edge_sparse)
mbd-aniso  anisotropic MBD (mbd-slq, edge_sparse)
fixed-c6   constant C6/R0 head (frozen) with trainable backbone (mechanism
           control; equivalent to scripts/train_fixed_dispersion_pilot.py)

Example (module-level learned C6):
    python scripts/train_graphene_dispersion.py --data-dir ... \\
        --mode c6 --protocol module --backbone-checkpoint model_sr.pth \\
        --lr 3e-3 --epochs 10 [remaining train_mbd_monitor args]
"""

from __future__ import annotations

import argparse
import math

import torch

from mace_ictc.cli import train_mbd_monitor as base


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("softplus target must be positive")
    if value > 30.0:
        return value
    return math.log(math.expm1(value))


def set_constant_head(head: torch.nn.Sequential, value: float) -> None:
    final = head[-1]
    if not isinstance(final, torch.nn.Linear):
        raise TypeError(f"Expected final Linear layer, got {type(final)!r}")
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(inverse_softplus(value))


def freeze_backbone(model: torch.nn.Module) -> None:
    """Freeze everything except the long-range dispersion module."""
    n_frozen = 0
    n_head = 0
    for name, param in model.named_parameters():
        if name.startswith("dispersion."):
            param.requires_grad_(True)
            n_head += 1
        else:
            param.requires_grad_(False)
            n_frozen += 1
    print(f"[train_graphene_dispersion] frozen {n_frozen} backbone params, "
          f"{n_head} dispersion params trainable")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=["sr", "c6", "mbd", "mbd-aniso", "fixed-c6"],
                        required=True)
    parser.add_argument("--protocol", choices=["joint", "module"], default="joint")
    parser.add_argument("--backbone-checkpoint", type=str, default=None,
                        help="Short-range checkpoint for warm start / module freeze.")
    parser.add_argument("--pairwise-c6-init", type=float, default=None,
                        help="fixed-c6: constant C6 value (e.g. 10000).")
    parser.add_argument("--pairwise-r0-init", type=float, default=None,
                        help="fixed-c6: constant per-atom R0 in Angstrom (e.g. 4.0).")
    pilot_args, remaining = parser.parse_known_args(argv)

    mode = pilot_args.mode
    protocol = pilot_args.protocol

    long_range_args: list[str] = []
    if mode in ("c6", "fixed-c6"):
        long_range_args = ["--long-range-dispersion-mode", "pairwise-c6",
                           "--dispersion-cutoff", "8.0"]
    elif mode in ("mbd", "mbd-aniso"):
        long_range_args = ["--long-range-dispersion-mode", "mbd-slq",
                           "--dispersion-cutoff", "8.0",
                           "--mbd-operator-backend", "edge_sparse",
                           "--dispersion-slq-num-probes", "8",
                           "--dispersion-slq-lanczos-steps", "16"]
        if mode == "mbd-aniso":
            long_range_args.append("--mbd-anisotropic")

    original_builder = base.build_model_from_args

    def build_model(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        if mode == "fixed-c6":
            if pilot_args.pairwise_c6_init is None or pilot_args.pairwise_r0_init is None:
                raise ValueError("fixed-c6 requires --pairwise-c6-init and --pairwise-r0-init")
            wrapper = getattr(model, "dispersion", None)
            if wrapper is None or wrapper.mode != "pairwise-c6":
                raise ValueError("fixed-c6 requires pairwise-c6 mode")
            term = wrapper.term
            set_constant_head(term.c6_head, pilot_args.pairwise_c6_init)
            raw_r0 = pilot_args.pairwise_r0_init - float(term.r0_floor)
            set_constant_head(term.r0_head, max(raw_r0, 1.0e-12))
            with torch.no_grad():
                term.s6.fill_(1.0)
            for parameter in term.parameters():
                parameter.requires_grad_(False)
        elif protocol == "module":
            freeze_backbone(model)
        return model

    base.build_model_from_args = build_model

    if pilot_args.backbone_checkpoint:
        remaining += ["--resume-checkpoint", pilot_args.backbone_checkpoint, "--finetune"]
    remaining += long_range_args
    base.main(remaining)


if __name__ == "__main__":
    main()
