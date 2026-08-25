#!/usr/bin/env python3
"""Warm-start a backbone with a fixed, calibrated long-range prior."""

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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pairwise-c6-init", type=float, required=True)
    parser.add_argument("--pairwise-r0-init", type=float, required=True)
    pilot_args, remaining = parser.parse_known_args(argv)
    original_builder = base.build_model_from_args

    def build_fixed_model(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        wrapper = getattr(model, "dispersion", None)
        if wrapper is None or wrapper.mode != "pairwise-c6":
            raise ValueError("Fixed C6 pilot requires pairwise-c6 mode")
        term = wrapper.term
        set_constant_head(term.c6_head, pilot_args.pairwise_c6_init)
        raw_r0 = pilot_args.pairwise_r0_init - float(term.r0_floor)
        set_constant_head(term.r0_head, max(raw_r0, 1.0e-12))
        with torch.no_grad():
            term.s6.fill_(1.0)
        for parameter in term.parameters():
            parameter.requires_grad_(False)
        return model

    base.build_model_from_args = build_fixed_model
    base.main(remaining)


if __name__ == "__main__":
    main()
