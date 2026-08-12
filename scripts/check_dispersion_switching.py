#!/usr/bin/env python3
"""Dependency-free numerical checks for the pairwise C2 cutoff switch."""

from __future__ import annotations

import json

import torch

from mace_ictc.models.dispersion import PairwiseDispersion, smooth_cutoff_switch


def main() -> None:
    dtype = torch.float64
    distances = torch.tensor([8.0, 10.0, 11.0, 12.0, 13.0], dtype=dtype)
    weights = smooth_cutoff_switch(distances, 10.0, 12.0)
    expected = torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0], dtype=dtype)
    assert torch.allclose(weights, expected, atol=1.0e-14, rtol=0.0)

    endpoint_derivatives = {}
    for endpoint in (10.0, 12.0):
        radius = torch.tensor(endpoint, dtype=dtype, requires_grad=True)
        value = smooth_cutoff_switch(radius, 10.0, 12.0)
        first = torch.autograd.grad(value, radius, create_graph=True)[0]
        second = torch.autograd.grad(first, radius)[0]
        endpoint_derivatives[str(endpoint)] = {
            "value": float(value),
            "first": float(first),
            "second": float(second),
        }
        assert abs(float(first)) < 1.0e-14
        assert abs(float(second)) < 1.0e-14

    torch.manual_seed(17)
    term = PairwiseDispersion(feature_dim=6).to(dtype)
    feats = torch.randn(2, 6, dtype=dtype)
    src = torch.tensor([0, 1], dtype=torch.long)
    dst = torch.tensor([1, 0], dtype=torch.long)
    lengths = torch.tensor([11.0, 11.0], dtype=dtype)
    legacy = term(feats, src, dst, lengths)
    disabled = term(feats, src, dst, lengths, 0.0, 12.0)
    midpoint = term(feats, src, dst, lengths, 10.0, 12.0)
    assert torch.equal(legacy, disabled)
    assert torch.allclose(midpoint, 0.5 * legacy, atol=1.0e-14, rtol=1.0e-14)

    cutoff_lengths = torch.tensor([12.0, 12.0], dtype=dtype, requires_grad=True)
    cutoff_energy = term(feats, src, dst, cutoff_lengths, 10.0, 12.0).sum()
    cutoff_grad = torch.autograd.grad(cutoff_energy, cutoff_lengths)[0]
    assert abs(float(cutoff_energy)) < 1.0e-14
    assert cutoff_grad.abs().max().item() < 1.0e-14

    print(json.dumps({
        "pass": True,
        "weights": weights.tolist(),
        "endpoint_derivatives": endpoint_derivatives,
        "legacy_exact_when_disabled": bool(torch.equal(legacy, disabled)),
        "cutoff_energy": float(cutoff_energy),
        "cutoff_max_abs_radial_gradient": float(cutoff_grad.abs().max()),
    }, indent=2))


if __name__ == "__main__":
    main()
