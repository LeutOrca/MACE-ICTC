"""Loss and conservative-force checks for energy-component-only supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def per_atom_component_energy_loss(
    predicted_energy_eV: torch.Tensor,
    target_energy_eV: torch.Tensor,
    num_atoms: torch.Tensor,
    *,
    loss_type: str = "smooth_l1",
    beta: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compare total component energies after normalization by structure size."""
    predicted = predicted_energy_eV.reshape(-1)
    target = target_energy_eV.to(device=predicted.device, dtype=predicted.dtype).reshape(-1)
    counts = num_atoms.to(device=predicted.device, dtype=predicted.dtype).reshape(-1)
    if predicted.shape != target.shape or predicted.shape != counts.shape:
        raise ValueError("predicted energy, target energy, and num_atoms must have equal length")
    if not torch.all(counts > 0):
        raise ValueError("num_atoms must be strictly positive")

    predicted_per_atom = predicted / counts
    target_per_atom = target / counts
    normalized_loss_type = str(loss_type).lower()
    if normalized_loss_type == "mse":
        loss = F.mse_loss(predicted_per_atom, target_per_atom)
    elif normalized_loss_type == "smooth_l1":
        if beta <= 0.0:
            raise ValueError("beta must be positive for smooth_l1 loss")
        loss = F.smooth_l1_loss(predicted_per_atom, target_per_atom, beta=float(beta))
    else:
        raise ValueError("loss_type must be 'smooth_l1' or 'mse'")
    return {
        "loss": loss,
        "predicted_energy_eV_per_atom": predicted_per_atom,
        "target_energy_eV_per_atom": target_per_atom,
    }


def conservative_forces_from_energy(
    total_energy_eV: torch.Tensor,
    positions_A: torch.Tensor,
    *,
    create_graph: bool = False,
) -> torch.Tensor:
    """Return ``-dE/dR``; this is a model-derived quantity, never a label."""
    if not positions_A.requires_grad:
        raise ValueError("positions_A must require gradients")
    gradient = torch.autograd.grad(
        total_energy_eV.sum(),
        positions_A,
        create_graph=create_graph,
        retain_graph=create_graph,
    )[0]
    return -gradient


def finite_difference_force_check(
    energy_fn,
    positions_A: torch.Tensor,
    *,
    analytic_forces: torch.Tensor | None = None,
    step_A: float = 1.0e-5,
    atol_eV_per_A: float = 1.0e-6,
) -> dict[str, object]:
    """Check conservative forces against central differences of the same energy."""
    if step_A <= 0.0 or atol_eV_per_A < 0.0:
        raise ValueError("finite-difference step must be positive and tolerance non-negative")
    base = positions_A.detach().clone()
    if analytic_forces is None:
        differentiable = base.clone().requires_grad_(True)
        analytic = conservative_forces_from_energy(energy_fn(differentiable), differentiable)
    else:
        analytic = analytic_forces.detach().to(device=base.device, dtype=base.dtype)
    if analytic.shape != base.shape:
        raise ValueError("analytic_forces shape must match positions_A")

    numerical = torch.empty_like(base)
    flat = base.reshape(-1)
    numerical_flat = numerical.reshape(-1)
    with torch.no_grad():
        for index in range(flat.numel()):
            plus = flat.clone()
            minus = flat.clone()
            plus[index] += step_A
            minus[index] -= step_A
            energy_plus = torch.as_tensor(energy_fn(plus.reshape_as(base))).sum()
            energy_minus = torch.as_tensor(energy_fn(minus.reshape_as(base))).sum()
            numerical_flat[index] = -(energy_plus - energy_minus) / (2.0 * step_A)
    error = (analytic - numerical).abs()
    maximum = float(error.max().item()) if error.numel() else 0.0
    return {
        "pass": maximum <= float(atol_eV_per_A),
        "max_abs_error_eV_per_A": maximum,
        "step_A": float(step_A),
        "atol_eV_per_A": float(atol_eV_per_A),
        "analytic_forces_eV_per_A": analytic,
        "finite_difference_forces_eV_per_A": numerical,
    }
