"""Metrics for matched electrostatic-head on/off evaluations."""

from __future__ import annotations

import math

import numpy as np


def _array(value, *, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains non-finite values")
    return out


def _errors(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    difference = prediction - reference
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
    }


def _stats(values: np.ndarray) -> dict[str, float | int]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        raise ValueError("cannot summarize an empty array")
    return {
        "count": int(flat.size),
        "min": float(flat.min()),
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
        "max": float(flat.max()),
        "mean_abs": float(np.mean(np.abs(flat))),
        "rms": float(np.sqrt(np.mean(np.square(flat)))),
    }


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-30:
        return 0.0
    return float(np.dot(first.reshape(-1), second.reshape(-1)) / denominator)


def decode_reciprocal_source(
    packed,
    *,
    source_channels: int,
    max_multipole_l: int,
) -> dict[str, np.ndarray]:
    """Decode the model's channel-major ``[q | mu | Q]`` export layout."""
    packed = _array(packed, name="packed reciprocal source")
    if packed.ndim != 2:
        raise ValueError("packed reciprocal source must have shape [num_atoms, width]")
    channels = int(source_channels)
    order = int(max_multipole_l)
    if channels < 1 or order not in (0, 1, 2):
        raise ValueError("source_channels must be positive and max_multipole_l must be 0, 1, or 2")
    expected_width = channels * (1 + (3 if order >= 1 else 0) + (9 if order >= 2 else 0))
    if packed.shape[1] != expected_width:
        raise ValueError(
            f"packed reciprocal source width is {packed.shape[1]}, expected {expected_width}"
        )
    offset = channels
    result = {"monopole": packed[:, :offset]}
    if order >= 1:
        result["dipole"] = packed[:, offset : offset + 3 * channels].reshape(-1, channels, 3)
        offset += 3 * channels
    if order >= 2:
        result["quadrupole"] = packed[:, offset:].reshape(-1, channels, 3, 3)
    return result


def summarize_electrostatic_response(
    *,
    reference_energy,
    reference_force,
    total_energy,
    total_force,
    backbone_energy,
    backbone_force,
    atom_counts,
) -> dict:
    """Summarize predictions with the head enabled and disabled on identical inputs."""
    reference_energy = _array(reference_energy, name="reference_energy").reshape(-1)
    total_energy = _array(total_energy, name="total_energy").reshape(-1)
    backbone_energy = _array(backbone_energy, name="backbone_energy").reshape(-1)
    atom_counts = _array(atom_counts, name="atom_counts").reshape(-1)
    reference_force = _array(reference_force, name="reference_force")
    total_force = _array(total_force, name="total_force")
    backbone_force = _array(backbone_force, name="backbone_force")
    if not (
        reference_energy.shape == total_energy.shape == backbone_energy.shape == atom_counts.shape
    ):
        raise ValueError("energy arrays and atom_counts must have identical one-dimensional shapes")
    if not (reference_force.shape == total_force.shape == backbone_force.shape):
        raise ValueError("force arrays must have identical shapes")
    if np.any(atom_counts <= 0.0):
        raise ValueError("atom_counts must be positive")

    total_energy_per_atom = (total_energy - reference_energy) / atom_counts
    backbone_energy_per_atom = (backbone_energy - reference_energy) / atom_counts
    long_range_energy_per_atom = (total_energy - backbone_energy) / atom_counts
    total_force_error = _errors(total_force, reference_force)
    backbone_force_error = _errors(backbone_force, reference_force)
    total_energy_error = _errors(total_energy_per_atom, np.zeros_like(total_energy_per_atom))
    backbone_energy_error = _errors(backbone_energy_per_atom, np.zeros_like(backbone_energy_per_atom))
    long_range_force = total_force - backbone_force
    backbone_residual = reference_force - backbone_force
    reference_norm = max(float(np.linalg.norm(reference_force)), 1.0e-30)
    total_norm = max(float(np.linalg.norm(total_force)), 1.0e-30)
    long_range_norm = float(np.linalg.norm(long_range_force))
    summary = {
        "with_long_range": {
            "force_mae": total_force_error["mae"],
            "force_rmse": total_force_error["rmse"],
            "energy_mae_per_atom": total_energy_error["mae"],
            "energy_rmse_per_atom": total_energy_error["rmse"],
        },
        "backbone_only": {
            "force_mae": backbone_force_error["mae"],
            "force_rmse": backbone_force_error["rmse"],
            "energy_mae_per_atom": backbone_energy_error["mae"],
            "energy_rmse_per_atom": backbone_energy_error["rmse"],
        },
        "long_range": {
            "energy_per_atom": _stats(long_range_energy_per_atom),
            "force_rms": float(np.sqrt(np.mean(np.square(long_range_force)))),
            "force_norm": long_range_norm,
            "force_norm_over_reference": long_range_norm / reference_norm,
            "force_norm_over_total": long_range_norm / total_norm,
            "cosine_with_backbone_residual": _cosine(long_range_force, backbone_residual),
        },
        "ablation_delta": {
            "force_mae_backbone_minus_total": backbone_force_error["mae"] - total_force_error["mae"],
            "force_rmse_backbone_minus_total": backbone_force_error["rmse"] - total_force_error["rmse"],
            "energy_mae_per_atom_backbone_minus_total": backbone_energy_error["mae"] - total_energy_error["mae"],
            "energy_rmse_per_atom_backbone_minus_total": backbone_energy_error["rmse"] - total_energy_error["rmse"],
        },
    }
    summary["finite"] = all(
        math.isfinite(float(value))
        for section in summary.values()
        for value in (
            section.values() if isinstance(section, dict) else (section,)
        )
        if not isinstance(value, dict)
    ) and all(math.isfinite(float(value)) for value in summary["long_range"]["energy_per_atom"].values())
    return summary


def summarize_electrostatic_sources(
    *,
    monopole,
    batch,
    total_charge,
    dipole=None,
    quadrupole=None,
    multipole_gate: float | None = None,
) -> dict:
    """Summarize learned sources and verify graph-wise charge conservation."""
    monopole = _array(monopole, name="monopole").reshape(-1)
    batch = np.asarray(batch, dtype=np.int64).reshape(-1)
    total_charge = _array(total_charge, name="total_charge").reshape(-1)
    if batch.shape != monopole.shape:
        raise ValueError("batch must contain one graph index per monopole")
    if batch.size and (batch.min() < 0 or batch.max() >= total_charge.size):
        raise ValueError("batch contains a graph index outside total_charge")
    graph_charge = np.zeros(total_charge.size, dtype=np.float64)
    np.add.at(graph_charge, batch, monopole)
    summary = {
        "monopole": _stats(monopole),
        "charge_residual": _stats(graph_charge - total_charge),
    }
    summary["charge_residual"]["max_abs"] = float(np.max(np.abs(graph_charge - total_charge)))
    if dipole is not None:
        dipole = _array(dipole, name="dipole")
        if dipole.shape != (monopole.size, 3):
            raise ValueError("dipole must have shape [num_atoms, 3]")
        summary["dipole_norm"] = _stats(np.linalg.norm(dipole, axis=1))
    if quadrupole is not None:
        quadrupole = _array(quadrupole, name="quadrupole")
        if quadrupole.shape != (monopole.size, 3, 3):
            raise ValueError("quadrupole must have shape [num_atoms, 3, 3]")
        summary["quadrupole_frobenius_norm"] = _stats(
            np.linalg.norm(quadrupole, axis=(1, 2))
        )
    if multipole_gate is not None:
        summary["multipole_gate"] = float(multipole_gate)
    summary["finite"] = all(
        np.isfinite(float(value))
        for key, section in summary.items()
        for value in (
            section.values() if isinstance(section, dict) else (section,)
        )
        if key != "finite"
    )
    return summary
