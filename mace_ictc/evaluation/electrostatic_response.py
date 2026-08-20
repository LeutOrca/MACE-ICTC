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


def _force_comparison(
    reference_force: np.ndarray,
    total_force: np.ndarray,
    baseline_force: np.ndarray,
) -> dict:
    total_error = _errors(total_force, reference_force)
    baseline_error = _errors(baseline_force, reference_force)
    contribution = total_force - baseline_force
    baseline_residual = reference_force - baseline_force
    reference_norm = max(float(np.linalg.norm(reference_force)), 1.0e-30)
    total_norm = max(float(np.linalg.norm(total_force)), 1.0e-30)
    contribution_norm = float(np.linalg.norm(contribution))
    return {
        "with_long_range": {
            "force_mae": total_error["mae"],
            "force_rmse": total_error["rmse"],
        },
        "backbone_only": {
            "force_mae": baseline_error["mae"],
            "force_rmse": baseline_error["rmse"],
        },
        "long_range": {
            "force_rms": float(np.sqrt(np.mean(np.square(contribution)))),
            "force_norm": contribution_norm,
            "force_norm_over_reference": contribution_norm / reference_norm,
            "force_norm_over_total": contribution_norm / total_norm,
            "cosine_with_backbone_residual": _cosine(contribution, baseline_residual),
        },
        "ablation_delta": {
            "force_mae_backbone_minus_total": baseline_error["mae"] - total_error["mae"],
            "force_rmse_backbone_minus_total": baseline_error["rmse"] - total_error["rmse"],
        },
    }


def _rank_force_comparison(
    reference_force: np.ndarray,
    full_force: np.ndarray,
    lower_order_force: np.ndarray,
) -> dict:
    full_error = _errors(full_force, reference_force)
    lower_error = _errors(lower_order_force, reference_force)
    incremental_force = full_force - lower_order_force
    return {
        "with_highest_rank": {
            "force_mae": full_error["mae"],
            "force_rmse": full_error["rmse"],
        },
        "without_highest_rank": {
            "force_mae": lower_error["mae"],
            "force_rmse": lower_error["rmse"],
        },
        "incremental": {
            "force_rms": float(np.sqrt(np.mean(np.square(incremental_force)))),
            "force_norm": float(np.linalg.norm(incremental_force)),
            "cosine_with_lower_order_residual": _cosine(
                incremental_force, reference_force - lower_order_force
            ),
        },
        "ablation_delta": {
            "force_mae_without_minus_with": lower_error["mae"] - full_error["mae"],
            "force_rmse_without_minus_with": lower_error["rmse"] - full_error["rmse"],
        },
    }


def _all_finite(value) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (float, int, np.number)):
        return math.isfinite(float(value))
    return True


def bootstrap_group_mean(
    values,
    group_ids,
    *,
    seed: int = 0,
    n_resamples: int = 2000,
) -> dict:
    """Estimate a mean and 95% interval by resampling whole environment groups."""
    values = _array(values, name="bootstrap values").reshape(-1)
    groups = np.asarray(group_ids).reshape(-1)
    if values.size == 0:
        raise ValueError("bootstrap values cannot be empty")
    if groups.size != values.size:
        raise ValueError("group_ids must have one entry per bootstrap value")
    if int(n_resamples) < 1:
        raise ValueError("n_resamples must be positive")

    unique_groups, inverse = np.unique(groups.astype(str), return_inverse=True)
    group_count = int(unique_groups.size)
    group_sums = np.bincount(inverse, weights=values, minlength=group_count)
    group_sizes = np.bincount(inverse, minlength=group_count)
    estimate = float(np.mean(values))
    identifiable = group_count > 1
    if identifiable:
        rng = np.random.default_rng(int(seed))
        sampled_means = np.empty(int(n_resamples), dtype=np.float64)
        for index in range(int(n_resamples)):
            sampled = rng.integers(0, group_count, size=group_count)
            sampled_means[index] = float(
                group_sums[sampled].sum() / group_sizes[sampled].sum()
            )
        ci_low, ci_high = np.quantile(sampled_means, [0.025, 0.975])
    else:
        ci_low = ci_high = estimate

    return {
        "samples": int(values.size),
        "groups": group_count,
        "estimate": estimate,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "seed": int(seed),
        "n_resamples": int(n_resamples),
        "interval_identifiable": identifiable,
        "positive_detected": bool(identifiable and ci_low > 0.0),
        "negative_detected": bool(identifiable and ci_high < 0.0),
    }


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
    force_mask=None,
    rank_ablated_energy=None,
    rank_ablated_force=None,
    rank_ablation_l: int | None = None,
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

    all_reference_force = reference_force
    all_total_force = total_force
    all_backbone_force = backbone_force
    if force_mask is None:
        mask = np.ones(reference_force.shape[0], dtype=bool)
    else:
        mask = np.asarray(force_mask, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != reference_force.shape[0]:
            raise ValueError("force_mask must have shape [num_atoms]")
        if not mask.any():
            raise ValueError("force_mask selects no atoms")
    reference_force = reference_force[mask]
    total_force = total_force[mask]
    backbone_force = backbone_force[mask]

    total_energy_per_atom = (total_energy - reference_energy) / atom_counts
    backbone_energy_per_atom = (backbone_energy - reference_energy) / atom_counts
    long_range_energy_per_atom = (total_energy - backbone_energy) / atom_counts
    total_energy_error = _errors(total_energy_per_atom, np.zeros_like(total_energy_per_atom))
    backbone_energy_error = _errors(backbone_energy_per_atom, np.zeros_like(backbone_energy_per_atom))
    summary = _force_comparison(reference_force, total_force, backbone_force)
    summary["with_long_range"].update(
        {
            "energy_mae_per_atom": total_energy_error["mae"],
            "energy_rmse_per_atom": total_energy_error["rmse"],
        }
    )
    summary["backbone_only"].update(
        {
            "energy_mae_per_atom": backbone_energy_error["mae"],
            "energy_rmse_per_atom": backbone_energy_error["rmse"],
        }
    )
    summary["long_range"].update(
        {
            "energy_per_atom": _stats(long_range_energy_per_atom),
        }
    )
    summary["ablation_delta"].update(
        {
            "energy_mae_per_atom_backbone_minus_total": backbone_energy_error["mae"] - total_energy_error["mae"],
            "energy_rmse_per_atom_backbone_minus_total": backbone_energy_error["rmse"] - total_energy_error["rmse"],
        }
    )
    summary["force_scope"] = {
        "selected_atoms": int(mask.sum()),
        "all_atoms": int(mask.size),
    }
    if not mask.all():
        summary["all_atom_force_response"] = _force_comparison(
            all_reference_force, all_total_force, all_backbone_force
        )

    rank_values = (rank_ablated_energy, rank_ablated_force, rank_ablation_l)
    if any(value is not None for value in rank_values):
        if any(value is None for value in rank_values):
            raise ValueError("rank ablation requires energy, force, and rank together")
        disabled_l = int(rank_ablation_l)
        if disabled_l not in (1, 2):
            raise ValueError("rank_ablation_l must be 1 or 2")
        lower_energy = _array(rank_ablated_energy, name="rank_ablated_energy").reshape(-1)
        lower_force_all = _array(rank_ablated_force, name="rank_ablated_force")
        if lower_energy.shape != total_energy.shape or lower_force_all.shape != all_total_force.shape:
            raise ValueError("rank-ablated arrays must match total prediction shapes")
        lower_force = lower_force_all[mask]
        full_energy_error = _errors(total_energy_per_atom, np.zeros_like(total_energy_per_atom))
        lower_energy_per_atom = (lower_energy - reference_energy) / atom_counts
        lower_energy_error = _errors(lower_energy_per_atom, np.zeros_like(lower_energy_per_atom))
        incremental_energy_per_atom = (total_energy - lower_energy) / atom_counts
        rank_summary = _rank_force_comparison(reference_force, total_force, lower_force)
        rank_summary.update({
            "disabled_l": disabled_l,
            "retained_orders": "q" if disabled_l == 1 else "q+mu",
        })
        rank_summary["with_highest_rank"].update(
            {
                "energy_mae_per_atom": full_energy_error["mae"],
                "energy_rmse_per_atom": full_energy_error["rmse"],
            }
        )
        rank_summary["without_highest_rank"].update(
            {
                "energy_mae_per_atom": lower_energy_error["mae"],
                "energy_rmse_per_atom": lower_energy_error["rmse"],
            }
        )
        rank_summary["incremental"].update(
            {
                "energy_per_atom": _stats(incremental_energy_per_atom),
            }
        )
        rank_summary["ablation_delta"].update(
            {
                "energy_mae_per_atom_without_minus_with": lower_energy_error["mae"] - full_energy_error["mae"],
                "energy_rmse_per_atom_without_minus_with": lower_energy_error["rmse"] - full_energy_error["rmse"],
            }
        )
        if not mask.all():
            rank_summary["all_atom_force_response"] = _rank_force_comparison(
                all_reference_force, all_total_force, lower_force_all
            )
        summary["rank_ablation"] = rank_summary

    summary["finite"] = _all_finite(summary)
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
