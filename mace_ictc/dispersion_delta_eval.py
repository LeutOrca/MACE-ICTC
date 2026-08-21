"""Acceptance gates for MBD-specific paired-delta experiments."""

from __future__ import annotations

import math

import numpy as np

from mace_ictc.dispersion_delta import (
    paired_bootstrap_error_improvement,
    response_statistics,
)


def response_gate(
    metrics: dict[str, float],
    *,
    ratio_range: tuple[float, float] = (0.5, 2.0),
    minimum_cosine: float = 0.8,
    minimum_direction_rate: float = 0.90,
    minimum_spearman: float = 0.80,
) -> dict[str, float | bool | dict[str, bool]]:
    """Apply the normalized response gate without using absolute magnitude."""

    checks = {
        "ratio": ratio_range[0]
        <= float(metrics["response_reference_ratio"])
        <= ratio_range[1],
        "cosine": float(metrics["response_cosine"]) >= minimum_cosine,
        "direction_rate": float(metrics["direction_rate"]) >= minimum_direction_rate,
        "spearman": float(metrics["spearman"]) >= minimum_spearman,
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "ratio_min": float(ratio_range[0]),
        "ratio_max": float(ratio_range[1]),
        "minimum_cosine": float(minimum_cosine),
        "minimum_direction_rate": float(minimum_direction_rate),
        "minimum_spearman": float(minimum_spearman),
    }


def evaluate_response(prediction, reference) -> dict:
    metrics = response_statistics(prediction, reference)
    return {"metrics": metrics, "gate": response_gate(metrics)}


def ordinary_force_gate(
    candidate_force,
    backbone_force,
    reference_force,
    *,
    maximum_relative_degradation: float = 0.02,
) -> dict[str, float | bool]:
    candidate = np.asarray(candidate_force, dtype=float)
    backbone = np.asarray(backbone_force, dtype=float)
    reference = np.asarray(reference_force, dtype=float)
    if candidate.shape != backbone.shape or candidate.shape != reference.shape:
        raise ValueError("candidate, backbone, and reference forces must have the same shape")
    candidate_rmse = float(np.sqrt(np.mean(np.square(candidate - reference))))
    backbone_rmse = float(np.sqrt(np.mean(np.square(backbone - reference))))
    if backbone_rmse <= 1.0e-20:
        relative_degradation = 0.0 if candidate_rmse <= 1.0e-20 else math.inf
    else:
        relative_degradation = candidate_rmse / backbone_rmse - 1.0
    return {
        "candidate_force_rmse": candidate_rmse,
        "backbone_force_rmse": backbone_rmse,
        "relative_degradation": float(relative_degradation),
        "maximum_relative_degradation": float(maximum_relative_degradation),
        "pass": bool(relative_degradation <= maximum_relative_degradation),
    }


def mbd_specificity_gate(
    candidate: dict[str, np.ndarray],
    c6_baseline: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    *,
    required_observables: tuple[str, ...] = (
        "E3",
        "three_body_force",
        "layer_normal_force",
    ),
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Require the MBD-minus-C6 error improvement CI to exclude zero."""

    observables: dict[str, dict] = {}
    for offset, name in enumerate(required_observables):
        if name not in candidate or name not in c6_baseline or name not in reference:
            raise ValueError(f"missing MBD-specific observable {name!r}")
        result = paired_bootstrap_error_improvement(
            candidate[name],
            c6_baseline[name],
            reference[name],
            n_resamples=n_resamples,
            seed=seed + offset,
        )
        result["pass"] = bool(result["ci95_low"] > 0.0)
        observables[name] = result
    return {
        "pass": bool(all(result["pass"] for result in observables.values())),
        "observables": observables,
    }


def anisotropic_upgrade_gate(
    isotropic_direction_errors,
    anisotropic_direction_errors,
    *,
    minimum_median_reduction: float = 0.20,
    minimum_seeds: int = 3,
) -> dict[str, float | int | bool]:
    isotropic = np.asarray(isotropic_direction_errors, dtype=float).reshape(-1)
    anisotropic = np.asarray(anisotropic_direction_errors, dtype=float).reshape(-1)
    if isotropic.shape != anisotropic.shape or isotropic.size == 0:
        raise ValueError("isotropic and anisotropic errors must be matching non-empty seed vectors")
    if np.any(isotropic <= 0.0) or not np.isfinite(isotropic).all() or not np.isfinite(anisotropic).all():
        raise ValueError("direction errors must be finite and isotropic errors must be positive")
    reductions = 1.0 - anisotropic / isotropic
    every_seed_better = bool(np.all(anisotropic < isotropic))
    median_reduction = float(np.median(reductions))
    return {
        "pass": bool(
            isotropic.size >= minimum_seeds
            and every_seed_better
            and median_reduction >= minimum_median_reduction
        ),
        "num_seeds": int(isotropic.size),
        "minimum_seeds": int(minimum_seeds),
        "every_seed_better": every_seed_better,
        "median_error_reduction": median_reduction,
        "minimum_median_reduction": float(minimum_median_reduction),
    }


def numerical_diagnostics_gate(
    diagnostics: dict[str, float | int | bool],
    *,
    maximum_rho_m: float = 1.0,
    minimum_eigenvalue: float = 1.0e-8,
    maximum_slq_relative_error: float = 0.02,
    maximum_force_fd_error: float = 1.0e-4,
    maximum_covariance_error: float = 1.0e-6,
) -> dict:
    """Collect the PD, SLQ, force, and Euclidean-covariance safeguards."""

    checks = {
        "rho_M": float(diagnostics["rho_M"]) < maximum_rho_m,
        "minimum_eigenvalue": float(diagnostics["minimum_eigenvalue"]) > minimum_eigenvalue,
        "pd_guard": int(diagnostics["pd_guard_triggered"]) == 0,
        "slq_convergence": float(diagnostics["slq_relative_error"]) <= maximum_slq_relative_error,
        "finite_difference_force": float(diagnostics["force_fd_max_abs_error"]) <= maximum_force_fd_error,
        "rotation_covariance": float(diagnostics["rotation_covariance_max_abs_error"]) <= maximum_covariance_error,
        "translation_covariance": float(diagnostics["translation_covariance_max_abs_error"]) <= maximum_covariance_error,
    }
    return {"pass": bool(all(checks.values())), "checks": checks}


def size_effect_gate(
    baseline: dict[str, np.ndarray],
    connected: dict[str, np.ndarray],
    *,
    atom_exposure_matched: bool,
    optimizer_updates_matched: bool,
    connected_series_kind: str,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Test normalized size effects while excluding absolute-norm inflation.

    Inputs are seed-level metrics.  ``E3_error`` is already an absolute error;
    ratio and cosine are compared with their ideal value of one.  At least one
    normalized metric must have a paired-bootstrap CI above zero, and the
    exposure/update controls must be matched.
    """

    required = ("response_reference_ratio", "response_cosine", "E3_error")
    improvements: dict[str, dict] = {}
    for offset, name in enumerate(required):
        if name not in baseline or name not in connected:
            raise ValueError(f"size-effect input is missing {name!r}")
        baseline_values = np.asarray(baseline[name], dtype=float).reshape(-1)
        connected_values = np.asarray(connected[name], dtype=float).reshape(-1)
        if baseline_values.shape != connected_values.shape:
            raise ValueError(f"baseline/connected size metrics differ for {name!r}")
        target = np.zeros_like(baseline_values) if name == "E3_error" else np.ones_like(baseline_values)
        result = paired_bootstrap_error_improvement(
            connected_values,
            baseline_values,
            target,
            n_resamples=n_resamples,
            seed=seed + offset,
            minimum_samples=3,
        )
        result["pass"] = bool(result["ci95_low"] > 0.0)
        improvements[name] = result
    controls = {
        "atom_exposure_matched": bool(atom_exposure_matched),
        "optimizer_updates_matched": bool(optimizer_updates_matched),
        "continuous_coupling": connected_series_kind == "continuous-coupled-fixed-gap",
    }
    normalized_improvement = bool(any(result["pass"] for result in improvements.values()))
    return {
        "pass": bool(all(controls.values()) and normalized_improvement),
        "controls": controls,
        "normalized_improvement": normalized_improvement,
        "improvements": improvements,
        "absolute_norm_used_for_gate": False,
    }
