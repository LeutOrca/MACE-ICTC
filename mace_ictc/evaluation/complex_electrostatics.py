"""Small, deterministic metric helpers for the complex-electrostatics gate.

The pilot gate uses force labels from the manifest's ID/OOD splits.  The response
metrics therefore compare predicted and reference force vectors per graph, rather
than silently substituting a training or validation loss for a response test.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _as_force_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
    return array


def _as_graph_index(values: Any, count: int) -> np.ndarray:
    graph_index = np.asarray(values, dtype=np.int64).reshape(-1)
    if graph_index.shape[0] != count:
        raise ValueError(
            f"graph_index length {graph_index.shape[0]} does not match force count {count}"
        )
    if graph_index.size == 0 or np.any(graph_index < 0):
        raise ValueError("graph_index must contain at least one non-negative graph id")
    return graph_index


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    denominator = first_norm * second_norm
    if denominator <= 1.0e-20:
        return math.nan
    return float(np.dot(first.reshape(-1), second.reshape(-1)) / denominator)


def response_metrics(predicted: Any, reference: Any) -> dict[str, float]:
    """Return force-response error, cosine, and norm ratio for one graph."""
    predicted_array = _as_force_array(predicted, "predicted")
    reference_array = _as_force_array(reference, "reference")
    if predicted_array.shape != reference_array.shape:
        raise ValueError(
            f"predicted and reference shapes differ: {predicted_array.shape} != {reference_array.shape}"
        )
    difference = predicted_array - reference_array
    reference_norm = float(np.linalg.norm(reference_array))
    predicted_norm = float(np.linalg.norm(predicted_array))
    return {
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "mae": float(np.mean(np.abs(difference))),
        "cosine": _cosine(predicted_array, reference_array),
        "ratio": float(predicted_norm / reference_norm)
        if reference_norm > 1.0e-20
        else math.nan,
        "predicted_norm": predicted_norm,
        "reference_norm": reference_norm,
    }


def force_metrics(predicted: Any, reference: Any, graph_index: Any) -> dict[str, float | int]:
    """Aggregate force RMSE/MAE and per-graph response metrics."""
    predicted_array = _as_force_array(predicted, "predicted")
    reference_array = _as_force_array(reference, "reference")
    if predicted_array.shape != reference_array.shape:
        raise ValueError(
            f"predicted and reference shapes differ: {predicted_array.shape} != {reference_array.shape}"
        )
    graph_ids = _as_graph_index(graph_index, predicted_array.shape[0])
    graph_metrics = []
    for graph_id in np.unique(graph_ids):
        selection = graph_ids == graph_id
        graph_metrics.append(response_metrics(predicted_array[selection], reference_array[selection]))
    cosine_values = [row["cosine"] for row in graph_metrics if math.isfinite(row["cosine"])]
    ratio_values = [row["ratio"] for row in graph_metrics if math.isfinite(row["ratio"])]
    response_complete = (
        len(cosine_values) == len(graph_metrics)
        and len(ratio_values) == len(graph_metrics)
    )
    difference = predicted_array - reference_array
    return {
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "mae": float(np.mean(np.abs(difference))),
        "response_cosine": float(np.mean(cosine_values)) if cosine_values else math.nan,
        "response_ratio": float(np.mean(ratio_values)) if ratio_values else math.nan,
        "graphs": int(len(graph_metrics)),
        "force_components": int(predicted_array.size),
        "response_cosine_defined_graphs": int(len(cosine_values)),
        "response_ratio_defined_graphs": int(len(ratio_values)),
        "response_complete": bool(response_complete),
    }


def charge_conservation_metrics(
    source: Any,
    graph_index: Any,
    total_charge: Any,
    *,
    tolerance: float = 1.0e-5,
) -> dict[str, Any]:
    """Check that the physical source channel sums to each requested graph charge."""
    source_array = np.asarray(source, dtype=np.float64)
    if source_array.ndim == 1:
        source_array = source_array[:, None]
    if source_array.ndim != 2 or source_array.shape[1] < 1:
        raise ValueError(f"source must have shape (N, C>=1), got {source_array.shape}")
    graph_ids = _as_graph_index(graph_index, source_array.shape[0])
    target = np.asarray(total_charge, dtype=np.float64).reshape(-1)
    num_graphs = int(graph_ids.max()) + 1
    if target.shape[0] != num_graphs:
        raise ValueError(
            f"total_charge length {target.shape[0]} does not match graph count {num_graphs}"
        )
    sums = np.zeros(num_graphs, dtype=np.float64)
    np.add.at(sums, graph_ids, source_array[:, 0])
    residual = sums - target
    finite = bool(np.isfinite(source_array).all() and np.isfinite(target).all())
    max_abs_residual = float(np.max(np.abs(residual))) if residual.size else math.nan
    return {
        "passed": bool(finite and math.isfinite(max_abs_residual) and max_abs_residual <= tolerance),
        "graphs": num_graphs,
        "max_abs_residual": max_abs_residual,
        "tolerance": float(tolerance),
        "source_sums": sums.tolist(),
        "target_charges": target.tolist(),
        "finite": finite,
    }
