from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
import torch

from mace_ictc.evaluation.complex_electrostatics import (
    charge_conservation_metrics,
    force_metrics,
    response_metrics,
)
from scripts import complex_electrostatics_gate
from scripts import evaluate_complex_electrostatics_pilot as pilot_evaluator


def test_force_metrics_aggregate_components_and_graph_response() -> None:
    predicted = np.asarray(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        dtype=np.float64,
    )
    reference = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    graph_index = np.asarray([0, 0, 1], dtype=np.int64)

    metrics = force_metrics(predicted, reference, graph_index)

    np.testing.assert_allclose(metrics["rmse"], np.sqrt(6.0 / 9.0))
    np.testing.assert_allclose(metrics["mae"], 4.0 / 9.0)
    assert metrics["graphs"] == 2
    assert 0.0 < metrics["response_cosine"] < 1.0
    assert metrics["response_ratio"] > 1.0


def test_response_metrics_are_finite_for_nonzero_reference() -> None:
    predicted = np.asarray([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    reference = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    metrics = response_metrics(predicted, reference)

    np.testing.assert_allclose(metrics["cosine"], 1.0)
    np.testing.assert_allclose(metrics["ratio"], 2.0)
    np.testing.assert_allclose(metrics["rmse"], np.sqrt(2.0 / 6.0))


def test_charge_conservation_reports_per_graph_residual() -> None:
    source = np.asarray([[0.4], [0.6], [-1.5], [-0.5]], dtype=np.float64)
    graph_index = np.asarray([0, 0, 1, 1], dtype=np.int64)
    total_charge = np.asarray([1.0, -2.0], dtype=np.float64)

    metrics = charge_conservation_metrics(source, graph_index, total_charge)

    assert metrics["passed"] is True
    assert metrics["graphs"] == 2
    assert metrics["max_abs_residual"] == 0.0


def test_charge_conservation_rejects_a_graph_with_wrong_sum() -> None:
    source = np.asarray([[0.4], [0.5], [-1.5], [-0.5]], dtype=np.float64)
    graph_index = np.asarray([0, 0, 1, 1], dtype=np.int64)
    total_charge = np.asarray([1.0, -2.0], dtype=np.float64)

    metrics = charge_conservation_metrics(source, graph_index, total_charge)

    assert metrics["passed"] is False
    np.testing.assert_allclose(metrics["max_abs_residual"], 0.1)


def test_force_metrics_report_incomplete_response_coverage() -> None:
    predicted = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    reference = predicted.copy()
    graph_index = np.asarray([0, 1], dtype=np.int64)

    metrics = force_metrics(predicted, reference, graph_index)

    assert metrics["response_complete"] is False
    assert metrics["response_cosine_defined_graphs"] == 1
    assert metrics["graphs"] == 2


def test_pilot_gate_rejects_incomplete_response_coverage() -> None:
    metrics = {
        "SR-4": {
            "ood_force_rmse": 1.0,
            "id_force_rmse": 1.0,
            "response_cosine": 1.0,
            "response_ratio": 1.0,
            "response_metrics_complete": True,
            "charge_conservation": True,
            "stable": True,
        },
        "candidate": {
            "ood_force_rmse": 0.8,
            "id_force_rmse": 1.0,
            "response_cosine": 1.0,
            "response_ratio": 1.0,
            "response_metrics_complete": False,
            "charge_conservation": True,
            "stable": True,
        },
    }

    result = complex_electrostatics_gate.evaluate(metrics, "pilot")

    assert result["passed"] is False
    assert result["checks"]["response_metrics_complete"] is False


class _LatentKernel(torch.nn.Module):
    def forward(self, pos, batch, cell, source):
        return source


class _MultipoleKernel(torch.nn.Module):
    def multipole_energy(self, pos, batch, monopole, dipole, quadrupole):
        return monopole


class _LongRange(torch.nn.Module):
    def __init__(self, kernel: torch.nn.Module):
        super().__init__()
        self.kernel = kernel
        self.source_kind = "physical_charge"


class _CaptureModel(torch.nn.Module):
    def __init__(self, kernel: torch.nn.Module, *, multipole: bool):
        super().__init__()
        self.long_range_module = _LongRange(kernel)
        self.multipole_readout = torch.nn.Identity() if multipole else None


def test_charge_capture_observes_source_consumed_by_latent_kernel() -> None:
    model = _CaptureModel(_LatentKernel(), multipole=False)
    capture = pilot_evaluator.ChargeSourceCapture(model)
    source = torch.tensor([[0.25], [-0.25]])
    try:
        capture.reset()
        model.long_range_module.kernel(
            torch.zeros(2, 3),
            torch.zeros(2, dtype=torch.long),
            torch.eye(3).unsqueeze(0),
            source,
        )
        captured = capture.consume()
    finally:
        capture.close()

    torch.testing.assert_close(captured, source)


def test_charge_capture_observes_source_consumed_by_multipole_kernel() -> None:
    model = _CaptureModel(_MultipoleKernel(), multipole=True)
    capture = pilot_evaluator.ChargeSourceCapture(model)
    source = torch.tensor([[0.4], [0.6]])
    try:
        capture.reset()
        model.long_range_module.kernel.multipole_energy(
            torch.zeros(2, 3),
            torch.zeros(2, dtype=torch.long),
            source,
            None,
            None,
        )
        captured = capture.consume()
    finally:
        capture.close()

    torch.testing.assert_close(captured, source)


def test_required_charge_capture_rejects_missing_source() -> None:
    model = _CaptureModel(_LatentKernel(), multipole=False)
    capture = pilot_evaluator.ChargeSourceCapture(model)
    try:
        capture.reset()
        with pytest.raises(RuntimeError, match="did not capture"):
            capture.consume()
    finally:
        capture.close()


def _fake_model_summary() -> dict:
    split = {
        "samples": 1,
        "graphs": 1,
        "force_components": 3,
        "rmse": 0.5,
        "mae": 0.4,
        "response_cosine": 1.0,
        "response_ratio": 1.0,
        "response_complete": True,
        "response_cosine_defined_graphs": 1,
        "response_ratio_defined_graphs": 1,
        "energy_rmse": 0.1,
        "energy_mae": 0.1,
        "energy_rmse_per_atom": 0.1,
        "energy_mae_per_atom": 0.1,
    }
    return {
        "checkpoint": "unused",
        "epoch": 0,
        "global_step": 0,
        "dtype": "float32",
        "splits": {"val": dict(split), "test": dict(split)},
        "id_force_rmse": 0.5,
        "ood_force_rmse": 0.5,
        "response_cosine": 1.0,
        "response_ratio": 1.0,
        "response_metrics_complete": True,
        "charge_conservation": {"passed": True, "finite": True},
        "stable": True,
        "finite": True,
    }


def test_capped_evaluation_does_not_write_formal_gate(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("val", "test"):
        (data_dir / f"processed_{split}.h5").touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "contains_explicit_water": False,
                "theory_id": "psi4-test",
                "processed_data_dir": str(data_dir),
            }
        )
    )
    checkpoints = []
    for name in ("SR-4", "ES-q"):
        path = tmp_path / f"{name}.pth"
        path.touch()
        checkpoints.append((name, path))
    monkeypatch.setattr(
        pilot_evaluator,
        "evaluate_model",
        lambda *_args, **_kwargs: _fake_model_summary(),
    )
    output_dir = tmp_path / "output"
    args = argparse.Namespace(
        manifest=manifest,
        checkpoint=checkpoints,
        output_dir=output_dir,
        device=torch.device("cpu"),
        batch_size=8,
        max_samples=1,
        charge_tolerance=1.0e-5,
    )

    summary = pilot_evaluator.run(args)

    assert summary["formal_gate"] is False
    assert summary["pilot_gates"] == {}
    assert summary["all_gate_results_written"] is False
    assert not list(output_dir.glob("gate_*.json"))


def test_capped_dataset_supports_nonmultiple_final_batch() -> None:
    dataset = pilot_evaluator._capped_dataset(list(range(20)), max_samples=10)
    batches = list(torch.utils.data.DataLoader(dataset, batch_size=8))

    assert [batch.shape[0] for batch in batches] == [8, 2]
