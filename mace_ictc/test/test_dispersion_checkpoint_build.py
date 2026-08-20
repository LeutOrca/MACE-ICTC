from __future__ import annotations

import pytest
import torch

from mace_ictc.models.dispersion import (
    dispersion_deployment_graph_rule,
    dispersion_train_deploy_graph_compatibility,
    dispersion_training_graph_rule,
)
from mace_ictc.utils.checkpoint_metadata import (
    build_dispersion_model_hyperparameters,
    load_checkpoint_model_state,
    resolve_checkpoint_build_architecture,
    resolve_checkpoint_model_statistics,
)


def _state_dict(*, interactions: int, channels: int) -> dict[str, torch.Tensor]:
    state = {}
    for index in range(interactions):
        input_channels = channels if index == 0 else 3 * channels
        state[f"interactions.{index}.message_linear.weights.0"] = torch.zeros(
            channels, input_channels
        )
    return state


def test_checkpoint_build_architecture_prefers_metadata() -> None:
    checkpoint = {
        "max_radius": 5.0,
        "dtype": "float64",
        "model_hyperparameters": {
            "irreps_output_conv_channels": 64,
            "lmax": 2,
            "ictd_fix_edge_lmax": 2,
            "num_interaction": 1,
            "save_contraction_order": 3,
            "function_type": "bessel",
            "ictd_fix_product_backend": "ictd-bridge-u",
        },
    }

    architecture = resolve_checkpoint_build_architecture(
        checkpoint,
        state_dict=_state_dict(interactions=1, channels=64),
    )

    assert architecture == {
        "channels": 64,
        "lmax": 2,
        "max_ell": 2,
        "num_interaction": 1,
        "correlation": 3,
        "function_type": "bessel",
        "product_backend": "ictd-bridge-u",
        "max_radius": 5.0,
        "dtype": "float64",
    }


def test_legacy_checkpoint_infers_depth_and_channels_from_state_dict() -> None:
    checkpoint = {"max_radius": 3.0, "dtype": "float64"}

    architecture = resolve_checkpoint_build_architecture(
        checkpoint,
        state_dict=_state_dict(interactions=2, channels=128),
    )

    assert architecture["channels"] == 128
    assert architecture["num_interaction"] == 2
    assert architecture["correlation"] == 3
    assert architecture["function_type"] == "bessel"
    assert architecture["max_radius"] == 3.0


def test_checkpoint_rejects_declared_depth_that_disagrees_with_state_dict() -> None:
    checkpoint = {"model_hyperparameters": {"num_interaction": 1}}

    with pytest.raises(ValueError, match="num_interaction=1.*state_dict contains 2"):
        resolve_checkpoint_build_architecture(
            checkpoint,
            state_dict=_state_dict(interactions=2, channels=128),
        )


def test_dispersion_metadata_records_actual_architecture_and_graph_contract() -> None:
    checkpoint = {"model_hyperparameters": {"long_range_dispersion_mode": "none"}}
    architecture = {
        "channels": 64,
        "lmax": 2,
        "max_ell": 2,
        "num_interaction": 1,
        "correlation": 3,
        "function_type": "bessel",
        "product_backend": "ictd-bridge-u",
        "max_radius": 5.0,
        "dtype": "float64",
    }

    metadata = build_dispersion_model_hyperparameters(
        checkpoint,
        architecture,
        dispersion_mode="pairwise-c6",
        dispersion_cutoff=8.0,
        dispersion_switch_start=0.0,
        avg_num_neighbors=21.5,
    )

    assert metadata["num_interaction"] == 1
    assert metadata["irreps_output_conv_channels"] == 64
    assert metadata["save_contraction_order"] == 3
    assert metadata["max_radius"] == 5.0
    assert metadata["long_range_dispersion_mode"] == "pairwise-c6"
    assert metadata["dispersion_cutoff"] == 8.0
    assert metadata["avg_num_neighbors"] == 21.5
    assert metadata["dispersion_training_graph_rule"] == dispersion_training_graph_rule(
        "pairwise-c6", mbd_operator_backend="edge_sparse"
    )
    assert metadata["dispersion_deployment_graph_rule"] == dispersion_deployment_graph_rule(
        "pairwise-c6", mbd_operator_backend="edge_sparse"
    )
    assert metadata["dispersion_train_deploy_graph_compatibility"] == (
        dispersion_train_deploy_graph_compatibility(
            "pairwise-c6", mbd_operator_backend="edge_sparse"
        )
    )


def test_remote_force_loader_uses_checkpoint_architecture(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import evaluate_remote_force_models as evaluator

    state_dict = _state_dict(interactions=1, channels=64)
    checkpoint = {
        "e3trans_state_dict": state_dict,
        "atomic_energy_keys": torch.tensor([1]),
        "atomic_energy_values": torch.tensor([0.0]),
        "max_radius": 5.0,
        "dtype": "float64",
        "model_hyperparameters": {
            "irreps_output_conv_channels": 64,
            "lmax": 2,
            "ictd_fix_edge_lmax": 2,
            "num_interaction": 1,
            "save_contraction_order": 3,
            "function_type": "bessel",
            "ictd_fix_product_backend": "ictd-bridge-u",
            "long_range_dispersion_mode": "pairwise-c6",
            "dispersion_cutoff": 12.0,
            "dispersion_switch_start": 2.0,
        },
    }
    checkpoint_path = tmp_path / "l1.pth"
    torch.save(checkpoint, checkpoint_path)
    captured = {}

    class DummyModel:
        def load_state_dict(self, loaded_state, *, strict):
            assert loaded_state is not None
            return [], []

    def fake_build(args, *unused):
        captured.update(
            channels=args.channels,
            num_interaction=args.num_interaction,
            correlation=args.correlation,
            function_type=args.function_type,
            max_radius=args.max_radius,
            dispersion_switch_start=args.dispersion_switch_start,
        )
        return DummyModel()

    monkeypatch.setattr(evaluator, "build_model_from_args", fake_build)
    monkeypatch.setattr(evaluator, "_avg_num_neighbors_from_h5", lambda unused: 4.0)
    monkeypatch.setattr(
        evaluator,
        "_atomic_inter_scale_shift_from_h5",
        lambda *args, **kwargs: (1.0, 0.0),
    )
    monkeypatch.setattr(
        evaluator,
        "MyE3NNCalculator",
        lambda **kwargs: kwargs,
    )

    calculator = evaluator.load_calculator(
        "pairwise_c6", checkpoint_path, torch.device("cpu"), data_dir=tmp_path
    )

    assert captured == {
        "channels": 64,
        "num_interaction": 1,
        "correlation": 3,
        "function_type": "bessel",
        "max_radius": 5.0,
        "dispersion_switch_start": 2.0,
    }
    assert calculator["max_radius"] == 5.0


def test_d3_delta_force_response_metrics_report_norm_and_direction() -> None:
    import numpy as np

    from scripts.evaluate_d3_delta_models import force_response_metrics

    reference = np.asarray([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
    prediction = 2.0 * reference

    metrics = force_response_metrics(prediction, reference)

    assert metrics["force_response_ratio"] == pytest.approx(2.0)
    assert metrics["force_response_cosine"] == pytest.approx(1.0)
    assert metrics["reference_force_norm"] == pytest.approx(np.sqrt(5.0))
    assert metrics["predicted_force_norm"] == pytest.approx(2.0 * np.sqrt(5.0))


def test_legacy_checkpoint_allows_only_recomputed_output_buffers() -> None:
    class LegacyCompatibleModel:
        energy_output_scale = torch.tensor(1.314921)
        energy_output_shift = torch.tensor(820.629700)

        def load_state_dict(self, state_dict, *, strict):
            assert strict is False
            return ["energy_output_scale", "energy_output_shift"], []

    load_checkpoint_model_state(
        LegacyCompatibleModel(),
        {},
        allow_legacy_energy_output_buffers=True,
    )


def test_checkpoint_loader_still_rejects_missing_structural_weights() -> None:
    class BrokenModel:
        energy_output_scale = torch.tensor(1.0)
        energy_output_shift = torch.tensor(0.0)

        def load_state_dict(self, state_dict, *, strict):
            return ["products.0.linear.weight"], []

    with pytest.raises(RuntimeError, match="products.0.linear.weight"):
        load_checkpoint_model_state(
            BrokenModel(),
            {},
            allow_legacy_energy_output_buffers=True,
        )


def test_checkpoint_model_statistics_prefer_metadata_over_fallback() -> None:
    checkpoint = {
        "model_hyperparameters": {
            "avg_num_neighbors": 21.5,
            "energy_output_scale_enabled": True,
            "energy_output_scale": 27.7,
            "energy_output_shift_enabled": True,
            "energy_output_shift": 767.2,
        }
    }

    statistics = resolve_checkpoint_model_statistics(
        checkpoint,
        fallback_avg_num_neighbors=99.0,
        fallback_energy_output_scale=98.0,
        fallback_energy_output_shift=97.0,
    )

    assert statistics == {
        "avg_num_neighbors": 21.5,
        "energy_output_scale": 27.7,
        "energy_output_shift": 767.2,
    }


def test_legacy_checkpoint_model_statistics_use_backbone_data_fallback() -> None:
    statistics = resolve_checkpoint_model_statistics(
        {},
        fallback_avg_num_neighbors=42.645,
        fallback_energy_output_scale=1.314921,
        fallback_energy_output_shift=820.6297,
    )

    assert statistics["avg_num_neighbors"] == pytest.approx(42.645)
    assert statistics["energy_output_scale"] == pytest.approx(1.314921)
    assert statistics["energy_output_shift"] == pytest.approx(820.6297)
