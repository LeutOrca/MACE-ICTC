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
    resolve_checkpoint_build_architecture,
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
