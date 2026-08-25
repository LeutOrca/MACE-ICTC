from __future__ import annotations

import csv
import json

import pytest

from scripts.summarize_l1_dispersion_response import (
    classify_response,
    parse_backbone_force_rmse,
    read_atat_response,
    read_graphene_response,
)


@pytest.mark.parametrize(
    ("amplification", "ratio", "cosine", "expected"),
    [
        (1.9, 1.0, 1.0, "no_amplification_evidence"),
        (2.0, 0.2, 0.9, "amplified_but_not_physical"),
        (2.0, 1.0, 0.7, "amplified_but_not_physical"),
        (2.0, 1.0, 0.8, "physically_useful"),
    ],
)
def test_classify_response(amplification, ratio, cosine, expected) -> None:
    assert classify_response(amplification, ratio, cosine) == expected


def test_read_atat_response_filters_system_and_pairwise_model(tmp_path) -> None:
    path = tmp_path / "remote_response.csv"
    rows = [
        {
            "model": "pairwise_c6",
            "system": "AT-AT-CG-CG",
            "model_response_norm": "2.0",
            "reference_response_norm": "4.0",
            "response_cosine": "0.8",
        },
        {
            "model": "pairwise_c6",
            "system": "AT-AT-CG-CG",
            "model_response_norm": "4.0",
            "reference_response_norm": "4.0",
            "response_cosine": "1.0",
        },
        {
            "model": "short_range",
            "system": "AT-AT-CG-CG",
            "model_response_norm": "99.0",
            "reference_response_norm": "4.0",
            "response_cosine": "-1.0",
        },
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    response = read_atat_response(path)

    assert response["predicted_response_norm"] == pytest.approx(3.0)
    assert response["reference_response_norm"] == pytest.approx(4.0)
    assert response["response_ratio"] == pytest.approx(0.75)
    assert response["response_cosine"] == pytest.approx(0.9)


def test_read_graphene_response_accepts_single_focused_model(tmp_path) -> None:
    path = tmp_path / "focused.json"
    path.write_text(
        json.dumps(
            {
                "models": {
                    "l1": {
                        "aggregate": {
                            "predicted_force_norm": 6.0,
                            "reference_force_norm": 4.0,
                            "force_response_ratio": 1.5,
                            "force_response_cosine": 0.95,
                            "atomic_force_rmse_eV_A": 0.01,
                        },
                        "per_source": {},
                    }
                }
            }
        )
    )

    response = read_graphene_response(path)

    assert response["predicted_response_norm"] == pytest.approx(6.0)
    assert response["reference_response_norm"] == pytest.approx(4.0)
    assert response["response_ratio"] == pytest.approx(1.5)
    assert response["response_cosine"] == pytest.approx(0.95)


def test_parse_backbone_force_rmse_uses_checkpoint_epoch_for_legacy_log(
    tmp_path,
) -> None:
    path = tmp_path / "train.out"
    path.write_text(
        "[epoch 7 step 7568 stage1] train loss=3.7 Frmse=0.1203 "
        "| val loss=0.79 Frmse=0.0148 Ermse=1.05\n"
        "[epoch 8 step 8514 stage1] train loss=2.9 Frmse=0.1129 "
        "| val loss=0.80 Frmse=0.0243 Ermse=1.06\n"
    )

    assert parse_backbone_force_rmse(path, checkpoint_epoch=7) == pytest.approx(
        0.0148
    )
