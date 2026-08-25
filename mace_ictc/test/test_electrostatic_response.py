from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mace_ictc.evaluation.electrostatic_evaluator import (
    evaluate_matched_batch,
    extract_reciprocal_source,
)
from mace_ictc.evaluation.electrostatic_response import (
    bootstrap_group_mean,
    decode_reciprocal_source,
    summarize_electrostatic_response,
    summarize_electrostatic_sources,
)


class _AdditiveHeadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.long_range_module = nn.Identity()
        self.long_range_module.source_channels = 1
        self.long_range_exports_reciprocal_source = True
        self.long_range_max_multipole_l = 0
        self.multipole_readout = None

    def forward(
        self,
        pos,
        A,
        batch,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
        *,
        total_charge=None,
        return_reciprocal_source=False,
    ):
        energy = self.scale * pos.square().sum(dim=1, keepdim=True)
        if self.long_range_module is not None:
            energy = energy + pos[:, :1]
        if return_reciprocal_source:
            return energy, pos[:, :1]
        return energy


class _RankedHeadModel(nn.Module):
    def __init__(self, max_multipole_l: int):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.long_range_module = nn.Identity()
        self.long_range_max_multipole_l = int(max_multipole_l)
        self.multipole_readout = nn.Module()
        self.multipole_readout.mix = nn.ModuleList(
            [nn.Linear(1, 1, bias=False, dtype=torch.float64) for _ in range(max_multipole_l + 1)]
        )
        with torch.no_grad():
            for rank, layer in enumerate(self.multipole_readout.mix):
                layer.weight.fill_(rank + 1.0)

    def forward(
        self,
        pos,
        A,
        batch,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
        *,
        total_charge=None,
    ):
        del A, batch, edge_src, edge_dst, edge_shifts, cell, total_charge
        energy = self.scale * pos.square().sum(dim=1, keepdim=True)
        if self.long_range_module is not None:
            for rank, layer in enumerate(self.multipole_readout.mix):
                energy = energy + layer.weight.reshape(()) * pos[:, rank : rank + 1]
        return energy


def test_group_bootstrap_is_deterministic_and_resamples_whole_groups():
    summary = bootstrap_group_mean(
        values=np.asarray([1.0, 1.0, -1.0, -1.0]),
        group_ids=np.asarray(["positive", "positive", "negative", "negative"]),
        seed=7,
        n_resamples=1000,
    )

    assert summary["groups"] == 2
    assert summary["samples"] == 4
    assert summary["estimate"] == 0.0
    assert summary["ci95_low"] == -1.0
    assert summary["ci95_high"] == 1.0
    assert summary["positive_detected"] is False
    assert summary == bootstrap_group_mean(
        values=np.asarray([1.0, 1.0, -1.0, -1.0]),
        group_ids=np.asarray(["positive", "positive", "negative", "negative"]),
        seed=7,
        n_resamples=1000,
    )


def test_response_summary_isolates_the_additive_long_range_head():
    reference_energy = np.asarray([-10.0, -20.0])
    total_energy = np.asarray([-9.8, -20.2])
    backbone_energy = np.asarray([-9.5, -20.5])
    atom_counts = np.asarray([2, 4])
    reference_force = np.asarray([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    backbone_force = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    total_force = np.asarray([[1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])

    summary = summarize_electrostatic_response(
        reference_energy=reference_energy,
        reference_force=reference_force,
        total_energy=total_energy,
        total_force=total_force,
        backbone_energy=backbone_energy,
        backbone_force=backbone_force,
        atom_counts=atom_counts,
    )

    np.testing.assert_allclose(summary["long_range"]["force_rms"], np.sqrt(1.0 / 12.0))
    np.testing.assert_allclose(summary["long_range"]["force_norm_over_reference"], 0.25)
    np.testing.assert_allclose(summary["long_range"]["force_norm_over_total"], 1.0 / 3.0)
    np.testing.assert_allclose(summary["long_range"]["cosine_with_backbone_residual"], 1.0)
    assert summary["ablation_delta"]["force_rmse_backbone_minus_total"] > 0.0
    assert summary["ablation_delta"]["energy_rmse_per_atom_backbone_minus_total"] > 0.0
    assert summary["finite"] is True


def test_response_summary_masks_fixed_atoms_and_reports_all_atom_response():
    reference_force = np.zeros((3, 3))
    total_force = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    backbone_force = np.zeros((3, 3))

    summary = summarize_electrostatic_response(
        reference_energy=np.asarray([0.0]),
        reference_force=reference_force,
        total_energy=np.asarray([0.0]),
        total_force=total_force,
        backbone_energy=np.asarray([0.0]),
        backbone_force=backbone_force,
        atom_counts=np.asarray([3]),
        force_mask=np.asarray([True, True, False]),
    )

    np.testing.assert_allclose(summary["with_long_range"]["force_rmse"], np.sqrt(1.0 / 3.0))
    assert summary["force_scope"] == {"selected_atoms": 2, "all_atoms": 3}
    assert summary["all_atom_force_response"]["with_long_range"]["force_rmse"] > 30.0
    assert summary["finite"] is True


def test_response_summary_reports_highest_rank_ablation():
    reference_force = np.asarray([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    lower_force = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    total_force = np.asarray([[1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])

    summary = summarize_electrostatic_response(
        reference_energy=np.asarray([0.0]),
        reference_force=reference_force,
        total_energy=np.asarray([0.0]),
        total_force=total_force,
        backbone_energy=np.asarray([0.0]),
        backbone_force=np.zeros_like(reference_force),
        atom_counts=np.asarray([2]),
        rank_ablated_energy=np.asarray([0.0]),
        rank_ablated_force=lower_force,
        rank_ablation_l=2,
        force_mask=np.asarray([True, False]),
    )

    rank = summary["rank_ablation"]
    assert rank["disabled_l"] == 2
    assert rank["retained_orders"] == "q+mu"
    assert rank["ablation_delta"]["force_rmse_without_minus_with"] > 0.0
    np.testing.assert_allclose(rank["incremental"]["cosine_with_lower_order_residual"], 1.0)
    assert set(rank["all_atom_force_response"]) == {
        "with_highest_rank",
        "without_highest_rank",
        "incremental",
        "ablation_delta",
    }
    assert summary["finite"] is True


def test_source_summary_reports_charge_conservation_and_multipole_scales():
    monopole = np.asarray([0.6, -0.6, 0.2, -0.2])
    batch = np.asarray([0, 0, 1, 1])
    target_charge = np.asarray([0.0, 0.0])
    dipole = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 4.0]]
    )
    quadrupole = np.stack([np.eye(3) * value for value in (1.0, 2.0, 3.0, 4.0)])

    summary = summarize_electrostatic_sources(
        monopole=monopole,
        batch=batch,
        total_charge=target_charge,
        dipole=dipole,
        quadrupole=quadrupole,
        multipole_gate=0.125,
    )

    assert summary["charge_residual"]["max_abs"] == 0.0
    np.testing.assert_allclose(summary["monopole"]["rms"], np.sqrt(0.2))
    np.testing.assert_allclose(summary["dipole_norm"]["max"], 4.0)
    np.testing.assert_allclose(summary["quadrupole_frobenius_norm"]["min"], np.sqrt(3.0))
    assert summary["multipole_gate"] == 0.125
    assert summary["finite"] is True


def test_packed_multipole_source_decoder_preserves_channel_layout():
    monopole = np.asarray([[0.4], [-0.4]])
    dipole = np.arange(6, dtype=np.float64).reshape(2, 1, 3)
    quadrupole = np.arange(18, dtype=np.float64).reshape(2, 1, 3, 3)
    packed = np.concatenate(
        [monopole, dipole.reshape(2, -1), quadrupole.reshape(2, -1)], axis=1
    )

    decoded = decode_reciprocal_source(
        packed,
        source_channels=1,
        max_multipole_l=2,
    )

    np.testing.assert_array_equal(decoded["monopole"], monopole)
    np.testing.assert_array_equal(decoded["dipole"], dipole)
    np.testing.assert_array_equal(decoded["quadrupole"], quadrupole)


def test_matched_batch_evaluation_restores_head_and_isolates_force():
    model = _AdditiveHeadModel()
    pos = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    batch = (
        pos,
        torch.tensor([1, 8]),
        torch.tensor([0, 0]),
        torch.zeros_like(pos),
        torch.tensor([0.0]),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 3), dtype=torch.float64),
        torch.eye(3, dtype=torch.float64).unsqueeze(0),
        torch.zeros((1, 3, 3), dtype=torch.float64),
        {"total_charge": torch.tensor([0.0], dtype=torch.float64)},
    )

    result = evaluate_matched_batch(
        model,
        batch,
        atomic_energy_keys=torch.tensor([1, 8]),
        atomic_energy_values=torch.tensor([0.0, 0.0], dtype=torch.float64),
        device=torch.device("cpu"),
    )

    assert model.long_range_module is not None
    torch.testing.assert_close(
        result["total_energy"], torch.tensor([6.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result["backbone_energy"], torch.tensor([6.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result["total_force"] - result["backbone_force"],
        torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64),
    )

    source = extract_reciprocal_source(model, batch, device=torch.device("cpu"))
    assert source is not None
    torch.testing.assert_close(source["packed"], pos[:, :1])
    assert source["source_channels"] == 1
    assert source["max_multipole_l"] == 0


@pytest.mark.parametrize("max_multipole_l", [1, 2])
def test_matched_batch_rank_ablation_restores_all_weights(max_multipole_l):
    model = _RankedHeadModel(max_multipole_l)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    pos = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]], dtype=torch.float64)
    batch = (
        pos,
        torch.tensor([1, 8]),
        torch.tensor([0, 0]),
        torch.zeros_like(pos),
        torch.tensor([0.0]),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 3), dtype=torch.float64),
        torch.eye(3, dtype=torch.float64).unsqueeze(0),
        torch.zeros((1, 3, 3), dtype=torch.float64),
        {
            "total_charge": torch.tensor([0.0], dtype=torch.float64),
            "force_mask": torch.tensor([True, False]),
        },
    )

    result = evaluate_matched_batch(
        model,
        batch,
        atomic_energy_keys=torch.tensor([1, 8]),
        atomic_energy_values=torch.tensor([0.0, 0.0], dtype=torch.float64),
        device=torch.device("cpu"),
    )

    assert result["rank_ablation_l"] == max_multipole_l
    assert not torch.equal(result["total_force"], result["rank_ablated_force"])
    assert torch.equal(result["force_mask"], torch.tensor([True, False]))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0.0, atol=0.0)
