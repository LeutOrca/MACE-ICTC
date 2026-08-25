import importlib.util
from pathlib import Path

import pytest
import torch


def _module():
    path = Path(__file__).parents[2] / "scripts" / "train_dispersion_residual.py"
    spec = importlib.util.spec_from_file_location("train_dispersion_residual", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.dispersion = torch.nn.Linear(2, 1)


def test_anisotropic_residual_protocol_only_unfreezes_dispersion_parameters():
    module = _module()
    assert "mbd-anisotropic" in module.RESIDUAL_MODES
    model = _ToyModel()
    trainable = module.configure_residual_trainability(model)
    assert trainable
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.dispersion.parameters())


def test_residual_protocol_rejects_missing_explicit_dispersion_edges():
    module = _module()
    batch = tuple(torch.empty(0) for _ in range(10)) + ({},)
    with pytest.raises(RuntimeError, match="explicit H5 dispersion_edge"):
        module.require_explicit_dispersion_edges(batch)


def test_residual_protocol_returns_explicit_dispersion_edges():
    module = _module()
    edges = {
        "dispersion_edge_src": torch.tensor([0]),
        "dispersion_edge_dst": torch.tensor([1]),
        "dispersion_edge_shifts": torch.zeros(1, 3),
    }
    batch = tuple(torch.empty(0) for _ in range(10)) + (edges,)
    src, dst, shifts = module.require_explicit_dispersion_edges(batch)
    assert src.tolist() == [0]
    assert dst.tolist() == [1]
    assert shifts.shape == (1, 3)


def test_mbd_pd_diagnostics_match_batched_and_individual_graphs():
    from mace_ictc.models.dispersion import ManyBodyDispersionSLQ

    torch.manual_seed(0)
    term = ManyBodyDispersionSLQ(
        feature_dim=2, num_probes=3, lanczos_steps=4,
        probe_mode="basis", operator_backend="edge_sparse",
    ).double()
    feats = torch.zeros(4, 2, dtype=torch.float64)
    batch = torch.tensor([0, 0, 1, 1])
    src = torch.tensor([0, 1, 2, 3])
    dst = torch.tensor([1, 0, 3, 2])
    vec = torch.tensor([
        [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0],
    ], dtype=torch.float64)
    combined = term.run_diagnostics(feats, batch, src, dst, vec)
    individual = []
    for offset, distance in ((0, 2.0), (2, 3.0)):
        individual.append(term.run_diagnostics(
            feats[offset:offset + 2], torch.zeros(2, dtype=torch.long),
            torch.tensor([0, 1]), torch.tensor([1, 0]),
            torch.tensor([[distance, 0.0, 0.0], [-distance, 0.0, 0.0]], dtype=torch.float64),
        ))
    expected = max(item["rho_M_max"] for item in individual)
    assert abs(combined["rho_M_max"] - expected) < 1e-12
    assert combined["pd_guard_triggered"] == sum(
        item["pd_guard_triggered"] for item in individual
    )
