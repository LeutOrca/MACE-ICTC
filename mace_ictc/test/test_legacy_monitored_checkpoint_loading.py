from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def _module():
    path = Path(__file__).parents[2] / "scripts" / "evaluate_remote_force_models.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.register_buffer("energy_output_scale", torch.tensor(2.0))
        self.register_buffer("energy_output_shift", torch.tensor(3.0))


def test_legacy_loader_allows_only_reconstructed_energy_buffers():
    module = _module()
    model = _Tiny()
    state = {"weight": torch.tensor([4.0])}

    module.load_monitored_state_dict(model, state)

    assert model.weight.item() == pytest.approx(4.0)
    assert model.energy_output_scale.item() == pytest.approx(2.0)
    assert model.energy_output_shift.item() == pytest.approx(3.0)


def test_legacy_loader_rejects_any_other_missing_key():
    module = _module()
    model = _Tiny()

    with pytest.raises(RuntimeError, match="unsupported checkpoint mismatch"):
        module.load_monitored_state_dict(model, {})


def test_legacy_loader_rejects_unexpected_keys():
    module = _module()
    model = _Tiny()
    state = {"weight": torch.tensor([4.0]), "alien": torch.tensor([1.0])}

    with pytest.raises(RuntimeError, match="unsupported checkpoint mismatch"):
        module.load_monitored_state_dict(model, state)
