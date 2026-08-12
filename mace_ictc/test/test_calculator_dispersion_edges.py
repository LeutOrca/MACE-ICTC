import numpy as np
import torch
from ase import Atoms

from mace_ictc.evaluation.calculator import MyE3NNCalculator


class _EdgeCaptureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.edge_counts = None

    def forward(
        self,
        pos,
        atomic_numbers,
        batch,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
        **kwargs,
    ):
        dispersion_edge_src = kwargs.get("dispersion_edge_src")
        self.edge_counts = {
            "short": int(edge_src.numel()),
            "dispersion": (
                None
                if dispersion_edge_src is None
                else int(dispersion_edge_src.numel())
            ),
        }
        return pos[:, 0] * 0.0 + self.anchor * 0.0


def test_calculator_builds_independent_long_range_edges():
    atoms = Atoms("HH", positions=[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    model = _EdgeCaptureModel()
    calculator = MyE3NNCalculator(
        model=model,
        atomic_energies_dict={1: 0.0},
        device=torch.device("cpu"),
        max_radius=5.0,
        dispersion_radius=8.0,
    )
    atoms.calc = calculator

    forces = atoms.get_forces()

    assert np.isfinite(forces).all()
    assert model.edge_counts == {"short": 0, "dispersion": 2}
