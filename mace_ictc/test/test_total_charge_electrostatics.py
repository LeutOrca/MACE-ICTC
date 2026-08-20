from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch

from mace_ictc.data.collate import collate_fn_h5
from mace_ictc.data.datasets import H5Dataset
from mace_ictc.models.long_range import (
    LatentReciprocalLongRange,
    NonperiodicDirectCoulombKernel,
    enforce_total_charge,
)


def _write_sample(group, *, total_charge=None):
    group.create_dataset("pos", data=np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]))
    group.create_dataset("A", data=np.array([3, 9]))
    group.create_dataset("y", data=0.0)
    group.create_dataset("force", data=np.zeros((2, 3)))
    group.create_dataset("edge_src", data=np.array([0, 1]))
    group.create_dataset("edge_dst", data=np.array([1, 0]))
    group.create_dataset("edge_shifts", data=np.zeros((2, 3)))
    group.create_dataset("cell", data=np.eye(3) * 20.0)
    if total_charge is not None:
        group.create_dataset("total_charge", data=total_charge)


def test_h5_total_charge_round_trip_and_missing_default(tmp_path):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        _write_sample(handle.create_group("sample_0"), total_charge=1.0)
        _write_sample(handle.create_group("sample_1"))
    dataset = H5Dataset("train", file_path=path)
    assert dataset[0]["total_charge"].item() == 1.0
    assert dataset[1]["total_charge"].item() == 0.0
    batch = collate_fn_h5([dataset[0], dataset[1]])
    extras = batch[-1]
    torch.testing.assert_close(extras["total_charge"], torch.tensor([1.0, 0.0], dtype=torch.float64))


def test_charge_projection_isolated_per_graph_and_aux_channel_unconstrained():
    raw = torch.tensor([[2.0, 10.0], [4.0, 11.0], [-3.0, 20.0], [5.0, 21.0]], dtype=torch.float64)
    batch = torch.tensor([0, 0, 1, 1])
    projected = enforce_total_charge(raw, batch, torch.tensor([1.0, -2.0]), num_graphs=2)
    torch.testing.assert_close(projected[:2, 0].sum(), torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(projected[2:, 0].sum(), torch.tensor(-2.0, dtype=torch.float64))
    torch.testing.assert_close(projected[:, 1], raw[:, 1])


def test_nonperiodic_direct_coulomb_energy_force_and_batch_isolation():
    kernel = NonperiodicDirectCoulombKernel(cutoff_radius=5.0).double()
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    batch = torch.tensor([0, 0, 1, 1])
    charge = torch.tensor([[1.0], [-1.0], [2.0], [1.0]], dtype=torch.float64)
    energy = kernel(pos, batch, charge).sum()
    expected = -1.0 / 6.0 + 2.0 / 8.0
    torch.testing.assert_close(energy, torch.tensor(expected, dtype=torch.float64))
    grad = torch.autograd.grad(energy, pos)[0]
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad.sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0.0)


def test_nonperiodic_direct_coulomb_chunking_matches_full_pair_reference():
    pos_data = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.3, -0.2],
            [2.4, -0.4, 0.5],
            [8.0, 0.0, 0.0],
            [9.2, -0.2, 0.4],
            [10.5, 0.5, -0.3],
        ],
        dtype=torch.float64,
    )
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    source = torch.tensor(
        [[1.0, -0.2], [-0.4, 0.7], [0.3, 0.5], [0.6, -0.1], [-0.2, 0.4], [0.8, 0.2]],
        dtype=torch.float64,
    )
    full = NonperiodicDirectCoulombKernel(cutoff_radius=5.0, pair_chunk_size=64).double()
    chunked = NonperiodicDirectCoulombKernel(cutoff_radius=5.0, pair_chunk_size=2).double()

    pos_full = pos_data.clone().requires_grad_()
    energy_full = full(pos_full, batch, source)
    grad_full = torch.autograd.grad(energy_full.sum(), pos_full)[0]
    pos_chunked = pos_data.clone().requires_grad_()
    energy_chunked = chunked(pos_chunked, batch, source)
    grad_chunked = torch.autograd.grad(energy_chunked.sum(), pos_chunked)[0]

    torch.testing.assert_close(energy_chunked, energy_full, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(grad_chunked, grad_full, atol=1e-12, rtol=1e-12)


def test_nonperiodic_multipoles_match_monopoles_and_rotate_invariantly():
    kernel = NonperiodicDirectCoulombKernel(cutoff_radius=2.0).double()
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.4, -0.2], [0.2, 3.4, 0.7]],
        dtype=torch.float64,
        requires_grad=True,
    )
    batch = torch.zeros(3, dtype=torch.long)
    q = torch.tensor([[1.0], [-0.4], [0.2]], dtype=torch.float64)
    torch.testing.assert_close(
        kernel.multipole_energy(pos, batch, q).sum(), kernel(pos, batch, q).sum()
    )
    mu = torch.tensor(
        [[[0.2, -0.1, 0.3]], [[-0.3, 0.4, 0.1]], [[0.1, 0.2, -0.2]]],
        dtype=torch.float64,
    )
    Q = torch.randn(3, 1, 3, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    Q = 0.5 * (Q + Q.transpose(-1, -2))
    energy = kernel.multipole_energy(pos, batch, q, mu, Q).sum()
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    )
    pos_r = pos @ rotation.T
    mu_r = mu @ rotation.T
    Q_r = torch.einsum("ab,nkbc,dc->nkad", rotation, Q, rotation)
    energy_r = kernel.multipole_energy(pos_r, batch, q, mu_r, Q_r).sum()
    torch.testing.assert_close(energy, energy_r, atol=1e-11, rtol=1e-11)
    grad = torch.autograd.grad(energy, pos)[0]
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad.sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-10, rtol=0.0)


def test_nonperiodic_multipole_chunking_matches_full_pair_reference():
    pos_data = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.3, -0.2],
            [2.4, -0.4, 0.5],
            [8.0, 0.0, 0.0],
            [9.2, -0.2, 0.4],
            [10.5, 0.5, -0.3],
        ],
        dtype=torch.float64,
    )
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    monopole = torch.tensor(
        [[1.0, -0.2], [-0.4, 0.7], [0.3, 0.5], [0.6, -0.1], [-0.2, 0.4], [0.8, 0.2]],
        dtype=torch.float64,
    )
    dipole = torch.tensor(
        [
            [[0.2, -0.1, 0.3], [0.1, 0.0, -0.2]],
            [[-0.3, 0.4, 0.1], [0.2, -0.1, 0.0]],
            [[0.1, 0.2, -0.2], [-0.1, 0.3, 0.2]],
            [[0.3, 0.1, 0.0], [0.0, -0.2, 0.1]],
            [[-0.2, 0.2, 0.4], [0.1, 0.1, -0.3]],
            [[0.0, -0.3, 0.2], [-0.2, 0.4, 0.1]],
        ],
        dtype=torch.float64,
    )
    quadrupole = torch.randn(6, 2, 3, 3, generator=torch.Generator().manual_seed(31), dtype=torch.float64)
    quadrupole = 0.5 * (quadrupole + quadrupole.transpose(-1, -2))
    full = NonperiodicDirectCoulombKernel(cutoff_radius=5.0, pair_chunk_size=64).double()
    chunked = NonperiodicDirectCoulombKernel(cutoff_radius=5.0, pair_chunk_size=2).double()

    pos_full = pos_data.clone().requires_grad_()
    energy_full = full.multipole_energy(pos_full, batch, monopole, dipole, quadrupole)
    grad_full = torch.autograd.grad(energy_full.sum(), pos_full)[0]
    pos_chunked = pos_data.clone().requires_grad_()
    energy_chunked = chunked.multipole_energy(pos_chunked, batch, monopole, dipole, quadrupole)
    grad_chunked = torch.autograd.grad(energy_chunked.sum(), pos_chunked)[0]

    torch.testing.assert_close(energy_chunked, energy_full, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(grad_chunked, grad_full, atol=1e-10, rtol=1e-10)


def test_nonperiodic_direct_coulomb_rejects_nonpositive_pair_chunk_size():
    with pytest.raises(ValueError, match="pair_chunk_size"):
        NonperiodicDirectCoulombKernel(pair_chunk_size=0)


def test_nonperiodic_chunked_force_graph_supports_second_derivatives():
    kernel = NonperiodicDirectCoulombKernel(cutoff_radius=2.0, pair_chunk_size=2).double()
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.8, 0.2, -0.1], [2.4, -0.3, 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    batch = torch.zeros(3, dtype=torch.long)
    charge = torch.tensor([[1.0], [0.4], [-0.2]], dtype=torch.float64)
    energy = kernel(pos, batch, charge).sum()
    force = -torch.autograd.grad(energy, pos, create_graph=True)[0]
    curvature = torch.autograd.grad(force.square().sum(), pos)[0]
    assert torch.isfinite(force).all()
    assert torch.isfinite(curvature).all()


def test_short_range_switch_is_smooth_at_both_endpoints():
    kernel = NonperiodicDirectCoulombKernel(cutoff_radius=5.0).double()
    for distance in (4.0, 5.0):
        r = torch.tensor(distance, dtype=torch.float64, requires_grad=True)
        pos = torch.stack((torch.zeros_like(r), r)).reshape(2, 1).expand(2, 3).clone()
        pos[:, 1:] = 0.0
        energy = kernel(pos, torch.zeros(2, dtype=torch.long), torch.tensor([[1.0], [-1.0]])).sum()
        derivative = torch.autograd.grad(energy, r)[0]
        if distance == 4.0:
            torch.testing.assert_close(energy, torch.zeros_like(energy), atol=1e-12, rtol=0.0)
            torch.testing.assert_close(derivative, torch.zeros_like(derivative), atol=1e-12, rtol=0.0)
        else:
            torch.testing.assert_close(derivative, torch.tensor(1.0 / 25.0, dtype=torch.float64), atol=1e-10, rtol=0.0)


def test_periodic_and_slab_mesh_accept_net_charge_with_finite_gradients():
    for boundary in ("periodic", "slab"):
        module = LatentReciprocalLongRange(
            feature_dim=3,
            hidden_dim=4,
            source_channels=1,
            boundary=boundary,
            reciprocal_backend="mesh_fft",
            mesh_size=4,
            assignment="cic",
            mesh_fft_full_ewald=True,
        ).double()
        pos = torch.tensor([[1.0, 1.0, 1.0], [4.0, 4.0, 4.0]], dtype=torch.float64, requires_grad=True)
        features = torch.tensor([[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]], dtype=torch.float64)
        batch = torch.zeros(2, dtype=torch.long)
        cell = torch.eye(3, dtype=torch.float64).mul(12.0).unsqueeze(0)
        energy, source = module(
            features, pos, batch, cell, total_charge=torch.tensor([1.5]), return_source=True
        )
        torch.testing.assert_close(source.sum(), torch.tensor(1.5, dtype=torch.float64), atol=1e-12, rtol=0.0)
        grad = torch.autograd.grad(energy.sum(), pos)[0]
        assert torch.isfinite(energy).all()
        assert torch.isfinite(grad).all()


def test_neutral_periodic_mesh_source_does_not_start_at_zero_gradient_fixed_point():
    torch.manual_seed(17)
    module = LatentReciprocalLongRange(
        feature_dim=3,
        hidden_dim=4,
        source_channels=1,
        boundary="periodic",
        reciprocal_backend="mesh_fft",
        mesh_size=4,
        assignment="pcs",
    ).double()
    features = torch.tensor(
        [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1], [0.7, 0.2, -0.4]],
        dtype=torch.float64,
    )
    pos = torch.tensor(
        [[1.0, 1.0, 1.0], [4.0, 4.0, 4.0], [7.0, 2.0, 6.0]],
        dtype=torch.float64,
    )
    batch = torch.zeros(3, dtype=torch.long)
    cell = torch.eye(3, dtype=torch.float64).mul(12.0).unsqueeze(0)

    energy, source = module(
        features,
        pos,
        batch,
        cell,
        total_charge=torch.tensor([0.0], dtype=torch.float64),
        return_source=True,
    )
    energy.sum().backward()

    torch.testing.assert_close(source.sum(), torch.tensor(0.0, dtype=torch.float64), atol=1e-12, rtol=0.0)
    assert source.abs().max() > 1.0e-10
    final_weight_grad = module.source_head.net[-1].weight.grad
    assert final_weight_grad is not None
    assert torch.isfinite(final_weight_grad).all()
    assert final_weight_grad.norm() > 1.0e-12
