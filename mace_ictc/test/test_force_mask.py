from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.training.train_loop import ForceTrainer


def _write_sample(group: h5py.Group, *, force_mask=None) -> None:
    group.create_dataset("pos", data=np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    group.create_dataset("A", data=np.asarray([1, 1], dtype=np.int64))
    group.create_dataset("y", data=np.float64(0.0))
    group.create_dataset("force", data=np.zeros((2, 3), dtype=np.float64))
    group.create_dataset("edge_src", data=np.empty(0, dtype=np.int64))
    group.create_dataset("edge_dst", data=np.empty(0, dtype=np.int64))
    group.create_dataset("edge_shifts", data=np.empty((0, 3), dtype=np.float64))
    group.create_dataset("cell", data=np.eye(3, dtype=np.float64) * 10.0)
    if force_mask is not None:
        group.create_dataset("force_mask", data=np.asarray(force_mask))


def test_h5_force_mask_round_trip_and_missing_default(tmp_path):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        _write_sample(handle.create_group("sample_0"), force_mask=[True, False])
        _write_sample(handle.create_group("sample_1"))

    dataset = H5Dataset("train", file_path=path)
    assert torch.equal(dataset[0]["force_mask"], torch.tensor([True, False]))
    assert torch.equal(dataset[1]["force_mask"], torch.tensor([True, True]))

    *_, extras = collate_fn_h5([dataset[0], dataset[1]])
    assert torch.equal(
        extras["force_mask"], torch.tensor([True, False, True, True])
    )


def test_h5_force_mask_rejects_wrong_atom_count(tmp_path):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        _write_sample(handle.create_group("sample_0"), force_mask=[True])

    dataset = H5Dataset("train", file_path=path)
    with pytest.raises(ValueError, match="force_mask length"):
        dataset[0]


@pytest.mark.parametrize("invalid_mask", ([True, 2], [True, np.nan]))
def test_h5_force_mask_rejects_values_other_than_zero_or_one(tmp_path, invalid_mask):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        _write_sample(handle.create_group("sample_0"), force_mask=invalid_mask)

    dataset = H5Dataset("train", file_path=path)
    with pytest.raises(ValueError, match="force_mask values"):
        dataset[0]


class _HarmonicModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def forward(
        self,
        pos,
        atomic_numbers,
        batch,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
        *,
        total_charge=None,
    ):
        del atomic_numbers, batch, edge_src, edge_dst, edge_shifts, cell, total_charge
        return self.scale * pos.square().sum(dim=1, keepdim=True)


def _batch(masked_reference: float):
    pos = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    force = torch.tensor(
        [[-2.0, 0.0, 0.0], [masked_reference, 0.0, 0.0]], dtype=torch.float64
    )
    return (
        pos,
        torch.tensor([1, 1]),
        torch.tensor([0, 0]),
        force,
        torch.tensor([5.0], dtype=torch.float64),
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


def test_masked_reference_force_does_not_change_force_loss():
    trainer = ForceTrainer(
        _HarmonicModel(),
        train_loader=[],
        device="cpu",
        dtype=torch.float64,
        lr_scheduler="none",
        atomic_energy_keys=[1],
        atomic_energy_values=[0.0],
    )

    baseline = trainer._compute(_batch(-4.0), training=False)
    changed = trainer._compute(_batch(1.0e6), training=False)

    torch.testing.assert_close(baseline["force_loss"], changed["force_loss"])
    torch.testing.assert_close(baseline["force_rmse"], changed["force_rmse"])
    torch.testing.assert_close(baseline["force_mae"], changed["force_mae"])
