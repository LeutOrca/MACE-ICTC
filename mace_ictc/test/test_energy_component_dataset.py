from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from mace_ictc.data.collate import energy_component_h5_collate
from mace_ictc.data.datasets import EnergyComponentH5Dataset
from mace_ictc.training.energy_component import (
    conservative_forces_from_energy,
    finite_difference_force_check,
    per_atom_component_energy_loss,
)


def _write_energy_component_h5(path: Path, *, forbidden_key: str | None = None) -> None:
    with h5py.File(path, "w") as handle:
        handle.attrs["schema"] = "mace-ictc-energy-component-h5-v1"
        handle.attrs["label_contract"] = "mbd-energy-component-v1"
        handle.attrs["force_label_available"] = False
        handle.attrs["stress_label_available"] = False
        for index, split in enumerate(("train", "validation")):
            group = handle.create_group(f"sample_{index:06d}")
            group.create_dataset("atomic_numbers", data=np.asarray([6, 6], dtype=np.int64))
            group.create_dataset(
                "positions_A",
                data=np.asarray([[0.0, 0.0, 0.0], [1.4 + index, 0.0, 0.0]]),
            )
            group.create_dataset("cell_A", data=np.eye(3) * 20.0)
            group.create_dataset("pbc", data=np.asarray([True, True, True]))
            group.create_dataset("mbd_energy_eV", data=np.asarray(-0.2 - index))
            group.attrs["structure_sha256"] = f"{index + 1:064x}"
            group.attrs["result_sha256"] = f"{index + 11:064x}"
            group.attrs["family"] = "distance_stacking"
            group.attrs["split_group"] = "distance-path-AB"
            group.attrs["split"] = split
            group.attrs["tag"] = f"g{index + 1:03d}"
        if forbidden_key is not None:
            handle["sample_000000"].create_dataset(forbidden_key, data=np.zeros((2, 3)))


def test_energy_component_dataset_exposes_only_structure_and_energy(tmp_path: Path):
    path = tmp_path / "structures_train.h5"
    _write_energy_component_h5(path)

    dataset = EnergyComponentH5Dataset(path)
    sample = dataset[0]

    assert len(dataset) == 2
    assert set(sample) == {
        "atomic_numbers",
        "positions_A",
        "cell_A",
        "pbc",
        "mbd_energy_eV",
        "metadata",
    }
    assert sample["atomic_numbers"].dtype == torch.long
    assert sample["positions_A"].dtype == torch.float64
    assert sample["mbd_energy_eV"].item() == pytest.approx(-0.2)
    assert sample["metadata"]["force_label_available"] is False
    assert sample["metadata"]["stress_label_available"] is False


@pytest.mark.parametrize("forbidden_key", ["force", "forces", "stress", "stresses"])
def test_energy_component_dataset_rejects_force_or_stress_payloads(
    tmp_path: Path, forbidden_key: str
):
    path = tmp_path / "invalid.h5"
    _write_energy_component_h5(path, forbidden_key=forbidden_key)

    with pytest.raises(ValueError, match="force/stress"):
        EnergyComponentH5Dataset(path)


def test_energy_component_collate_has_no_force_or_stress_keys(tmp_path: Path):
    path = tmp_path / "structures_train.h5"
    _write_energy_component_h5(path)
    dataset = EnergyComponentH5Dataset(path)

    batch = energy_component_h5_collate([dataset[0], dataset[1]])

    assert batch["positions_A"].shape == (4, 3)
    assert batch["batch_index"].tolist() == [0, 0, 1, 1]
    assert batch["num_atoms"].tolist() == [2, 2]
    assert batch["mbd_energy_eV"].tolist() == pytest.approx([-0.2, -1.2])
    assert not ({"force", "forces", "stress", "stresses"} & set(batch))


def test_component_energy_loss_is_normalized_per_atom():
    result = per_atom_component_energy_loss(
        predicted_energy_eV=torch.tensor([-2.0, -6.0], dtype=torch.float64),
        target_energy_eV=torch.tensor([-1.0, -3.0], dtype=torch.float64),
        num_atoms=torch.tensor([2, 6]),
        loss_type="mse",
    )

    assert result["predicted_energy_eV_per_atom"].tolist() == pytest.approx([-1.0, -1.0])
    assert result["target_energy_eV_per_atom"].tolist() == pytest.approx([-0.5, -0.5])
    assert result["loss"].item() == pytest.approx(0.25)


def test_conservative_forces_and_finite_difference_come_from_energy_only():
    positions = torch.tensor(
        [[0.2, -0.1, 0.3], [-0.4, 0.5, -0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    energy = (positions.square()).sum()

    forces = conservative_forces_from_energy(energy, positions)
    check = finite_difference_force_check(
        lambda pos: pos.square().sum(), positions.detach(), analytic_forces=forces.detach()
    )

    assert torch.allclose(forces, -2.0 * positions)
    assert check["pass"] is True
    assert check["max_abs_error_eV_per_A"] < 1.0e-8
