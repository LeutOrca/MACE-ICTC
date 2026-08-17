from __future__ import annotations

import h5py
import numpy as np

from mace_ictc.data import H5Dataset, collate_fn_h5


def _write_sample(group: h5py.Group, offset: float) -> None:
    group.create_dataset(
        "pos",
        data=np.array(
            [[offset, 0.0, 0.0], [offset + 1.0, 0.0, 0.0], [offset + 2.0, 0.0, 0.0]],
            dtype=np.float64,
        ),
    )
    group.create_dataset("A", data=np.array([1, 6, 8], dtype=np.int64))
    group.create_dataset("y", data=0.0)
    group.create_dataset("force", data=np.zeros((3, 3), dtype=np.float64))
    group.create_dataset("cell", data=np.eye(3, dtype=np.float64) * 20.0)
    group.create_dataset("edge_src", data=np.array([0, 1], dtype=np.int64))
    group.create_dataset("edge_dst", data=np.array([1, 0], dtype=np.int64))
    group.create_dataset("edge_shifts", data=np.zeros((2, 3), dtype=np.float64))
    group.create_dataset("dispersion_edge_src", data=np.array([0, 1, 1, 2], dtype=np.int64))
    group.create_dataset("dispersion_edge_dst", data=np.array([1, 0, 2, 1], dtype=np.int64))
    group.create_dataset("dispersion_edge_shifts", data=np.zeros((4, 3), dtype=np.float64))


def test_h5_collate_preserves_separate_short_and_dispersion_edges(tmp_path):
    path = tmp_path / "processed_train.h5"
    with h5py.File(path, "w") as handle:
        _write_sample(handle.create_group("sample_0"), 0.0)
        _write_sample(handle.create_group("sample_1"), 4.0)

    dataset = H5Dataset(prefix="train", file_path=path)
    first, second = dataset[0], dataset[1]
    assert first["edge_src"].numel() < first["dispersion_edge_src"].numel()
    batch = collate_fn_h5([first, second])
    extras = batch[-1]
    short_edges = batch[5].numel()
    dispersion_edges = extras["dispersion_edge_src"].numel()
    assert short_edges == first["edge_src"].numel() + second["edge_src"].numel()
    assert dispersion_edges == first["dispersion_edge_src"].numel() + second["dispersion_edge_src"].numel()
    assert int(extras["dispersion_edge_src"].max()) < batch[0].shape[0]
    assert dispersion_edges > short_edges
