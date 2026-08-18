import importlib.util
from pathlib import Path

import h5py
import numpy as np


def _load_script():
    path = Path(__file__).parents[2] / "scripts" / "regraph_h5_cutoffs.py"
    spec = importlib.util.spec_from_file_location("regraph_h5_cutoffs", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_rebuild_writes_independent_edge_families(tmp_path):
    source = tmp_path / "source.h5"
    destination = tmp_path / "destination.h5"
    with h5py.File(source, "w") as handle:
        group = handle.create_group("sample_0")
        group.create_dataset("pos", data=np.asarray([[0, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=float))
        group.create_dataset("A", data=np.asarray([6, 6, 6]))
        group.create_dataset("force", data=np.zeros((3, 3)))
        group.create_dataset("y", data=0.0)
        group.create_dataset("cell", data=np.eye(3) * 100.0)
        group.create_dataset("stress", data=np.zeros((3, 3)))
        group.create_dataset("edge_src", data=np.asarray([0, 1]))
        group.create_dataset("edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("edge_shifts", data=np.zeros((2, 3)))

    summary = _load_script().rebuild(source, destination, 2.5, 5.0)
    with h5py.File(destination, "r") as handle:
        group = handle["sample_0"]
        assert len(group["edge_src"]) == 4
        assert len(group["dispersion_edge_src"]) == 6
        assert handle.attrs["regular_cutoff_A"] == 2.5
        assert handle.attrs["dispersion_cutoff_A"] == 5.0
        assert bool(handle.attrs["explicit_dispersion_edges"])
        assert group["A"][:].tolist() == [6, 6, 6]
    assert summary["dispersion_edges"]["count_beyond_short_cutoff"] == 2
    assert summary["ordered_structure_sha256"]["match"]
    assert (
        summary["ordered_structure_sha256"]["source"]
        == summary["ordered_structure_sha256"]["destination"]
    )
    assert summary["ordered_label_sha256"]["match"]
    assert (
        summary["ordered_label_sha256"]["source"]
        == summary["ordered_label_sha256"]["destination"]
    )
    counts = np.load(str(destination) + ".counts.npz")
    assert counts["node_counts"].tolist() == [3]
    assert counts["edge_counts"].tolist() == [4]
