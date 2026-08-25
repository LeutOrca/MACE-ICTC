from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.io import write


def _load_prepare_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "benchmarks/paper/scripts/training/prepare_water_cheng_public.py"
    spec = importlib.util.spec_from_file_location("prepare_water_cheng_public", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _water_frame(index: int) -> Atoms:
    atoms = Atoms(
        "H2O",
        positions=np.asarray(
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.35, 1.35, 0.0]],
            dtype=np.float64,
        ),
        cell=np.eye(3) * (18.0 + index),
        pbc=True,
    )
    atoms.info["TotEnergy"] = -76.0 - index
    atoms.arrays["force"] = np.full((3, 3), 0.01 * index, dtype=np.float64)
    return atoms


def test_explicit_water_preprocessing_writes_charge_provenance_and_manifest(tmp_path):
    module = _load_prepare_module()
    source = tmp_path / "dataset_3.xyz"
    write(source, [_water_frame(i) for i in range(3)], format="extxyz")
    output = tmp_path / "processed"

    assert module.main(
        [
            "--input", str(source),
            "--out-dir", str(output),
            "--train-size", "1",
            "--val-size", "1",
            "--test-size", "1",
            "--seed", "7",
            "--max-radius", "4.5",
            "--unit-system", "ev_angstrom",
        ]
    ) == 0

    manifest = json.loads((output / "manifest.json").read_text())
    validation = json.loads((output / "validation.json").read_text())
    assert manifest["contains_explicit_water"] is True
    assert manifest["boundary"] == "periodic"
    assert manifest["theory_id"] == "revPBE0-D3"
    assert manifest["total_charge_schema"] == "per_graph_scalar_v1"
    assert manifest["total_charge_e"] == 0.0
    assert manifest["charge_background"] == "none"
    assert manifest["split_counts"] == {"test": 1, "train": 1, "val": 1}
    assert sorted(sum(manifest["source_indices"].values(), [])) == [0, 1, 2]
    assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["processed_data_dir"] == str(output.resolve())
    assert validation["pass"] is True
    assert validation["total_structures"] == 3
    assert validation["source_indices_unique"] is True
    assert validation["max_abs_total_charge_e"] == 0.0
    assert set(validation["output_sha256"]) == {
        "processed_test.h5", "processed_train.h5", "processed_val.h5"
    }

    for split in ("train", "val", "test"):
        with h5py.File(output / f"processed_{split}.h5", "r") as handle:
            assert handle.attrs["boundary"] == "periodic"
            assert bool(handle.attrs["contains_explicit_water"]) is True
            assert handle.attrs["theory_id"] == "revPBE0-D3"
            assert handle.attrs["total_charge_schema"] == "per_graph_scalar_v1"
            sample = handle["sample_0"]
            assert float(sample["total_charge"][()]) == 0.0
            assert int(sample.attrs["source_index"]) in manifest["source_indices"][split]
