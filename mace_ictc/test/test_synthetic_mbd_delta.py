from __future__ import annotations

import numpy as np
import pytest
import torch
import h5py
import importlib.util
from pathlib import Path


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _directed_complete_edges(num_atoms: int) -> tuple[torch.Tensor, torch.Tensor]:
    src = []
    dst = []
    for i in range(num_atoms):
        for j in range(num_atoms):
            if i != j:
                src.append(j)
                dst.append(i)
    return torch.tensor(src), torch.tensor(dst)


def _teacher_energy(positions: torch.Tensor, atomic_numbers: torch.Tensor) -> float:
    from mace_ictc.synthetic_mbd_delta import dense_mbd_teacher_energy_forces

    src, dst = _directed_complete_edges(len(atomic_numbers))
    energy, _forces, _diagnostics = dense_mbd_teacher_energy_forces(
        positions,
        atomic_numbers,
        src,
        dst,
    )
    return energy


def test_dense_teacher_is_finite_and_has_nonzero_three_body_increment():
    from mace_ictc.dispersion_delta import three_fragment_increment
    from mace_ictc.synthetic_mbd_delta import dense_mbd_teacher_energy_forces

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [3.1, 0.2, 0.0], [1.3, 2.8, 0.4]],
        dtype=torch.float64,
    )
    atomic_numbers = torch.tensor([6, 7, 8])
    src, dst = _directed_complete_edges(3)
    energy, forces, diagnostics = dense_mbd_teacher_energy_forces(
        positions,
        atomic_numbers,
        src,
        dst,
    )

    assert np.isfinite(energy)
    assert torch.isfinite(forces).all()
    assert diagnostics["minimum_eigenvalue"] > 0.0
    increment = three_fragment_increment(
        abc=energy,
        ab=_teacher_energy(positions[[0, 1]], atomic_numbers[[0, 1]]),
        ac=_teacher_energy(positions[[0, 2]], atomic_numbers[[0, 2]]),
        bc=_teacher_energy(positions[[1, 2]], atomic_numbers[[1, 2]]),
        a=_teacher_energy(positions[[0]], atomic_numbers[[0]]),
        b=_teacher_energy(positions[[1]], atomic_numbers[[1]]),
        c=_teacher_energy(positions[[2]], atomic_numbers[[2]]),
    )
    assert abs(increment) > 1.0e-9


def test_pairwise_c6_teacher_has_zero_three_body_increment():
    from mace_ictc.dispersion_delta import three_fragment_increment
    from mace_ictc.synthetic_mbd_delta import pairwise_c6_teacher_energy_forces

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [3.1, 0.2, 0.0], [1.3, 2.8, 0.4]],
        dtype=torch.float64,
    )
    atomic_numbers = torch.tensor([6, 7, 8])

    def energy(indices):
        subset_positions = positions[indices]
        subset_numbers = atomic_numbers[indices]
        src, dst = _directed_complete_edges(len(indices))
        value, _forces = pairwise_c6_teacher_energy_forces(
            subset_positions, subset_numbers, src, dst
        )
        return value

    increment = three_fragment_increment(
        abc=energy([0, 1, 2]),
        ab=energy([0, 1]),
        ac=energy([0, 2]),
        bc=energy([1, 2]),
        a=energy([0]),
        b=energy([1]),
        c=energy([2]),
    )

    assert increment == pytest.approx(0.0, abs=1.0e-12)


def test_dense_teacher_is_additive_for_disconnected_copies():
    from mace_ictc.synthetic_mbd_delta import dense_mbd_teacher_energy_forces

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64
    )
    atomic_numbers = torch.tensor([6, 8])
    src, dst = _directed_complete_edges(2)
    energy, forces, _ = dense_mbd_teacher_energy_forces(
        positions, atomic_numbers, src, dst
    )

    doubled_positions = torch.cat([positions, positions + torch.tensor([20.0, 0.0, 0.0])])
    doubled_numbers = torch.cat([atomic_numbers, atomic_numbers])
    doubled_src = torch.cat([src, src + 2])
    doubled_dst = torch.cat([dst, dst + 2])
    doubled_energy, doubled_forces, _ = dense_mbd_teacher_energy_forces(
        doubled_positions,
        doubled_numbers,
        doubled_src,
        doubled_dst,
    )

    assert doubled_energy == pytest.approx(2.0 * energy, abs=1.0e-11)
    assert torch.allclose(doubled_forces[:2], forces, atol=1.0e-11, rtol=1.0e-9)
    assert torch.allclose(doubled_forces[2:], forces, atol=1.0e-11, rtol=1.0e-9)


def test_build_synthetic_delta_h5_writes_strict_pairing_provenance(tmp_path):
    from mace_ictc.dispersion_delta import validate_paired_delta_h5
    from mace_ictc.synthetic_mbd_delta import build_synthetic_delta_h5

    source = tmp_path / "source.h5"
    output = tmp_path / "processed_train.h5"
    with h5py.File(source, "w") as h5:
        h5.attrs["explicit_dispersion_edges"] = True
        h5.attrs["dispersion_cutoff_A"] = 8.0
        group = h5.create_group("sample_0")
        group.create_dataset("pos", data=np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
        group.create_dataset("A", data=np.asarray([6, 8]))
        group.create_dataset("y", data=99.0)
        group.create_dataset("force", data=np.ones((2, 3)))
        group.create_dataset("cell", data=np.eye(3) * 100.0)
        group.create_dataset("edge_src", data=np.asarray([0, 1]))
        group.create_dataset("edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("edge_shifts", data=np.zeros((2, 3)))
        group.create_dataset("dispersion_edge_src", data=np.asarray([0, 1]))
        group.create_dataset("dispersion_edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("dispersion_edge_shifts", data=np.zeros((2, 3)))

    report = build_synthetic_delta_h5(source, output, frame_indices=[0])
    summary = validate_paired_delta_h5(
        output,
        expected_label_kind="synthetic-mbd",
        requested_cutoff=8.0,
        require_explicit_edges=True,
    )

    assert report["num_frames"] == 1
    assert summary.num_frames == 1
    assert summary.reference_backend == "dense-eigh"
    with h5py.File(output, "r") as h5:
        assert h5["sample_0"]["y"][()] != pytest.approx(99.0)
        assert np.isfinite(h5["sample_0"]["force"][:]).all()
        assert len(h5["sample_0"].attrs["paired_geometry_sha256"]) == 64


def test_synthetic_dataset_selection_is_deterministic_and_unique():
    module = _script_module("build_synthetic_mbd_delta.py")

    first = module.select_frame_indices(100, 12, seed=17)
    second = module.select_frame_indices(100, 12, seed=17)

    assert first == second
    assert len(first) == len(set(first)) == 12
    assert min(first) >= 0 and max(first) < 100


def test_size_series_disconnected_replication_has_no_cross_copy_edges():
    from mace_ictc.synthetic_mbd_delta import replicate_nonperiodic_system

    positions = np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    numbers = np.asarray([6, 8])
    src = np.asarray([0, 1])
    dst = np.asarray([1, 0])
    variant = replicate_nonperiodic_system(
        positions,
        numbers,
        base_edge_src=src,
        base_edge_dst=dst,
        copies=2,
        translation=np.asarray([20.0, 0.0, 0.0]),
        connect_copies=False,
        cutoff=8.0,
    )

    assert variant["positions"].shape == (4, 3)
    assert variant["cross_copy_edges"] == 0
    assert set(zip(variant["edge_src"], variant["edge_dst"])) == {
        (0, 1), (1, 0), (2, 3), (3, 2)
    }


def test_size_series_connected_replication_rebuilds_cross_copy_edges():
    from mace_ictc.synthetic_mbd_delta import replicate_nonperiodic_system

    positions = np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    numbers = np.asarray([6, 8])
    variant = replicate_nonperiodic_system(
        positions,
        numbers,
        base_edge_src=np.asarray([0, 1]),
        base_edge_dst=np.asarray([1, 0]),
        copies=2,
        translation=np.asarray([6.0, 0.0, 0.0]),
        connect_copies=True,
        cutoff=4.0,
    )

    assert variant["cross_copy_edges"] > 0
    assert any(
        (source < 2) != (destination < 2)
        for source, destination in zip(variant["edge_src"], variant["edge_dst"])
    )


def test_size_series_builder_separates_box_disconnected_and_connected_controls(tmp_path):
    module = _script_module("build_mbd_size_series.py")
    source = tmp_path / "source.h5"
    output = tmp_path / "series.h5"
    with h5py.File(source, "w") as h5:
        h5.attrs["explicit_dispersion_edges"] = True
        h5.attrs["dispersion_cutoff_A"] = 4.0
        group = h5.create_group("sample_0")
        group.create_dataset("pos", data=np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
        group.create_dataset("A", data=np.asarray([6, 8]))
        group.create_dataset("cell", data=np.eye(3) * 20.0)
        group.create_dataset("dispersion_edge_src", data=np.asarray([0, 1]))
        group.create_dataset("dispersion_edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("dispersion_edge_shifts", data=np.zeros((2, 3)))

    report = module.build_size_series(
        source,
        output,
        frame_index=0,
        regular_cutoff=2.5,
        dispersion_cutoff=4.0,
        axis=0,
        connected_gap=2.0,
        disconnected_margin=1.0,
        copies=(1, 2),
    )

    assert report["box_only_energy_spread_eV"] == pytest.approx(0.0, abs=1.0e-12)
    assert report["disconnected_additivity_max_abs_error_eV"] == pytest.approx(
        0.0, abs=1.0e-11
    )
    rows = {row["case_id"]: row for row in report["cases"]}
    assert rows["disconnected_2x"]["cross_copy_edges"] == 0
    assert rows["connected_2x"]["cross_copy_edges"] > 0
    assert rows["connected_2x"]["force_absolute_norm_eV_A"] >= 0.0
    assert "normalization_policy" in report


def test_three_body_gate_writes_nonzero_mbd_and_zero_pairwise_control(tmp_path):
    module = _script_module("build_mbd_three_body_gate.py")
    assert module.parse_atom_indices("0-2,4").tolist() == [0, 1, 2, 4]
    source = tmp_path / "source.h5"
    output = tmp_path / "three_body.h5"
    with h5py.File(source, "w") as h5:
        group = h5.create_group("sample_0")
        group.create_dataset(
            "pos",
            data=np.asarray([[0.0, 0.0, 0.0], [3.1, 0.2, 0.0], [1.3, 2.8, 0.4]]),
        )
        group.create_dataset("A", data=np.asarray([6, 7, 8]))
        group.create_dataset("cell", data=np.eye(3) * 20.0)

    report = module.build_three_body_gate(
        source,
        output,
        frame_index=0,
        fragment_a=np.asarray([0]),
        fragment_b=np.asarray([1]),
        fragment_c=np.asarray([2]),
        regular_cutoff=2.5,
        dispersion_cutoff=8.0,
    )

    assert abs(report["mbd_E3_eV"]) > 1.0e-9
    assert report["pairwise_c6_E3_eV"] == pytest.approx(0.0, abs=1.0e-12)
    assert report["pairwise_c6_force_E3_norm_eV_A"] == pytest.approx(
        0.0, abs=1.0e-12
    )
    assert len(report["cases"]) == 7
    assert report["strict_pairwise_short_range_isolation"]


def test_three_body_gate_rejects_fragments_inside_the_backbone_cutoff(tmp_path):
    module = _script_module("build_mbd_three_body_gate.py")
    source = tmp_path / "source.h5"
    output = tmp_path / "three_body.h5"
    with h5py.File(source, "w") as h5:
        group = h5.create_group("sample_0")
        group.create_dataset(
            "pos",
            data=np.asarray([[0.0, 0.0, 0.0], [3.1, 0.2, 0.0], [1.3, 2.8, 0.4]]),
        )
        group.create_dataset("A", data=np.asarray([6, 7, 8]))
        group.create_dataset("cell", data=np.eye(3) * 20.0)

    with pytest.raises(ValueError, match="outside the frozen-backbone cutoff"):
        module.build_three_body_gate(
            source,
            output,
            frame_index=0,
            fragment_a=np.asarray([0]),
            fragment_b=np.asarray([1]),
            fragment_c=np.asarray([2]),
            regular_cutoff=4.0,
            dispersion_cutoff=8.0,
        )
