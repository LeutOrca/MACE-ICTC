from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _coordinate_hash(positions: np.ndarray, atomic_numbers: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(atomic_numbers, dtype=np.int64).tobytes())
    digest.update(np.asarray(positions, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _write_delta_h5(path, *, geometry_hash: str | None = None) -> None:
    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    atomic_numbers = np.asarray([6, 6])
    with h5py.File(path, "w") as h5:
        h5.attrs["label_kind"] = "synthetic-mbd"
        h5.attrs["base_method"] = "frozen-dense-mbd-teacher-v1"
        h5.attrs["reference_method"] = "dense-mbd"
        h5.attrs["reference_backend"] = "dense-eigh"
        h5.attrs["reference_settings_sha256"] = "a" * 64
        h5.attrs["boundary_condition"] = "nonperiodic"
        h5.attrs["explicit_dispersion_edges"] = True
        h5.attrs["dispersion_cutoff_A"] = 8.0
        group = h5.create_group("mol_0")
        group.attrs["paired_geometry_sha256"] = geometry_hash or _coordinate_hash(
            positions, atomic_numbers
        )
        group.create_dataset("pos", data=positions)
        group.create_dataset("A", data=atomic_numbers)
        group.create_dataset("y", data=0.1)
        group.create_dataset("force", data=np.zeros((2, 3)))
        group.create_dataset("dispersion_edge_src", data=np.asarray([0, 1]))
        group.create_dataset("dispersion_edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("dispersion_edge_shifts", data=np.zeros((2, 3)))


def test_mode_spec_distinguishes_pairwise_isotropic_and_anisotropic_mbd():
    from mace_ictc.dispersion_delta import resolve_mode

    c6 = resolve_mode("c6", "edge_sparse")
    isotropic = resolve_mode("mbd-isotropic", "edge_sparse")
    anisotropic = resolve_mode("mbd-anisotropic", "pme_fft")

    assert c6.model_mode == "pairwise-c6"
    assert not c6.mbd_anisotropic
    assert isotropic.model_mode == "mbd-slq"
    assert not isotropic.mbd_anisotropic
    assert anisotropic.model_mode == "mbd-slq"
    assert anisotropic.mbd_anisotropic
    assert anisotropic.operator_backend == "pme_fft"


def test_pairwise_c6_rejects_mbd_only_pme_backend():
    from mace_ictc.dispersion_delta import resolve_mode

    with pytest.raises(ValueError, match="pme_fft is only valid for MBD"):
        resolve_mode("c6", "pme_fft")


def test_periodic_pme_backend_rejects_nonperiodic_synthetic_labels():
    from mace_ictc.dispersion_delta import validate_label_backend

    validate_label_backend("synthetic-mbd", "edge_sparse")
    validate_label_backend("vasp-mbd-rsscs", "pme_fft")
    with pytest.raises(ValueError, match="periodic research backend"):
        validate_label_backend("synthetic-mbd", "pme_fft")


def test_mbd_delta_provenance_accepts_complete_h5(tmp_path):
    from mace_ictc.dispersion_delta import validate_paired_delta_h5

    path = tmp_path / "processed_train.h5"
    _write_delta_h5(path)
    summary = validate_paired_delta_h5(
        path,
        expected_label_kind="synthetic-mbd",
        requested_cutoff=8.0,
        require_explicit_edges=True,
    )

    assert summary.num_frames == 1
    assert summary.boundary_condition == "nonperiodic"
    assert summary.energy_scale == pytest.approx(1.0e-8)
    assert summary.force_scale == pytest.approx(1.0e-8)


def test_mbd_delta_provenance_rejects_coordinate_hash_mismatch(tmp_path):
    from mace_ictc.dispersion_delta import validate_paired_delta_h5

    path = tmp_path / "processed_train.h5"
    _write_delta_h5(path, geometry_hash="0" * 64)

    with pytest.raises(ValueError, match="paired_geometry_sha256 does not match"):
        validate_paired_delta_h5(
            path,
            expected_label_kind="synthetic-mbd",
            requested_cutoff=8.0,
            require_explicit_edges=True,
        )


def test_periodic_geometry_hash_includes_cell_and_boundary_flags():
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    numbers = np.asarray([6, 6])
    first = periodic_geometry_sha256(positions, numbers, np.eye(3) * 10.0, [True] * 3)
    second = periodic_geometry_sha256(positions, numbers, np.eye(3) * 11.0, [True] * 3)
    nonperiodic = periodic_geometry_sha256(positions, numbers, np.eye(3) * 10.0, [False] * 3)

    assert first != second
    assert first != nonperiodic


def test_periodic_paired_delta_rejects_cell_hash_mismatch(tmp_path):
    from mace_ictc.dispersion_delta import (
        paired_geometry_sha256,
        periodic_geometry_sha256,
        validate_paired_delta_h5,
    )

    path = tmp_path / "processed_train.h5"
    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    numbers = np.asarray([6, 6])
    cell = np.eye(3) * 10.0
    with h5py.File(path, "w") as h5:
        h5.attrs["label_kind"] = "vasp-mbd-rsscs"
        h5.attrs["base_method"] = "PBE"
        h5.attrs["reference_method"] = "PBE+MBD@rsSCS"
        h5.attrs["reference_backend"] = "VASP-6.4.1"
        h5.attrs["reference_settings_sha256"] = "a" * 64
        h5.attrs["boundary_condition"] = "periodic"
        h5.attrs["explicit_dispersion_edges"] = True
        h5.attrs["dispersion_cutoff_A"] = 8.0
        group = h5.create_group("sample_0")
        group.create_dataset("pos", data=positions)
        group.create_dataset("A", data=numbers)
        group.create_dataset("cell", data=cell)
        group.create_dataset("y", data=0.0)
        group.create_dataset("force", data=np.zeros((2, 3)))
        group.create_dataset("dispersion_edge_src", data=np.asarray([0, 1]))
        group.create_dataset("dispersion_edge_dst", data=np.asarray([1, 0]))
        group.create_dataset("dispersion_edge_shifts", data=np.zeros((2, 3)))
        group.attrs["paired_geometry_sha256"] = paired_geometry_sha256(positions, numbers)
        group.attrs["periodic_geometry_sha256"] = periodic_geometry_sha256(
            positions, numbers, cell * 2.0, [True, True, True]
        )

    with pytest.raises(ValueError, match="periodic_geometry_sha256"):
        validate_paired_delta_h5(
            path,
            expected_label_kind="vasp-mbd-rsscs",
            requested_cutoff=8.0,
            require_explicit_edges=True,
        )


def test_mbd_delta_provenance_rejects_wrong_label_kind(tmp_path):
    from mace_ictc.dispersion_delta import validate_paired_delta_h5

    path = tmp_path / "processed_train.h5"
    _write_delta_h5(path)

    with pytest.raises(ValueError, match="label_kind"):
        validate_paired_delta_h5(
            path,
            expected_label_kind="vasp-mbd-rsscs",
            requested_cutoff=8.0,
            require_explicit_edges=True,
        )


def test_generic_training_parser_defaults_to_four_angstrom_backbone():
    module = _script_module("train_dispersion_delta.py")
    args = module.build_arg_parser().parse_args([
        "--data-dir", "data",
        "--backbone-checkpoint", "backbone.pth",
        "--label-kind", "synthetic-mbd",
    ])

    assert args.max_radius == pytest.approx(4.0)
    assert args.mode == "mbd-isotropic"
    assert args.mbd_operator_backend == "edge_sparse"
    assert not args.preflight_only


def test_paired_delta_parser_exposes_cueq_runtime_contract():
    module = _script_module("train_dispersion_delta.py")
    args = module.build_arg_parser().parse_args([
        "--data-dir", "data",
        "--backbone-checkpoint", "backbone.pth",
        "--label-kind", "synthetic-mbd",
        "--product-backend", "cueq",
        "--angular-basis", "e3nn",
        "--dtype", "float32",
    ])

    assert args.product_backend == "cueq"
    assert args.angular_basis == "e3nn"
    assert args.dtype == "float32"


def test_paired_delta_runtime_contract_is_fail_closed():
    module = _script_module("train_dispersion_delta.py")

    assert module.resolve_runtime_contract("cueq", "e3nn", "float32") is torch.float32
    assert module.resolve_runtime_contract("ictd-bridge-u", "ictd", "float64") is torch.float64
    with pytest.raises(ValueError, match="cueq requires angular_basis=e3nn"):
        module.resolve_runtime_contract("cueq", "ictd", "float32")
    with pytest.raises(ValueError, match="e3nn requires product_backend=cueq"):
        module.resolve_runtime_contract("ictd-bridge-u", "e3nn", "float32")


def test_paired_delta_runtime_contract_propagates_to_model_cli():
    module = _script_module("train_dispersion_delta.py")

    assert module.runtime_model_cli_args("cueq", "e3nn", "float32", "cuda") == [
        "--product-backend", "cueq",
        "--angular-basis", "e3nn",
        "--dtype", "float32",
        "--device", "cuda",
    ]


def test_prediction_reconstructs_recorded_runtime_contract():
    module = _script_module("predict_dispersion_delta.py")

    assert module._checkpoint_runtime_contract({}) == {
        "product_backend": "ictd-bridge-u",
        "angular_basis": "ictd",
        "dtype": "float64",
        "angular_basis_folded_in_state_dict": False,
    }
    checkpoint = {
        "training_hyperparameters": {
            "product_backend": "cueq",
            "angular_basis": "e3nn",
            "dtype": "float32",
            "angular_basis_folded_in_state_dict": True,
        }
    }
    assert module._checkpoint_runtime_contract(checkpoint) == {
        "product_backend": "cueq",
        "angular_basis": "e3nn",
        "dtype": "float32",
        "angular_basis_folded_in_state_dict": True,
    }


def test_backbone_load_gate_allows_only_new_dispersion_parameters():
    module = _script_module("train_dispersion_delta.py")

    module.validate_backbone_load_result(
        ["dispersion.term.alpha_head.weight", "dispersion.term.omega_head.weight"],
        [],
    )

    with pytest.raises(RuntimeError, match="non-dispersion missing"):
        module.validate_backbone_load_result(["interactions.0.weight"], [])

    with pytest.raises(RuntimeError, match="unexpected"):
        module.validate_backbone_load_result([], ["obsolete.weight"])


def test_generic_training_requires_the_preregistered_four_angstrom_backbone():
    module = _script_module("train_dispersion_delta.py")

    module.validate_required_backbone_cutoff(4.0, 4.0, enforce=True)
    module.validate_required_backbone_cutoff(3.0, 4.0, enforce=False)
    with pytest.raises(ValueError, match="3 A backbone is reserved"):
        module.validate_required_backbone_cutoff(3.0, 4.0, enforce=True)


def test_mbd_label_kind_selects_the_required_boundary_condition():
    module = _script_module("train_dispersion_delta.py")

    assert module.boundary_for_label_kind("synthetic-mbd") == "nonperiodic"
    assert module.boundary_for_label_kind("vasp-mbd-rsscs") == "periodic"


def test_legacy_d3_entry_keeps_old_defaults_and_mbd_alias():
    module = _script_module("train_dispersion_d3_delta.py")
    args = module.build_arg_parser(legacy_d3=True).parse_args([
        "--data-dir", "data",
        "--backbone-checkpoint", "backbone.pth",
        "--mode", "mbd",
    ])

    assert args.label_kind == "d3-bj"
    assert args.max_radius == pytest.approx(3.0)
    assert module.normalize_mode(args.mode) == "mbd-isotropic"


@pytest.mark.parametrize(
    "filename,legacy_d3",
    [("train_dispersion_delta.py", False), ("train_dispersion_d3_delta.py", True)],
)
def test_training_entry_help_exits_cleanly(filename, legacy_d3):
    module = _script_module(filename)
    with pytest.raises(SystemExit) as exc:
        if legacy_d3:
            module.main(["--help"], legacy_d3=True)
        else:
            module.main(["--help"])
    assert exc.value.code == 0


def test_monitored_builder_preserves_pme_numerical_settings(monkeypatch):
    from mace_ictc.cli.train import build_arg_parser
    from mace_ictc.cli import train_mbd_monitor

    captured = {}

    class FakeModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def to(self, **_kwargs):
            return self

    monkeypatch.setattr(train_mbd_monitor, "PureCartesianICTDFix", FakeModel)
    args = build_arg_parser().parse_args([
        "--data-dir", "unused",
        "--long-range-dispersion-mode", "mbd-slq",
        "--mbd-operator-backend", "pme_fft",
        "--mbd-pme-mesh-size", "18",
        "--mbd-pme-assignment", "pcs",
        "--mbd-pme-k-norm-floor", "2e-6",
        "--mbd-pme-assignment-window-floor", "3e-6",
        "--mbd-pme-ewald-alpha-prefactor", "6.5",
    ])

    train_mbd_monitor.build_model_from_args(
        args,
        device="cpu",
        dtype=torch.float64,
        ann=4.0,
        scale=1.0,
        shift=0.0,
        atomic_numbers=[6],
    )

    assert captured["mbd_pme_mesh_size"] == 18
    assert captured["mbd_pme_assignment"] == "pcs"
    assert captured["mbd_pme_k_norm_floor"] == pytest.approx(2.0e-6)
    assert captured["mbd_pme_assignment_window_floor"] == pytest.approx(3.0e-6)
    assert captured["mbd_pme_ewald_alpha_prefactor"] == pytest.approx(6.5)


def test_three_fragment_increment_is_zero_for_pairwise_energy_and_nonzero_for_mbd():
    from mace_ictc.dispersion_delta import three_fragment_increment

    singles = {"a": 1.0, "b": 2.0, "c": 3.0}
    pairs = {"ab": 1.0 + 2.0 - 0.2, "ac": 1.0 + 3.0 - 0.3, "bc": 2.0 + 3.0 - 0.4}
    pairwise_abc = sum(singles.values()) - 0.2 - 0.3 - 0.4

    assert three_fragment_increment(
        abc=pairwise_abc,
        ab=pairs["ab"],
        ac=pairs["ac"],
        bc=pairs["bc"],
        a=singles["a"],
        b=singles["b"],
        c=singles["c"],
    ) == pytest.approx(0.0)
    assert three_fragment_increment(
        abc=pairwise_abc - 0.7,
        ab=pairs["ab"],
        ac=pairs["ac"],
        bc=pairs["bc"],
        a=singles["a"],
        b=singles["b"],
        c=singles["c"],
    ) == pytest.approx(-0.7)


def test_response_statistics_keep_norm_ratio_and_direction_separate():
    from mace_ictc.dispersion_delta import response_statistics

    reference = np.asarray([1.0, -2.0, 3.0, -4.0])
    prediction = 0.75 * reference
    stats = response_statistics(prediction, reference)

    assert stats["response_reference_ratio"] == pytest.approx(0.75)
    assert stats["response_cosine"] == pytest.approx(1.0)
    assert stats["direction_rate"] == pytest.approx(1.0)
    assert stats["spearman"] == pytest.approx(1.0)
    assert stats["prediction_norm"] == pytest.approx(0.75 * stats["reference_norm"])


def test_response_statistics_rejects_shape_mismatch():
    from mace_ictc.dispersion_delta import response_statistics

    with pytest.raises(ValueError, match="same shape"):
        response_statistics(np.zeros(3), np.zeros(4))


def test_paired_bootstrap_reports_candidate_error_improvement():
    from mace_ictc.dispersion_delta import paired_bootstrap_error_improvement

    reference = np.linspace(-2.0, 2.0, 40)
    baseline = reference + 0.8
    candidate = reference + 0.1
    result = paired_bootstrap_error_improvement(
        candidate,
        baseline,
        reference,
        n_resamples=400,
        seed=7,
    )

    assert result["mean_absolute_error_improvement"] == pytest.approx(0.7)
    assert result["ci95_low"] > 0.0
    assert result["n_samples"] == 40


def test_paired_bootstrap_resamples_systems_not_force_components():
    from mace_ictc.dispersion_delta import paired_bootstrap_error_improvement

    reference = np.zeros((4, 2, 3))
    baseline = np.ones_like(reference)
    candidate = np.asarray([0.1, 0.2, 0.3, 0.4])[:, None, None] * np.ones_like(reference)
    result = paired_bootstrap_error_improvement(
        candidate, baseline, reference, n_resamples=100, seed=4
    )

    assert result["n_samples"] == 4
    assert result["n_values"] == 24


def test_paired_bootstrap_rejects_too_few_independent_systems():
    from mace_ictc.dispersion_delta import paired_bootstrap_error_improvement

    with pytest.raises(ValueError, match="independent systems"):
        paired_bootstrap_error_improvement(
            np.zeros((1, 4, 3)),
            np.ones((1, 4, 3)),
            np.zeros((1, 4, 3)),
            n_resamples=20,
        )


def test_graphene_layer_normal_force_is_antisymmetric():
    module = _script_module("predict_dispersion_delta.py")
    positions = np.asarray([[0.0, 0.0, -2.0], [1.0, 0.0, -2.0],
                            [0.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    forces = np.asarray([[0.0, 0.0, -0.2], [0.0, 0.0, -0.4],
                         [0.0, 0.0, 0.6], [0.0, 0.0, 0.2]])

    assert module.layer_normal_force(positions, forces) == pytest.approx(0.35)


def test_checkpoint_reconstruction_uses_recorded_pme_backend_and_anisotropy():
    from mace_ictc.dispersion_delta import checkpoint_dispersion_spec

    checkpoint = {
        "training_hyperparameters": {
            "dispersion_comparison_mode": "mbd-anisotropic",
            "mbd_operator_backend": "pme_fft",
            "mbd_anisotropic_polarizability": True,
            "mbd_pme_mesh_size": 24,
            "mbd_pme_assignment": "pcs",
        }
    }
    spec = checkpoint_dispersion_spec(checkpoint, "anisotropic_mbd")

    assert spec.requested_mode == "mbd-anisotropic"
    assert spec.operator_backend == "pme_fft"
    assert spec.mbd_anisotropic
    assert spec.pme_mesh_size == 24
    assert spec.pme_assignment == "pcs"


def test_checkpoint_reconstruction_rejects_requested_mode_mismatch():
    from mace_ictc.dispersion_delta import checkpoint_dispersion_spec

    checkpoint = {
        "training_hyperparameters": {
            "dispersion_comparison_mode": "mbd-isotropic",
        }
    }
    with pytest.raises(ValueError, match="requested model"):
        checkpoint_dispersion_spec(checkpoint, "pairwise_c6")


def test_generic_training_reuses_backbone_normalization_from_checkpoint():
    module = _script_module("train_dispersion_d3_delta.py")
    checkpoint = {
        "model_hyperparameters": {
            "avg_num_neighbors": 13.25,
            "energy_output_scale": 27.5,
            "energy_output_shift": 767.0,
        }
    }

    average_neighbors, scale, shift = module.resolve_backbone_normalization(
        checkpoint,
        fallback_h5="must-not-be-read.h5",
        strict=True,
    )

    assert average_neighbors == pytest.approx(13.25)
    assert scale == pytest.approx(27.5)
    assert shift == pytest.approx(767.0)


def test_generic_training_requires_checkpoint_normalization_metadata():
    module = _script_module("train_dispersion_d3_delta.py")

    with pytest.raises(ValueError, match="normalization metadata"):
        module.resolve_backbone_normalization(
            {"model_hyperparameters": {}},
            fallback_h5="must-not-be-read.h5",
            strict=True,
        )


def test_response_gate_keeps_normalized_metrics_separate_from_absolute_norm():
    from mace_ictc.dispersion_delta_eval import response_gate

    passing = {
        "response_reference_ratio": 1.1,
        "response_cosine": 0.92,
        "direction_rate": 0.95,
        "spearman": 0.88,
        "prediction_norm": 999.0,
    }
    failing = dict(passing, response_reference_ratio=3.0)

    assert response_gate(passing)["pass"]
    assert not response_gate(failing)["pass"]


def test_ordinary_force_gate_limits_relative_rmse_degradation_to_two_percent():
    from mace_ictc.dispersion_delta_eval import ordinary_force_gate

    reference = np.zeros((10, 3))
    backbone = np.ones((10, 3))

    assert ordinary_force_gate(backbone * 1.01, backbone, reference)["pass"]
    assert not ordinary_force_gate(backbone * 1.03, backbone, reference)["pass"]


def test_anisotropic_upgrade_requires_every_seed_and_twenty_percent_median_gain():
    from mace_ictc.dispersion_delta_eval import anisotropic_upgrade_gate

    assert anisotropic_upgrade_gate([1.0, 1.1, 0.9], [0.75, 0.8, 0.7])["pass"]
    assert not anisotropic_upgrade_gate([1.0, 1.1, 0.9], [0.75, 1.2, 0.7])["pass"]


def test_size_effect_gate_requires_matched_controls_and_normalized_improvement():
    from mace_ictc.dispersion_delta_eval import size_effect_gate

    baseline = {
        "response_reference_ratio": np.asarray([0.20, 0.25, 0.30]),
        "response_cosine": np.asarray([0.45, 0.50, 0.55]),
        "E3_error": np.asarray([0.8, 0.7, 0.9]),
        "absolute_response_norm": np.asarray([1.0, 1.0, 1.0]),
    }
    connected = {
        "response_reference_ratio": np.asarray([0.85, 0.90, 0.95]),
        "response_cosine": np.asarray([0.88, 0.90, 0.92]),
        "E3_error": np.asarray([0.2, 0.1, 0.2]),
        "absolute_response_norm": np.asarray([100.0, 100.0, 100.0]),
    }
    passing = size_effect_gate(
        baseline,
        connected,
        atom_exposure_matched=True,
        optimizer_updates_matched=True,
        connected_series_kind="continuous-coupled-fixed-gap",
        n_resamples=200,
        seed=9,
    )
    unmatched = size_effect_gate(
        baseline,
        connected,
        atom_exposure_matched=False,
        optimizer_updates_matched=True,
        connected_series_kind="continuous-coupled-fixed-gap",
        n_resamples=200,
        seed=9,
    )

    assert passing["pass"]
    assert not passing["absolute_norm_used_for_gate"]
    assert not unmatched["pass"]


def test_numerical_diagnostics_gate_requires_all_mbd_safeguards():
    from mace_ictc.dispersion_delta_eval import numerical_diagnostics_gate

    diagnostics = {
        "rho_M": 0.75,
        "minimum_eigenvalue": 0.2,
        "pd_guard_triggered": 0,
        "slq_relative_error": 0.01,
        "force_fd_max_abs_error": 5.0e-5,
        "rotation_covariance_max_abs_error": 5.0e-7,
        "translation_covariance_max_abs_error": 5.0e-7,
    }

    assert numerical_diagnostics_gate(diagnostics)["pass"]
    assert not numerical_diagnostics_gate(
        dict(diagnostics, pd_guard_triggered=1)
    )["pass"]


def test_prediction_manifest_evaluator_compares_mbd_to_explicit_c6_baseline(tmp_path):
    module = _script_module("evaluate_dispersion_delta_predictions.py")
    reference = tmp_path / "reference.npz"
    backbone = tmp_path / "backbone.npz"
    c6 = tmp_path / "c6.npz"
    iso = tmp_path / "iso.npz"
    common_reference = {
        "response_force": np.asarray([1.0, 2.0, 3.0, 4.0]),
        "ordinary_force": np.zeros(4),
        "E3": np.ones(8),
        "three_body_force": np.ones(8),
        "layer_normal_force": np.ones(8),
    }
    np.savez(reference, **common_reference)
    np.savez(backbone, response_force=np.zeros(4), ordinary_force=np.zeros(4))
    np.savez(
        c6,
        response_force=common_reference["response_force"] * 0.6,
        ordinary_force=np.zeros(4),
        E3=np.zeros(8),
        three_body_force=np.zeros(8),
        layer_normal_force=np.zeros(8),
    )
    np.savez(
        iso,
        response_force=common_reference["response_force"],
        ordinary_force=np.zeros(4),
        E3=np.ones(8),
        three_body_force=np.ones(8),
        layer_normal_force=np.ones(8),
        direction_sensitive_error=np.asarray([0.8]),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "mace-ictc-mbd-comparison-manifest-v1",
        "reference": reference.name,
        "models": [
            {"name": "backbone", "family": "backbone", "path": backbone.name},
            {"name": "c6_seed0", "family": "c6", "seed": 0, "path": c6.name},
            {
                "name": "iso_seed0", "family": "mbd-isotropic", "seed": 0,
                "path": iso.name, "c6_baseline": "c6_seed0",
            },
        ],
    }))

    report = module.evaluate_manifest(manifest, n_resamples=100)

    assert report["models"]["iso_seed0"]["response_force"]["gate"]["pass"]
    assert report["models"]["iso_seed0"]["mbd_specificity"]["pass"]
