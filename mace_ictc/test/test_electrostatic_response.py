from __future__ import annotations

import numpy as np

from mace_ictc.evaluation.electrostatic_response import (
    summarize_electrostatic_response,
    summarize_electrostatic_sources,
)


def test_response_summary_isolates_the_additive_long_range_head():
    reference_energy = np.asarray([-10.0, -20.0])
    total_energy = np.asarray([-9.8, -20.2])
    backbone_energy = np.asarray([-9.5, -20.5])
    atom_counts = np.asarray([2, 4])
    reference_force = np.asarray([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    backbone_force = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    total_force = np.asarray([[1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])

    summary = summarize_electrostatic_response(
        reference_energy=reference_energy,
        reference_force=reference_force,
        total_energy=total_energy,
        total_force=total_force,
        backbone_energy=backbone_energy,
        backbone_force=backbone_force,
        atom_counts=atom_counts,
    )

    np.testing.assert_allclose(summary["long_range"]["force_rms"], np.sqrt(1.0 / 12.0))
    np.testing.assert_allclose(summary["long_range"]["force_norm_over_reference"], 0.25)
    np.testing.assert_allclose(summary["long_range"]["force_norm_over_total"], 1.0 / 3.0)
    np.testing.assert_allclose(summary["long_range"]["cosine_with_backbone_residual"], 1.0)
    assert summary["ablation_delta"]["force_rmse_backbone_minus_total"] > 0.0
    assert summary["ablation_delta"]["energy_rmse_per_atom_backbone_minus_total"] > 0.0
    assert summary["finite"] is True


def test_source_summary_reports_charge_conservation_and_multipole_scales():
    monopole = np.asarray([0.6, -0.6, 0.2, -0.2])
    batch = np.asarray([0, 0, 1, 1])
    target_charge = np.asarray([0.0, 0.0])
    dipole = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 4.0]]
    )
    quadrupole = np.stack([np.eye(3) * value for value in (1.0, 2.0, 3.0, 4.0)])

    summary = summarize_electrostatic_sources(
        monopole=monopole,
        batch=batch,
        total_charge=target_charge,
        dipole=dipole,
        quadrupole=quadrupole,
        multipole_gate=0.125,
    )

    assert summary["charge_residual"]["max_abs"] == 0.0
    np.testing.assert_allclose(summary["monopole"]["rms"], np.sqrt(0.2))
    np.testing.assert_allclose(summary["dipole_norm"]["max"], 4.0)
    np.testing.assert_allclose(summary["quadrupole_frobenius_norm"]["min"], np.sqrt(3.0))
    assert summary["multipole_gate"] == 0.125
    assert summary["finite"] is True
