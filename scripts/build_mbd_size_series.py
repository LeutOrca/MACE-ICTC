#!/usr/bin/env python3
"""Build the three nonperiodic size controls for MBD identifiability.

The output is an evaluation dataset, not a claim of physical fidelity.  It
separates box-only changes, exactly disconnected replicas, and continuously
coupled replicas.  Every case carries dense-teacher labels and normalization
metadata so an increased absolute norm cannot by itself pass the size gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from mace_ictc.dispersion_delta import paired_geometry_sha256
from mace_ictc.synthetic_mbd_delta import (
    _teacher_settings,
    dense_mbd_teacher_energy_forces,
    directed_cutoff_edges,
    replicate_nonperiodic_system,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sorted_keys(handle: h5py.File) -> list[str]:
    return sorted(handle.keys(), key=lambda value: int(value.rsplit("_", 1)[-1]))


def _copy_cell_for_series(cell: np.ndarray, *, axis: int, extent_factor: float) -> np.ndarray:
    result = np.asarray(cell, dtype=np.float64).reshape(3, 3).copy()
    result[axis] *= float(extent_factor)
    return result


def _write_case(
    output: h5py.File,
    name: str,
    *,
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    cell: np.ndarray,
    regular_cutoff: float,
    dispersion_edge_src: np.ndarray,
    dispersion_edge_dst: np.ndarray,
    series_kind: str,
    copies: int,
    cross_copy_edges: int,
) -> dict:
    regular_src, regular_dst = directed_cutoff_edges(positions, regular_cutoff)
    energy, forces, diagnostics = dense_mbd_teacher_energy_forces(
        torch.from_numpy(np.asarray(positions, dtype=np.float64)),
        torch.from_numpy(np.asarray(atomic_numbers, dtype=np.int64)),
        torch.from_numpy(np.asarray(dispersion_edge_src, dtype=np.int64)),
        torch.from_numpy(np.asarray(dispersion_edge_dst, dtype=np.int64)),
    )
    group = output.create_group(name)
    group.create_dataset("pos", data=np.asarray(positions, dtype=np.float64))
    group.create_dataset("A", data=np.asarray(atomic_numbers, dtype=np.int64))
    group.create_dataset("cell", data=np.asarray(cell, dtype=np.float64))
    group.create_dataset("y", data=float(energy) / len(atomic_numbers))
    group.create_dataset("force", data=forces.cpu().numpy())
    group.create_dataset("stress", data=np.zeros(6, dtype=np.float64))
    group.create_dataset("edge_src", data=regular_src)
    group.create_dataset("edge_dst", data=regular_dst)
    group.create_dataset("edge_shifts", data=np.zeros((len(regular_src), 3)))
    group.create_dataset("dispersion_edge_src", data=dispersion_edge_src)
    group.create_dataset("dispersion_edge_dst", data=dispersion_edge_dst)
    group.create_dataset(
        "dispersion_edge_shifts", data=np.zeros((len(dispersion_edge_src), 3))
    )
    group.attrs["paired_geometry_sha256"] = paired_geometry_sha256(
        positions, atomic_numbers
    )
    group.attrs["series_kind"] = series_kind
    group.attrs["copies"] = int(copies)
    group.attrs["cross_copy_edges"] = int(cross_copy_edges)
    group.attrs["recommended_sampling_weight"] = 1.0 / float(copies)
    force_array = forces.cpu().numpy()
    return {
        "case_id": name,
        "series_kind": series_kind,
        "copies": int(copies),
        "num_atoms": int(len(atomic_numbers)),
        "cross_copy_edges": int(cross_copy_edges),
        "energy_eV": float(energy),
        "energy_eV_per_atom": float(energy) / len(atomic_numbers),
        "force_absolute_norm_eV_A": float(np.linalg.norm(force_array)),
        "force_rms_per_component_eV_A": float(np.sqrt(np.mean(force_array**2))),
        "recommended_sampling_weight": 1.0 / float(copies),
        "minimum_eigenvalue": diagnostics["minimum_eigenvalue"],
        "rho_M": diagnostics["rho_M"],
        "pd_guard_triggered": diagnostics["pd_guard_triggered"],
    }


def build_size_series(
    source_h5: Path,
    output_h5: Path,
    *,
    frame_index: int,
    regular_cutoff: float,
    dispersion_cutoff: float,
    axis: int,
    connected_gap: float,
    disconnected_margin: float,
    copies: tuple[int, ...] = (1, 2, 4),
) -> dict:
    if output_h5.exists():
        raise FileExistsError(f"refusing to overwrite size-series H5: {output_h5}")
    if axis not in {0, 1, 2}:
        raise ValueError("axis must be 0, 1, or 2")
    if not copies or min(copies) < 1 or len(set(copies)) != len(copies):
        raise ValueError("copies must be unique positive integers")
    if connected_gap <= 0.0 or disconnected_margin <= 0.0:
        raise ValueError("replica gaps must be positive")
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    partial = output_h5.with_suffix(output_h5.suffix + ".part")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial size series: {partial}")

    with h5py.File(source_h5, "r") as source:
        keys = _sorted_keys(source)
        if frame_index < 0 or frame_index >= len(keys):
            raise IndexError(f"frame_index outside [0, {len(keys) - 1}]")
        if not bool(source.attrs.get("explicit_dispersion_edges", False)):
            raise ValueError("source H5 lacks explicit dispersion edges")
        actual_cutoff = float(source.attrs.get("dispersion_cutoff_A", 0.0))
        if abs(actual_cutoff - dispersion_cutoff) > 1.0e-9:
            raise ValueError(
                f"source dispersion_cutoff_A={actual_cutoff}, expected {dispersion_cutoff}"
            )
        group = source[keys[frame_index]]
        positions = np.asarray(group["pos"][:], dtype=np.float64)
        atomic_numbers = np.asarray(group["A"][:], dtype=np.int64).reshape(-1)
        cell = np.asarray(group["cell"][:], dtype=np.float64).reshape(3, 3)
        base_disp_src = np.asarray(group["dispersion_edge_src"][:], dtype=np.int64)
        base_disp_dst = np.asarray(group["dispersion_edge_dst"][:], dtype=np.int64)
        shifts = np.asarray(group["dispersion_edge_shifts"][:], dtype=np.float64)
        if not np.allclose(shifts, 0.0, atol=1.0e-12, rtol=0.0):
            raise ValueError("size gate requires a nonperiodic source graph with zero shifts")

    span = float(np.ptp(positions[:, axis]))
    connected_translation = np.zeros(3)
    connected_translation[axis] = span + float(connected_gap)
    disconnected_translation = np.zeros(3)
    disconnected_translation[axis] = span + float(dispersion_cutoff) + float(disconnected_margin)
    settings = _teacher_settings(dispersion_cutoff)
    settings_json = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    settings_hash = hashlib.sha256(settings_json.encode()).hexdigest()
    reports: list[dict] = []
    try:
        with h5py.File(partial, "w") as output:
            output.attrs["label_kind"] = "synthetic-mbd"
            output.attrs["base_method"] = "no-dispersion"
            output.attrs["reference_method"] = "dense-qho-mbd-teacher-v1"
            output.attrs["reference_backend"] = "dense-eigh"
            output.attrs["reference_settings_sha256"] = settings_hash
            output.attrs["reference_settings_json"] = settings_json
            output.attrs["boundary_condition"] = "nonperiodic"
            output.attrs["explicit_dispersion_edges"] = True
            output.attrs["regular_cutoff_A"] = float(regular_cutoff)
            output.attrs["dispersion_cutoff_A"] = float(dispersion_cutoff)
            output.attrs["source_h5_sha256"] = _sha256(source_h5)
            output.attrs["normalization_gate"] = (
                "use response/reference, cosine, E3, or per-component metrics; "
                "absolute norm alone cannot pass"
            )

            for box_factor in copies:
                reports.append(_write_case(
                    output,
                    f"box_{box_factor}x",
                    positions=positions,
                    atomic_numbers=atomic_numbers,
                    cell=cell * float(box_factor),
                    regular_cutoff=regular_cutoff,
                    dispersion_edge_src=base_disp_src,
                    dispersion_edge_dst=base_disp_dst,
                    series_kind="box-only-fixed-coordinates",
                    copies=1,
                    cross_copy_edges=0,
                ))

            for count in copies:
                disconnected = replicate_nonperiodic_system(
                    positions,
                    atomic_numbers,
                    base_edge_src=base_disp_src,
                    base_edge_dst=base_disp_dst,
                    copies=count,
                    translation=disconnected_translation,
                    connect_copies=False,
                    cutoff=dispersion_cutoff,
                )
                reports.append(_write_case(
                    output,
                    f"disconnected_{count}x",
                    positions=disconnected["positions"],
                    atomic_numbers=disconnected["atomic_numbers"],
                    cell=_copy_cell_for_series(cell, axis=axis, extent_factor=count),
                    regular_cutoff=regular_cutoff,
                    dispersion_edge_src=disconnected["edge_src"],
                    dispersion_edge_dst=disconnected["edge_dst"],
                    series_kind="disconnected-block-diagonal",
                    copies=count,
                    cross_copy_edges=disconnected["cross_copy_edges"],
                ))

            for count in copies:
                connected = replicate_nonperiodic_system(
                    positions,
                    atomic_numbers,
                    base_edge_src=base_disp_src,
                    base_edge_dst=base_disp_dst,
                    copies=count,
                    translation=connected_translation,
                    connect_copies=True,
                    cutoff=dispersion_cutoff,
                )
                if count > 1 and int(connected["cross_copy_edges"]) == 0:
                    raise ValueError(
                        "connected replica has no cross-copy edges; reduce --connected-gap "
                        "or choose another --axis"
                    )
                reports.append(_write_case(
                    output,
                    f"connected_{count}x",
                    positions=connected["positions"],
                    atomic_numbers=connected["atomic_numbers"],
                    cell=_copy_cell_for_series(cell, axis=axis, extent_factor=count),
                    regular_cutoff=regular_cutoff,
                    dispersion_edge_src=connected["edge_src"],
                    dispersion_edge_dst=connected["edge_dst"],
                    series_kind="continuous-coupled-fixed-gap",
                    copies=count,
                    cross_copy_edges=connected["cross_copy_edges"],
                ))
        partial.replace(output_h5)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    by_id = {row["case_id"]: row for row in reports}
    base_energy = by_id["disconnected_1x"]["energy_eV"]
    box_energy_spread = max(row["energy_eV"] for row in reports if row["series_kind"].startswith("box")) - min(
        row["energy_eV"] for row in reports if row["series_kind"].startswith("box")
    )
    disconnected_additivity_error = max(
        abs(by_id[f"disconnected_{count}x"]["energy_eV"] - count * base_energy)
        for count in copies
    )
    return {
        "schema": "mace-ictc-mbd-size-series-v1",
        "purpose": "nonperiodic size identifiability control; not a physical reference",
        "source_h5": str(source_h5),
        "source_h5_sha256": _sha256(source_h5),
        "source_frame_index": int(frame_index),
        "output_h5": str(output_h5),
        "output_h5_sha256": _sha256(output_h5),
        "axis": int(axis),
        "connected_gap_A": float(connected_gap),
        "disconnected_margin_A": float(disconnected_margin),
        "copies": list(copies),
        "box_only_energy_spread_eV": float(box_energy_spread),
        "disconnected_additivity_max_abs_error_eV": float(disconnected_additivity_error),
        "normalization_policy": (
            "fixed total atom exposure and optimizer updates; gate only normalized "
            "response/reference, cosine, or E3, never absolute norm"
        ),
        "cases": reports,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--regular-cutoff", type=float, default=4.0)
    parser.add_argument("--dispersion-cutoff", type=float, default=8.0)
    parser.add_argument("--axis", choices=["x", "y", "z"], default="x")
    parser.add_argument("--connected-gap", type=float, default=3.4)
    parser.add_argument("--disconnected-margin", type=float, default=2.0)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_size_series(
        args.source_h5,
        args.output_dir / "mbd_size_series.h5",
        frame_index=args.frame_index,
        regular_cutoff=args.regular_cutoff,
        dispersion_cutoff=args.dispersion_cutoff,
        axis={"x": 0, "y": 1, "z": 2}[args.axis],
        connected_gap=args.connected_gap,
        disconnected_margin=args.disconnected_margin,
    )
    (args.output_dir / "size_series_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "cases": len(report["cases"]),
        "box_only_energy_spread_eV": report["box_only_energy_spread_eV"],
        "disconnected_additivity_max_abs_error_eV": report[
            "disconnected_additivity_max_abs_error_eV"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
