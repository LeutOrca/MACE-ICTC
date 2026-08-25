#!/usr/bin/env python3
"""Materialize the seven structures needed for an auditable MBD E3 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from mace_ictc.dispersion_delta import paired_geometry_sha256, three_fragment_increment
from mace_ictc.synthetic_mbd_delta import (
    _teacher_settings,
    dense_mbd_teacher_energy_forces,
    directed_cutoff_edges,
    pairwise_c6_teacher_energy_forces,
)


def parse_atom_indices(value: str) -> np.ndarray:
    """Parse a zero-based list such as ``0-4,8,10-12``."""

    indices: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            raise argparse.ArgumentTypeError("empty atom-index token")
        if "-" in token:
            first_text, last_text = token.split("-", 1)
            first, last = int(first_text), int(last_text)
            if first < 0 or last < first:
                raise argparse.ArgumentTypeError(f"invalid atom-index range: {token!r}")
            indices.extend(range(first, last + 1))
        else:
            index = int(token)
            if index < 0:
                raise argparse.ArgumentTypeError("atom indices must be nonnegative")
            indices.append(index)
    if not indices or len(indices) != len(set(indices)):
        raise argparse.ArgumentTypeError("atom indices must be non-empty and unique")
    return np.asarray(indices, dtype=np.int64)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _full_force(subset_force: np.ndarray, subset: np.ndarray, num_atoms: int) -> np.ndarray:
    result = np.zeros((num_atoms, 3), dtype=np.float64)
    result[subset] = subset_force
    return result


def _minimum_fragment_distance(
    positions: np.ndarray, first: np.ndarray, second: np.ndarray
) -> float:
    vectors = positions[first][:, None, :] - positions[second][None, :, :]
    return float(np.linalg.norm(vectors, axis=-1).min())


def build_three_body_gate(
    source_h5: Path,
    output_h5: Path,
    *,
    frame_index: int,
    fragment_a: np.ndarray,
    fragment_b: np.ndarray,
    fragment_c: np.ndarray,
    regular_cutoff: float,
    dispersion_cutoff: float,
) -> dict:
    if output_h5.exists():
        raise FileExistsError(f"refusing to overwrite three-body gate: {output_h5}")
    fragments = {
        "a": np.asarray(fragment_a, dtype=np.int64),
        "b": np.asarray(fragment_b, dtype=np.int64),
        "c": np.asarray(fragment_c, dtype=np.int64),
    }
    if any(values.ndim != 1 or values.size == 0 for values in fragments.values()):
        raise ValueError("all three fragments must be non-empty index vectors")
    concatenated = np.concatenate(list(fragments.values()))
    if len(concatenated) != len(np.unique(concatenated)):
        raise ValueError("fragment atom indices must be mutually disjoint")

    with h5py.File(source_h5, "r") as source:
        keys = sorted(source.keys(), key=lambda value: int(value.rsplit("_", 1)[-1]))
        if frame_index < 0 or frame_index >= len(keys):
            raise IndexError(f"frame_index outside [0, {len(keys) - 1}]")
        group = source[keys[frame_index]]
        positions = np.asarray(group["pos"][:], dtype=np.float64)
        atomic_numbers = np.asarray(group["A"][:], dtype=np.int64).reshape(-1)
        cell = np.asarray(group["cell"][:], dtype=np.float64).reshape(3, 3)
    if int(concatenated.max()) >= len(atomic_numbers):
        raise IndexError("fragment index is outside the selected frame")
    fragment_distances = {
        "ab": _minimum_fragment_distance(positions, fragments["a"], fragments["b"]),
        "ac": _minimum_fragment_distance(positions, fragments["a"], fragments["c"]),
        "bc": _minimum_fragment_distance(positions, fragments["b"], fragments["c"]),
    }
    short_range_overlap = {
        name: distance <= regular_cutoff + 1.0e-9
        for name, distance in fragment_distances.items()
    }
    dispersion_disconnect = {
        name: distance >= dispersion_cutoff - 1.0e-9
        for name, distance in fragment_distances.items()
    }
    if any(short_range_overlap.values()):
        raise ValueError(
            "three-body fragments must be mutually outside the frozen-backbone "
            f"cutoff ({regular_cutoff} A); distances={fragment_distances}"
        )
    if any(dispersion_disconnect.values()):
        raise ValueError(
            "all fragment pairs must remain coupled inside the dispersion cutoff "
            f"({dispersion_cutoff} A); distances={fragment_distances}"
        )

    combinations = {
        "a": fragments["a"],
        "b": fragments["b"],
        "c": fragments["c"],
        "ab": np.concatenate([fragments["a"], fragments["b"]]),
        "ac": np.concatenate([fragments["a"], fragments["c"]]),
        "bc": np.concatenate([fragments["b"], fragments["c"]]),
        "abc": np.concatenate([fragments["a"], fragments["b"], fragments["c"]]),
    }
    settings = _teacher_settings(dispersion_cutoff)
    settings_json = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    settings_hash = hashlib.sha256(settings_json.encode()).hexdigest()
    mbd_energy: dict[str, float] = {}
    mbd_force: dict[str, np.ndarray] = {}
    c6_energy: dict[str, float] = {}
    c6_force: dict[str, np.ndarray] = {}
    cases: list[dict] = []
    partial = output_h5.with_suffix(output_h5.suffix + ".part")
    output_h5.parent.mkdir(parents=True, exist_ok=True)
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
            output.attrs["source_num_atoms"] = int(len(atomic_numbers))
            for case_index, (case_id, source_indices) in enumerate(combinations.items()):
                subset_positions = positions[source_indices]
                subset_numbers = atomic_numbers[source_indices]
                regular_src, regular_dst = directed_cutoff_edges(
                    subset_positions, regular_cutoff
                )
                disp_src, disp_dst = directed_cutoff_edges(
                    subset_positions, dispersion_cutoff
                )
                energy, forces, diagnostics = dense_mbd_teacher_energy_forces(
                    torch.from_numpy(subset_positions),
                    torch.from_numpy(subset_numbers),
                    torch.from_numpy(disp_src),
                    torch.from_numpy(disp_dst),
                )
                pair_energy, pair_forces = pairwise_c6_teacher_energy_forces(
                    torch.from_numpy(subset_positions),
                    torch.from_numpy(subset_numbers),
                    torch.from_numpy(disp_src),
                    torch.from_numpy(disp_dst),
                )
                mbd_energy[case_id] = energy
                mbd_force[case_id] = _full_force(
                    forces.cpu().numpy(), source_indices, len(atomic_numbers)
                )
                c6_energy[case_id] = pair_energy
                c6_force[case_id] = _full_force(
                    pair_forces.cpu().numpy(), source_indices, len(atomic_numbers)
                )
                target = output.create_group(f"sample_{case_index}")
                target.attrs["case_id"] = case_id
                target.attrs["paired_geometry_sha256"] = paired_geometry_sha256(
                    subset_positions, subset_numbers
                )
                target.create_dataset("source_atom_indices", data=source_indices)
                target.create_dataset("pos", data=subset_positions)
                target.create_dataset("A", data=subset_numbers)
                target.create_dataset("cell", data=cell)
                target.create_dataset("y", data=energy / len(subset_numbers))
                target.create_dataset("force", data=forces.cpu().numpy())
                target.create_dataset("stress", data=np.zeros(6))
                target.create_dataset("edge_src", data=regular_src)
                target.create_dataset("edge_dst", data=regular_dst)
                target.create_dataset("edge_shifts", data=np.zeros((len(regular_src), 3)))
                target.create_dataset("dispersion_edge_src", data=disp_src)
                target.create_dataset("dispersion_edge_dst", data=disp_dst)
                target.create_dataset(
                    "dispersion_edge_shifts", data=np.zeros((len(disp_src), 3))
                )
                cases.append({
                    "case_id": case_id,
                    "source_atom_indices": source_indices.tolist(),
                    "num_atoms": int(len(source_indices)),
                    "mbd_energy_eV": energy,
                    "pairwise_c6_energy_eV": pair_energy,
                    "minimum_eigenvalue": diagnostics["minimum_eigenvalue"],
                    "rho_M": diagnostics["rho_M"],
                })
        partial.replace(output_h5)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    mbd_e3 = three_fragment_increment(
        abc=mbd_energy["abc"], ab=mbd_energy["ab"], ac=mbd_energy["ac"],
        bc=mbd_energy["bc"], a=mbd_energy["a"], b=mbd_energy["b"], c=mbd_energy["c"],
    )
    mbd_force_e3 = three_fragment_increment(
        abc=mbd_force["abc"], ab=mbd_force["ab"], ac=mbd_force["ac"],
        bc=mbd_force["bc"], a=mbd_force["a"], b=mbd_force["b"], c=mbd_force["c"],
    )
    c6_e3 = three_fragment_increment(
        abc=c6_energy["abc"], ab=c6_energy["ab"], ac=c6_energy["ac"],
        bc=c6_energy["bc"], a=c6_energy["a"], b=c6_energy["b"], c=c6_energy["c"],
    )
    c6_force_e3 = three_fragment_increment(
        abc=c6_force["abc"], ab=c6_force["ab"], ac=c6_force["ac"],
        bc=c6_force["bc"], a=c6_force["a"], b=c6_force["b"], c=c6_force["c"],
    )
    return {
        "schema": "mace-ictc-mbd-three-body-gate-v1",
        "purpose": "synthetic nonadditivity gate; fragment membership is explicit, never inferred",
        "source_h5": str(source_h5),
        "source_h5_sha256": _sha256(source_h5),
        "source_frame_index": int(frame_index),
        "output_h5": str(output_h5),
        "output_h5_sha256": _sha256(output_h5),
        "fragments": {name: values.tolist() for name, values in fragments.items()},
        "minimum_fragment_distances_A": fragment_distances,
        "strict_pairwise_short_range_isolation": True,
        "mbd_E3_eV": float(mbd_e3),
        "mbd_force_E3_norm_eV_A": float(np.linalg.norm(mbd_force_e3)),
        "pairwise_c6_E3_eV": float(c6_e3),
        "pairwise_c6_force_E3_norm_eV_A": float(np.linalg.norm(c6_force_e3)),
        "cases": cases,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--fragment-a", type=parse_atom_indices, required=True)
    parser.add_argument("--fragment-b", type=parse_atom_indices, required=True)
    parser.add_argument("--fragment-c", type=parse_atom_indices, required=True)
    parser.add_argument("--regular-cutoff", type=float, default=4.0)
    parser.add_argument("--dispersion-cutoff", type=float, default=8.0)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_three_body_gate(
        args.source_h5,
        args.output_dir / "mbd_three_body_gate.h5",
        frame_index=args.frame_index,
        fragment_a=args.fragment_a,
        fragment_b=args.fragment_b,
        fragment_c=args.fragment_c,
        regular_cutoff=args.regular_cutoff,
        dispersion_cutoff=args.dispersion_cutoff,
    )
    (args.output_dir / "three_body_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "mbd_E3_eV": report["mbd_E3_eV"],
        "pairwise_c6_E3_eV": report["pairwise_c6_E3_eV"],
    }, indent=2))


if __name__ == "__main__":
    main()
