#!/usr/bin/env python3
"""Predict dispersion-only responses from a paired-delta checkpoint and H5."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from mace_ictc.cli.train import build_arg_parser as build_model_arg_parser
from mace_ictc.cli.train_mbd_monitor import build_model_from_args
from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.dispersion_delta import (
    MBD_LABEL_KINDS,
    checkpoint_dispersion_spec,
    three_fragment_increment,
    validate_label_backend,
    validate_paired_delta_h5,
)
from mace_ictc.training.train_loop import _DEFAULT_E0_KEYS, _DEFAULT_E0_VALUES

from train_dispersion_d3_delta import (
    backbone_energy_forces,
    resolve_backbone_normalization,
)


MODE_TO_CHECKPOINT_NAME = {
    "c6": "pairwise_c6",
    "mbd-isotropic": "isotropic_mbd",
    "mbd-anisotropic": "anisotropic_mbd",
}


def _h5_keys(path: Path) -> list[str]:
    with h5py.File(path, "r") as handle:
        return sorted(handle.keys(), key=lambda value: int(value.rsplit("_", 1)[-1]))


def _checkpoint_architecture(checkpoint: dict, state_dict: dict, args) -> dict:
    training = checkpoint.get("training_hyperparameters", {})
    training = training if isinstance(training, dict) else {}
    model = checkpoint.get("model_hyperparameters", {})
    model = model if isinstance(model, dict) else {}
    inferred_channels = None
    for name, value in state_dict.items():
        if "message_linear.weights.0" in name:
            inferred_channels = int(value.shape[-1])
            break
    return {
        "channels": int(model.get("channel_in", training.get("channels", inferred_channels or 128))),
        "num_interaction": int(model.get("num_interaction", training.get("num_interaction", 2))),
        "correlation": int(model.get("save_contraction_order", training.get("correlation", 3))),
        "max_radius": float(model.get("max_radius", training.get("max_radius", args.max_radius))),
        "lmax": int(model.get("lmax", training.get("lmax", 2))),
        "max_ell": int(model.get("ictd_fix_edge_lmax", 2)),
    }


def _checkpoint_runtime_contract(checkpoint: dict) -> dict:
    training = checkpoint.get("training_hyperparameters", {})
    training = training if isinstance(training, dict) else {}
    return {
        "product_backend": str(training.get("product_backend", "ictd-bridge-u")),
        "angular_basis": str(training.get("angular_basis", "ictd")),
        "dtype": str(training.get("dtype", "float64")),
        "angular_basis_folded_in_state_dict": bool(
            training.get("angular_basis_folded_in_state_dict", False)
        ),
    }


def load_model(args, h5_summary):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("e3trans_state_dict", checkpoint)
    training = checkpoint.get("training_hyperparameters", {})
    training = training if isinstance(training, dict) else {}
    architecture = _checkpoint_architecture(checkpoint, state_dict, args)
    runtime = _checkpoint_runtime_contract(checkpoint)
    architecture["runtime_contract"] = runtime
    dtype = {"float32": torch.float32, "float64": torch.float64}[runtime["dtype"]]
    keys = checkpoint.get("atomic_energy_keys", _DEFAULT_E0_KEYS)
    values = checkpoint.get("atomic_energy_values", _DEFAULT_E0_VALUES)
    keys = [int(value) for value in (keys.detach().cpu().tolist() if torch.is_tensor(keys) else keys)]
    values = [float(value) for value in (values.detach().cpu().tolist() if torch.is_tensor(values) else values)]
    atomic_energies = dict(zip(keys, values))
    recorded_label_kind = training.get("paired_delta_label_kind")
    if recorded_label_kind is not None and str(recorded_label_kind) != args.label_kind:
        raise ValueError(
            f"checkpoint label kind {recorded_label_kind!r} conflicts with {args.label_kind!r}"
        )
    average_neighbors, scale, shift = resolve_backbone_normalization(
        checkpoint,
        fallback_h5=args.data_dir / f"processed_{args.split}.h5",
        strict=True,
    )
    model_cli = build_model_arg_parser()
    model_args = [
        "--data-dir", str(args.data_dir),
        "--channels", str(architecture["channels"]),
        "--lmax", str(architecture["lmax"]),
        "--max-ell", str(architecture["max_ell"]),
        "--num-interaction", str(architecture["num_interaction"]),
        "--correlation", str(architecture["correlation"]),
        "--function-type", "bessel",
        "--product-backend", runtime["product_backend"],
        "--angular-basis", runtime["angular_basis"],
        "--max-radius", str(architecture["max_radius"]),
        "--dispersion-cutoff", str(args.dispersion_cutoff),
        "--dispersion-switch-start", str(float(checkpoint.get("dispersion_switch_start", 0.0))),
        "--dtype", runtime["dtype"],
        "--device", args.device,
        "--scaling", "rms_forces_scaling",
        "--long-range-boundary", h5_summary.boundary_condition,
    ]
    if args.mode == "no-long-range":
        model_args.extend(["--long-range-dispersion-mode", "none"])
    else:
        spec = checkpoint_dispersion_spec(
            checkpoint, MODE_TO_CHECKPOINT_NAME[args.mode]
        )
        if spec.operator_backend != args.operator_backend:
            raise ValueError(
                f"checkpoint backend {spec.operator_backend!r} conflicts with "
                f"--operator-backend {args.operator_backend!r}"
            )
        model_args.extend(["--long-range-dispersion-mode", spec.model_mode])
        if spec.model_mode == "mbd-slq":
            model_args.extend([
                "--mbd-operator-backend", spec.operator_backend,
                "--mbd-pme-mesh-size", str(spec.pme_mesh_size),
                "--mbd-pme-assignment", spec.pme_assignment,
            ])
            if spec.mbd_anisotropic:
                model_args.append("--mbd-anisotropic")
    parsed = model_cli.parse_args(model_args)
    device = torch.device(args.device)
    model = build_model_from_args(
        parsed, device, dtype, average_neighbors, scale, shift, keys
    )
    model.load_state_dict(state_dict, strict=True)
    if runtime["angular_basis_folded_in_state_dict"]:
        model.activate_e3nn_basis_from_folded_state_dict()
    model.to(device).eval()
    provenance = training.get("paired_delta_provenance")
    if isinstance(provenance, dict):
        expected = (
            provenance.get("reference_method"),
            provenance.get("reference_backend"),
            provenance.get("reference_settings_sha256"),
            provenance.get("boundary_condition"),
        )
        actual = (
            h5_summary.reference_method,
            h5_summary.reference_backend,
            h5_summary.reference_settings_sha256,
            h5_summary.boundary_condition,
        )
        if expected != actual:
            raise ValueError(
                f"checkpoint/evaluation paired-delta provenance mismatch: {expected} != {actual}"
            )
    return model, atomic_energies, architecture


def _total_energy_forces(
    model,
    batch,
    *,
    device,
    atomic_energies,
    require_explicit_edges,
):
    pos, atomic_numbers, batch_idx = batch[:3]
    edge_src, edge_dst, edge_shifts, cell = batch[5:9]
    extras = batch[10] if len(batch) > 10 else {}
    pos = pos.to(device).detach().requires_grad_(True)
    atomic_numbers = atomic_numbers.to(device)
    batch_idx = batch_idx.to(device)
    edge_src, edge_dst = edge_src.to(device), edge_dst.to(device)
    edge_shifts, cell = edge_shifts.to(device), cell.to(device)
    forward = {}
    if require_explicit_edges:
        for name in (
            "dispersion_edge_src",
            "dispersion_edge_dst",
            "dispersion_edge_shifts",
        ):
            if name not in extras:
                raise ValueError(f"batch missing explicit dispersion dataset {name!r}")
            forward[name] = extras[name].to(device)
    output = model(
        pos,
        atomic_numbers,
        batch_idx,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
        **forward,
    )
    energy_per_atom = output[0] if isinstance(output, tuple) else output
    from mace_ictc.utils.scatter import scatter
    energy = scatter(energy_per_atom.squeeze(-1), batch_idx, dim=0, reduce="sum")
    isolated = torch.tensor(
        [atomic_energies[int(value)] for value in atomic_numbers.detach().cpu()],
        dtype=pos.dtype,
        device=device,
    )
    energy = energy + scatter(isolated, batch_idx, dim=0, reduce="sum")
    forces = -torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
    return energy.detach(), forces.detach()


def _three_body_observables(
    h5_path: Path,
    energies: list[np.ndarray],
    forces: list[np.ndarray],
) -> dict[str, np.ndarray]:
    values_energy = {}
    values_force = {}
    with h5py.File(h5_path, "r") as handle:
        keys = sorted(handle.keys(), key=lambda value: int(value.rsplit("_", 1)[-1]))
        case_ids = [str(handle[key].attrs.get("case_id", "")) for key in keys]
        if set(case_ids) != {"a", "b", "c", "ab", "ac", "bc", "abc"}:
            return {}
        source_num_atoms = int(handle.attrs["source_num_atoms"])
        for key, case_id, energy, force in zip(keys, case_ids, energies, forces):
            source_indices = np.asarray(handle[key]["source_atom_indices"][:], dtype=np.int64)
            mapped = np.zeros((source_num_atoms, 3), dtype=np.float64)
            mapped[source_indices] = force
            values_energy[case_id] = float(np.asarray(energy).reshape(-1)[0])
            values_force[case_id] = mapped
    kwargs_energy = {name: values_energy[name] for name in ("abc", "ab", "ac", "bc", "a", "b", "c")}
    kwargs_force = {name: values_force[name] for name in ("abc", "ab", "ac", "bc", "a", "b", "c")}
    return {
        "E3": np.asarray([three_fragment_increment(**kwargs_energy)]),
        "three_body_force": np.asarray(three_fragment_increment(**kwargs_force))[None, ...],
    }


def layer_normal_force(positions, forces) -> float:
    """Return the antisymmetric bilayer-normal force for one Graphene frame."""

    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    forces = np.asarray(forces, dtype=float).reshape(-1, 3)
    if positions.shape != forces.shape or positions.shape[0] < 2:
        raise ValueError("positions and forces must be matching [N, 3] arrays")
    median_z = float(np.median(positions[:, 2]))
    upper = positions[:, 2] > median_z
    lower = ~upper
    if not np.any(upper) or not np.any(lower):
        raise ValueError("layer-normal force requires atoms on both sides of median z")
    return 0.5 * float(forces[upper, 2].mean() - forces[lower, 2].mean())


def predict(args) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    validate_label_backend(args.label_kind, args.operator_backend)
    h5_path = args.data_dir / f"processed_{args.split}.h5"
    if not h5_path.exists():
        alternate = args.data_dir / f"{args.split}.h5"
        h5_path = alternate if alternate.exists() else h5_path
    h5_summary = validate_paired_delta_h5(
        h5_path,
        expected_label_kind=args.label_kind,
        requested_cutoff=args.dispersion_cutoff,
        require_explicit_edges=args.operator_backend == "edge_sparse",
    )
    model, atomic_energies, architecture = load_model(args, h5_summary)
    device = torch.device(args.device)
    backbone = copy.deepcopy(model)
    backbone.dispersion = None
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    dataset = H5Dataset(prefix=args.split, data_dir=str(args.data_dir))
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_h5,
    )
    predicted_energy, predicted_force = [], []
    reference_energy, reference_force = [], []
    predicted_layer_normal, reference_layer_normal = [], []
    for batch in loader:
        full_energy, full_force = _total_energy_forces(
            model,
            batch,
            device=device,
            atomic_energies=atomic_energies,
            require_explicit_edges=args.operator_backend == "edge_sparse" and args.mode != "no-long-range",
        )
        backbone_energy, backbone_force = backbone_energy_forces(
            backbone, batch, device=device, atomic_energies=atomic_energies
        )
        count = int(batch[0].shape[0])
        predicted_energy.append(((full_energy - backbone_energy) / count).cpu().numpy())
        frame_prediction_force = (full_force - backbone_force).cpu().numpy()
        frame_reference_force = batch[3].detach().cpu().numpy()
        predicted_force.append(frame_prediction_force)
        reference_energy.append(batch[4].detach().cpu().numpy().reshape(-1))
        reference_force.append(frame_reference_force)
        if h5_summary.boundary_condition == "periodic":
            positions = batch[0].detach().cpu().numpy()
            predicted_layer_normal.append(
                layer_normal_force(positions, frame_prediction_force)
            )
            reference_layer_normal.append(
                layer_normal_force(positions, frame_reference_force)
            )
    prediction = {
        "response_energy": np.concatenate(predicted_energy),
        "response_force": np.concatenate(predicted_force, axis=0),
    }
    reference = {
        "response_energy": np.concatenate(reference_energy),
        "response_force": np.concatenate(reference_force, axis=0),
    }
    if h5_summary.boundary_condition == "periodic":
        prediction["layer_normal_force"] = np.asarray(predicted_layer_normal)
        reference["layer_normal_force"] = np.asarray(reference_layer_normal)
    prediction.update(_three_body_observables(h5_path, [
        np.asarray(value) * len(force) for value, force in zip(predicted_energy, predicted_force)
    ], predicted_force))
    reference.update(_three_body_observables(
        h5_path,
        [np.asarray(value) * len(force) for value, force in zip(reference_energy, reference_force)],
        reference_force,
    ))
    metadata = {
        "schema": "mace-ictc-dispersion-delta-prediction-v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "data_h5": str(h5_path.resolve()),
        "mode": args.mode,
        "label_kind": args.label_kind,
        "operator_backend": args.operator_backend,
        "frames": h5_summary.num_frames,
        "architecture": architecture,
        "runtime_contract": architecture["runtime_contract"],
        "boundary_condition": h5_summary.boundary_condition,
        "reference_settings_sha256": h5_summary.reference_settings_sha256,
    }
    return prediction, reference, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["no-long-range", "c6", "mbd-isotropic", "mbd-anisotropic"],
        required=True,
    )
    parser.add_argument("--label-kind", choices=MBD_LABEL_KINDS, required=True)
    parser.add_argument("--operator-backend", choices=["edge_sparse", "pme_fft"], default="edge_sparse")
    parser.add_argument("--dispersion-cutoff", type=float, default=8.0)
    parser.add_argument("--max-radius", type=float, default=4.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    for path in (args.output, args.reference_output, args.metadata_output):
        if path is not None and path.exists():
            raise FileExistsError(f"refusing to overwrite prediction artifact: {path}")
    prediction, reference, metadata = predict(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **prediction)
    if args.reference_output is not None:
        args.reference_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.reference_output, **reference)
    metadata_path = args.metadata_output or args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "reference_output": str(args.reference_output) if args.reference_output else None,
        "frames": metadata["frames"],
        "mode": metadata["mode"],
    }, indent=2))


if __name__ == "__main__":
    main()
