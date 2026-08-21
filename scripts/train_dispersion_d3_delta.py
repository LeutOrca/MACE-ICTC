#!/usr/bin/env python3
"""Fit a frozen-backbone dispersion head to exact paired-delta labels.

The generic entry point uses MBD-specific labels.  This historical filename is
also retained as the backward-compatible D3-BJ entry point.

Loss (per batch):
  E_res_target  = delta_E_D3                            (per graph)
  F_res_target  = delta_F_D3                            (per atom)
  E_disp_pred   = E_pred_total - E_backbone.detach()   (dispersion-only energy)
  F_disp_pred   = F_pred_total - F_backbone.detach()   (dispersion-only forces)
  loss = a * SmoothL1(E_disp_pred, E_res_target) + b * SmoothL1(F_disp_pred, F_res_target)
Only dispersion.* parameters receive gradients.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.dispersion_delta import (
    DELTA_MODES,
    MBD_LABEL_KINDS,
    MBD_OPERATOR_BACKENDS,
    expected_boundary_for_label_kind,
    resolve_mode,
    validate_label_backend,
    validate_paired_delta_h5,
)
from mace_ictc.utils.config import ModelConfig
from mace_ictc.models.pure_cartesian_ictd_fix import PureCartesianICTDFix
from mace_ictc.training.train_loop import _DEFAULT_E0_KEYS, _DEFAULT_E0_VALUES

log = logging.getLogger("residual_disp")


def _mol_sum(x, batch_idx):
    from mace_ictc.utils.scatter import scatter
    return scatter(x.squeeze(-1), batch_idx, dim=0, reduce="sum")


def _smooth_l1(pred, target, beta=0.5):
    return torch.nn.functional.smooth_l1_loss(pred, target, beta=beta)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_and_measure_h5(path, requested_cutoff):
    energies, forces = [], []
    required = {"dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"}
    with h5py.File(path, "r") as h5:
        if not bool(h5.attrs.get("explicit_dispersion_edges", False)):
            raise ValueError(f"{path} is not marked as an explicit-dispersion-edge dataset")
        stored_cutoff = float(h5.attrs.get("dispersion_cutoff_A", 0.0))
        if stored_cutoff + 1.0e-9 < requested_cutoff:
            raise ValueError(f"stored dispersion cutoff {stored_cutoff} < requested {requested_cutoff}")
        for key in sorted(h5.keys(), key=lambda value: int(value.split("_")[-1])):
            group = h5[key]
            missing = required.difference(group.keys())
            if missing:
                raise ValueError(f"{key} missing explicit dispersion datasets: {sorted(missing)}")
            if len(group["dispersion_edge_src"]) == 0:
                raise ValueError(f"{key} has an empty explicit dispersion graph")
            energies.append(float(group["y"][()]))
            forces.append(group["force"][:].reshape(-1))
    energy_scale = max(float(np.std(energies)), 1.0e-8)
    force_scale = max(float(np.std(np.concatenate(forces))), 1.0e-8)
    return energy_scale, force_scale


def normalize_mode(mode):
    """Keep the historical ``--mode mbd`` spelling as isotropic MBD."""

    return "mbd-isotropic" if mode == "mbd" else mode


def resolve_runtime_contract(product_backend, angular_basis, dtype):
    """Validate the paired-delta runtime and return its torch dtype."""

    if product_backend == "cueq" and angular_basis != "e3nn":
        raise ValueError("product_backend=cueq requires angular_basis=e3nn")
    if angular_basis == "e3nn" and product_backend != "cueq":
        raise ValueError("angular_basis=e3nn requires product_backend=cueq")
    return {"float32": torch.float32, "float64": torch.float64}[dtype]


def runtime_model_cli_args(product_backend, angular_basis, dtype, device):
    """Return the model CLI fragment for the validated runtime contract."""

    resolve_runtime_contract(product_backend, angular_basis, dtype)
    return [
        "--product-backend", product_backend,
        "--angular-basis", angular_basis,
        "--dtype", dtype,
        "--device", device,
    ]


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def boundary_for_label_kind(label_kind):
    """Return the physics boundary required by each MBD label contract."""

    return expected_boundary_for_label_kind(label_kind)


def resolve_backbone_normalization(
    checkpoint,
    *,
    fallback_h5,
    strict,
    atomic_energy_keys=None,
    atomic_energy_values=None,
    scaling="rms_forces_scaling",
):
    """Recover plain-float backbone normalization that state_dict cannot restore."""

    metadata = checkpoint.get("model_hyperparameters", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    names = ("avg_num_neighbors", "energy_output_scale", "energy_output_shift")
    if all(name in metadata for name in names):
        return tuple(float(metadata[name]) for name in names)
    if strict:
        missing = [name for name in names if name not in metadata]
        raise ValueError(
            "backbone checkpoint is missing exact normalization metadata: "
            f"{missing}"
        )
    if atomic_energy_keys is None or atomic_energy_values is None:
        raise ValueError("legacy normalization fallback requires atomic energy metadata")
    from mace_ictc.cli.train_mbd_monitor import (
        _atomic_inter_scale_shift_from_h5,
        _avg_num_neighbors_from_h5,
    )
    average_neighbors = _avg_num_neighbors_from_h5(fallback_h5)
    scale, shift = _atomic_inter_scale_shift_from_h5(
        fallback_h5,
        atomic_energy_keys=atomic_energy_keys,
        atomic_energy_values=atomic_energy_values,
        scaling=scaling,
    )
    return float(average_neighbors), float(scale), float(shift)


def validate_backbone_load_result(missing, unexpected):
    """Reject any checkpoint mismatch outside the newly created dispersion head."""

    invalid_missing = [name for name in missing if not name.startswith("dispersion.")]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "backbone checkpoint mismatch: "
            f"non-dispersion missing={invalid_missing}, unexpected={list(unexpected)}"
        )


def validate_required_backbone_cutoff(actual, required, *, enforce):
    """Keep the MBD comparison on the preregistered 4 A backbone."""

    actual = float(actual)
    required = float(required)
    if actual <= 0.0 or required <= 0.0:
        raise ValueError("backbone cutoffs must be positive")
    if enforce and not math.isclose(actual, required, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError(
            f"generic MBD-delta experiments require a {required:.1f} A backbone, "
            f"but checkpoint metadata records {actual:.6g} A; the 3 A backbone is "
            "reserved for the historical C6 residual diagnostic"
        )


def backbone_energy_forces(model, batch, *, device, atomic_energies):
    """Evaluate a dispersion-free model using the checkpoint's total-energy convention."""

    pos, atomic_numbers, batch_idx = batch[:3]
    edge_src, edge_dst, edge_shifts, cell = batch[5:9]
    pos = pos.to(device).detach().requires_grad_(True)
    atomic_numbers = atomic_numbers.to(device)
    batch_idx = batch_idx.to(device)
    edge_src = edge_src.to(device)
    edge_dst = edge_dst.to(device)
    edge_shifts = edge_shifts.to(device)
    cell = cell.to(device)
    output = model(
        pos,
        atomic_numbers,
        batch_idx,
        edge_src,
        edge_dst,
        edge_shifts,
        cell,
    )
    energy_per_atom = output[0] if isinstance(output, tuple) else output
    energy = _mol_sum(energy_per_atom, batch_idx)
    isolated = torch.tensor(
        [atomic_energies[int(number)] for number in atomic_numbers.detach().cpu()],
        dtype=pos.dtype,
        device=device,
    )
    energy = energy + _mol_sum(isolated, batch_idx)
    forces = -torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
    return energy.detach(), forces.detach()


def validate_backbone_forward_parity(
    reconstructed,
    reference,
    batch,
    *,
    device,
    atomic_energies,
    atol,
):
    """Require identical energies and forces before any optimizer is constructed."""

    reconstructed.eval()
    reference.eval()
    energy, forces = backbone_energy_forces(
        reconstructed, batch, device=device, atomic_energies=atomic_energies
    )
    energy_ref, forces_ref = backbone_energy_forces(
        reference, batch, device=device, atomic_energies=atomic_energies
    )
    energy_max_abs = float((energy - energy_ref).abs().max())
    force_max_abs = float((forces - forces_ref).abs().max())
    if energy_max_abs > atol or force_max_abs > atol:
        raise RuntimeError(
            "frozen-backbone forward parity failed: "
            f"energy_max_abs={energy_max_abs:.6e}, "
            f"force_max_abs={force_max_abs:.6e}, atol={atol:.6e}"
        )
    return {"energy_max_abs": energy_max_abs, "force_max_abs": force_max_abs}


def build_arg_parser(*, legacy_d3=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-prefix", default="train")
    ap.add_argument("--val-prefix", default="val")
    ap.add_argument("--backbone-checkpoint", required=True,
                    help="frozen short-range backbone (model_sr.pth)")
    if legacy_d3:
        ap.add_argument("--label-kind", choices=["d3-bj"], default="d3-bj")
        ap.add_argument("--mode", choices=["mbd", *DELTA_MODES], default="c6")
    else:
        ap.add_argument("--label-kind", choices=MBD_LABEL_KINDS, required=True)
        ap.add_argument("--mode", choices=DELTA_MODES, default="mbd-isotropic")
    ap.add_argument("--mbd-operator-backend", choices=MBD_OPERATOR_BACKENDS,
                    default="edge_sparse")
    ap.add_argument("--mbd-pme-mesh-size", type=int, default=32)
    ap.add_argument("--mbd-pme-assignment", choices=["ngp", "cic", "pcs"], default="cic")
    ap.add_argument("--checkpoint", default="model_disp_residual.pth")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.0,
                    help="max grad norm for clipping (0 = disabled)")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--lmax", type=int, default=2)
    ap.add_argument("--max-ell", type=int, default=2)
    ap.add_argument("--num-interaction", type=int, default=2)
    ap.add_argument("--correlation", type=int, default=3)
    ap.add_argument(
        "--product-backend",
        choices=["ictd-bridge-u", "cueq"],
        default="ictd-bridge-u",
        help="equivariant product backend (cueq is the opt-in CUDA path)",
    )
    ap.add_argument(
        "--angular-basis",
        choices=["ictd", "e3nn"],
        default="ictd",
        help="internal angular basis; use e3nn with the cueq backend",
    )
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--max-radius", type=float, default=3.0 if legacy_d3 else 4.0)
    ap.add_argument("--dispersion-cutoff", type=float, default=8.0)
    ap.add_argument("--dispersion-switch-start", type=float, default=0.0)
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--force-weight", type=float, default=1.0)
    ap.add_argument("--energy-scale", type=float, default=0.0,
                    help="label scale in eV/atom; <=0 computes it from the training H5")
    ap.add_argument("--force-scale", type=float, default=0.0,
                    help="label scale in eV/A; <=0 computes it from the training H5")
    ap.add_argument("--center-energy-per-batch", action="store_true",
                    help="remove per-batch mean from target and prediction")
    ap.add_argument("--disable-explicit-dispersion-edges", action="store_true",
                    help="ablation: ignore stored long-range edges")
    ap.add_argument("--c6-prior", type=float, default=None,
                    help="initialize c6_head final bias so softplus(bias)~c6_prior")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle training graphs (default keeps source-grouped order)")
    ap.add_argument("--shuffle-label", action="store_true",
                    help="control: permute energy and force labels between graphs")
    ap.add_argument("--freeze-head", action="store_true",
                    help="C6 control: freeze c6/r0 heads at the prior init, train only s6")
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--preflight-only", action="store_true",
                    help="validate paired data and frozen-backbone reconstruction, then exit")
    ap.add_argument("--backbone-parity-atol", type=float, default=1.0e-10,
                    help="absolute energy/force tolerance for frozen-backbone reconstruction")
    return ap


def main(argv=None, *, legacy_d3=False):
    args = build_arg_parser(legacy_d3=legacy_d3).parse_args(argv)
    dtype = resolve_runtime_contract(
        args.product_backend, args.angular_basis, args.dtype
    )
    args.mode = normalize_mode(args.mode)
    mode_spec = resolve_mode(args.mode, args.mbd_operator_backend)
    if args.label_kind in MBD_LABEL_KINDS:
        validate_label_backend(args.label_kind, mode_spec.operator_backend)

    if args.freeze_head and args.mode != "c6":
        raise ValueError("--freeze-head is only valid for --mode c6")
    if args.c6_prior is not None and args.mode != "c6":
        raise ValueError("--c6-prior is only valid for --mode c6")
    if args.disable_explicit_dispersion_edges and mode_spec.operator_backend == "pme_fft":
        raise ValueError("pme_fft does not consume explicit dispersion edges")

    if os.path.exists(args.checkpoint):
        raise FileExistsError(f"refusing to overwrite checkpoint: {args.checkpoint}")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.set_default_dtype(dtype)

    # ---- build model from backbone checkpoint (preserves architecture) ----
    ck = torch.load(args.backbone_checkpoint, map_location="cpu", weights_only=False)
    sd = ck["e3trans_state_dict"] if "e3trans_state_dict" in ck else ck

    # reconstruct ModelConfig from checkpoint metadata (fall back to CLI args)
    th = ck.get("training_hyperparameters", {}) if isinstance(ck.get("training_hyperparameters"), dict) else {}
    mh = ck.get("model_hyperparameters", {}) if isinstance(ck.get("model_hyperparameters"), dict) else {}
    # infer channels from the first interaction message_linear weight (robust)
    infer_channels = None
    for k, v in sd.items():
        if "message_linear.weights.0" in k:
            infer_channels = int(v.shape[-1])
            break
    channels = int(mh.get("channel_in", th.get("channels", infer_channels or args.channels)))
    num_interaction = int(mh.get("num_interaction", th.get("num_interaction", args.num_interaction)))
    correlation = int(mh.get("save_contraction_order", th.get("correlation", args.correlation)))
    max_radius = float(mh.get("max_radius", th.get("max_radius", args.max_radius)))
    lmax = int(mh.get("lmax", th.get("lmax", args.lmax)))
    max_ell = int(mh.get("ictd_fix_edge_lmax", args.max_ell))
    validate_required_backbone_cutoff(
        max_radius,
        args.max_radius,
        enforce=not legacy_d3,
    )
    print(f"[residual] inferred channels={channels} interactions={num_interaction} "
          f"correlation={correlation} max_radius={max_radius} lmax={lmax}")

    keys = ck.get("atomic_energy_keys", _DEFAULT_E0_KEYS)
    values = ck.get("atomic_energy_values", _DEFAULT_E0_VALUES)
    keys = [int(k) for k in keys]
    values = [float(v) for v in values]
    atomic_energies = dict(zip(keys, values))

    from mace_ictc.cli.train import build_arg_parser as build_model_arg_parser
    parser = build_model_arg_parser()
    model_args = [
        "--data-dir", args.data_dir,
        "--channels", str(channels),
        "--lmax", str(lmax),
        "--max-ell", str(max_ell),
        "--num-interaction", str(num_interaction),
        "--correlation", str(correlation),
        "--function-type", "bessel",
        "--max-radius", str(max_radius),
        "--long-range-dispersion-mode", mode_spec.model_mode,
        "--dispersion-cutoff", str(args.dispersion_cutoff),
        "--dispersion-switch-start", str(args.dispersion_switch_start),
        "--scaling", "rms_forces_scaling",
    ]
    model_args.extend(runtime_model_cli_args(
        args.product_backend, args.angular_basis, args.dtype, args.device
    ))
    expected_boundary = None
    if args.label_kind in MBD_LABEL_KINDS:
        expected_boundary = boundary_for_label_kind(args.label_kind)
        model_args.extend(["--long-range-boundary", expected_boundary])
    if mode_spec.model_mode == "mbd-slq":
        model_args.extend([
            "--mbd-operator-backend", mode_spec.operator_backend,
            "--mbd-pme-mesh-size", str(args.mbd_pme_mesh_size),
            "--mbd-pme-assignment", args.mbd_pme_assignment,
        ])
        if mode_spec.mbd_anisotropic:
            model_args.append("--mbd-anisotropic")
    m_args = parser.parse_args(model_args)
    from mace_ictc.cli.train_mbd_monitor import build_model_from_args as _bma
    train_h5 = os.path.join(args.data_dir, f"processed_{args.train_prefix}.h5")
    require_explicit_edges = mode_spec.operator_backend == "edge_sparse"
    if args.label_kind in MBD_LABEL_KINDS:
        train_summary = validate_paired_delta_h5(
            train_h5,
            expected_label_kind=args.label_kind,
            requested_cutoff=args.dispersion_cutoff,
            require_explicit_edges=require_explicit_edges,
        )
        measured_energy_scale = train_summary.energy_scale
        measured_force_scale = train_summary.force_scale
        if train_summary.boundary_condition != expected_boundary:
            raise ValueError(
                f"{args.label_kind} requires boundary_condition={expected_boundary!r}, "
                f"found {train_summary.boundary_condition!r}"
            )
    else:
        train_summary = None
        measured_energy_scale, measured_force_scale = _validate_and_measure_h5(
            train_h5, args.dispersion_cutoff
        )
    val_h5 = os.path.join(args.data_dir, f"processed_{args.val_prefix}.h5")
    if args.label_kind in MBD_LABEL_KINDS:
        val_summary = validate_paired_delta_h5(
            val_h5,
            expected_label_kind=args.label_kind,
            requested_cutoff=args.dispersion_cutoff,
            require_explicit_edges=require_explicit_edges,
        )
        if (
            val_summary.reference_method != train_summary.reference_method
            or val_summary.reference_backend != train_summary.reference_backend
            or val_summary.reference_settings_sha256 != train_summary.reference_settings_sha256
            or val_summary.boundary_condition != train_summary.boundary_condition
        ):
            raise ValueError("train/validation paired-delta provenance does not match")
    else:
        val_summary = None
        _validate_and_measure_h5(val_h5, args.dispersion_cutoff)
    energy_scale = float(args.energy_scale) if args.energy_scale > 0 else measured_energy_scale
    force_scale = float(args.force_scale) if args.force_scale > 0 else measured_force_scale
    print(f"[paired-delta:{args.label_kind}] normalized label scales: "
          f"energy={energy_scale:.6e} eV/atom "
          f"force={force_scale:.6e} eV/A")
    ann, scale, shift = resolve_backbone_normalization(
        ck,
        fallback_h5=train_h5,
        strict=not legacy_d3,
        atomic_energy_keys=keys,
        atomic_energy_values=values,
        scaling=m_args.scaling,
    )
    print(f"[residual] avg_num_neighbors={ann:.4f} scale={scale:.6f} shift={shift:.6f}")
    model = _bma(m_args, device, dtype, ann, scale, shift, keys)
    missing, unexpected = model.load_state_dict(sd, strict=False)  # dispersion head starts fresh
    validate_backbone_load_result(missing, unexpected)
    if args.angular_basis == "e3nn" and bool(
        th.get("angular_basis_folded_in_state_dict", False)
    ):
        model.activate_e3nn_basis_from_folded_state_dict()
    model.to(device)

    # ---- backbone-only twin (no dispersion) for residual computation ----
    import copy
    backbone_model = copy.deepcopy(model)
    backbone_model.dispersion = None  # remove dispersion term entirely
    backbone_model.to(device)
    for p in backbone_model.parameters():
        p.requires_grad_(False)

    # ---- freeze backbone, keep dispersion trainable ----
    n_back, n_disp = 0, 0
    for name, p in model.named_parameters():
        if name.startswith("dispersion."):
            p.requires_grad_(True)
            n_disp += 1
        else:
            p.requires_grad_(False)
            n_back += 1
    opt_params = [p for p in model.parameters() if p.requires_grad]
    print(f"[residual] frozen {n_back} backbone params, {n_disp} dispersion params trainable")

    # ---- data ----
    train_ds = H5Dataset(prefix=args.train_prefix, data_dir=args.data_dir)
    val_ds = H5Dataset(prefix=args.val_prefix, data_dir=args.data_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=args.shuffle,
                              num_workers=args.num_workers, collate_fn=collate_fn_h5,
                              pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn_h5,
                            pin_memory=(device.type == "cuda"))

    reference_model_args = list(model_args)
    mode_index = reference_model_args.index("--long-range-dispersion-mode") + 1
    reference_model_args[mode_index] = "none"
    reference_args = parser.parse_args(reference_model_args)
    reference_model = _bma(reference_args, device, dtype, ann, scale, shift, keys)
    reference_model.load_state_dict(sd, strict=True)
    if args.angular_basis == "e3nn" and bool(
        th.get("angular_basis_folded_in_state_dict", False)
    ):
        reference_model.activate_e3nn_basis_from_folded_state_dict()
    reference_model.to(device)
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    parity = validate_backbone_forward_parity(
        backbone_model,
        reference_model,
        next(iter(val_loader)),
        device=device,
        atomic_energies=atomic_energies,
        atol=float(args.backbone_parity_atol),
    )
    print(
        "[preflight] frozen-backbone parity PASS: "
        f"energy_max_abs={parity['energy_max_abs']:.3e} "
        f"force_max_abs={parity['force_max_abs']:.3e}",
        flush=True,
    )
    del reference_model
    if args.preflight_only:
        print("[preflight] validation complete; exiting before optimization", flush=True)
        return

    optimizer = torch.optim.AdamW(opt_params, lr=args.lr)

    if args.c6_prior is not None:
        with torch.no_grad():
            final = model.dispersion.term.c6_head[-1]
            if isinstance(final, torch.nn.Linear):
                target = float(args.c6_prior)
                # solve softplus(b) = target  ->  b = log(expm1(target))
                b = math.log(math.expm1(target)) if target > 0 else -10.0
                final.bias.fill_(b)
                final.weight.zero_()
                print(f"[residual] c6_head initialized with C6 prior = {target} "
                      f"(bias={b:.4f})")

    if args.freeze_head:
        for name, p in model.named_parameters():
            if name.startswith("dispersion.term.c6_head") or name.startswith("dispersion.term.r0_head"):
                p.requires_grad_(False)
        opt_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(opt_params, lr=args.lr)
        print(f"[residual] freeze-head control: trainable = "
              f"{[pn for pn, p in model.named_parameters() if p.requires_grad]}")

    def forward_full(batch):
        (pos, A, batch_idx, force_ref, target_energy, edge_src, edge_dst,
         edge_shifts, cell, stress) = batch[:10]
        extras = batch[10] if len(batch) > 10 else {}
        pos = pos.to(device).requires_grad_(True)
        A = A.to(device)
        batch_idx = batch_idx.to(device)
        force_ref = force_ref.to(device)
        target_energy = target_energy.to(device)
        cell = cell.to(device)
        edge_src, edge_dst, edge_shifts = edge_src.to(device), edge_dst.to(device), edge_shifts.to(device)
        fwd = {}
        if require_explicit_edges:
            for k in ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"):
                if extras and k in extras:
                    fwd[k] = extras[k].to(device)
            missing = {
                "dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"
            }.difference(fwd)
            if missing:
                raise ValueError(f"batch missing explicit dispersion edges: {sorted(missing)}")
            if args.disable_explicit_dispersion_edges:
                fwd.clear()
        out = model(pos, A, batch_idx, edge_src, edge_dst, edge_shifts, cell, **fwd)
        E_per_atom = out[0] if isinstance(out, tuple) else out
        E_conv_mol = _mol_sum(E_per_atom, batch_idx)
        E0 = torch.tensor([atomic_energies[int(a)] for a in A.detach().cpu()],
                          dtype=pos.dtype, device=device)
        E0_mol = _mol_sum(E0, batch_idx)
        E_total = E_conv_mol + E0_mol
        F_pred = -torch.autograd.grad(E_total.sum(), pos, create_graph=True)[0]
        return E_total, F_pred, (pos, A, batch_idx, force_ref, target_energy, cell)

    def run_epoch(loader, training):
        model.train(training)
        run = {"loss": 0.0, "n": 0}
        for i, batch in enumerate(loader):
            E_total, F_pred, ctx = forward_full(batch)
            pos, A, batch_idx, force_ref, target_energy, cell = ctx

            with torch.enable_grad():
                # backbone-only energy/forces (dispersion removed); params frozen so
                # no grads accumulate for backbone, but the graph supports forces.
                pos0 = pos.detach().requires_grad_(True)
                out0 = backbone_model(pos0, A, batch_idx, batch[5].to(device),
                                      batch[6].to(device), batch[7].to(device), cell)
                E_per_atom0 = out0[0] if isinstance(out0, tuple) else out0
                E0_conv = _mol_sum(E_per_atom0, batch_idx)
                E0_mol_total = E0_conv + _mol_sum(
                    torch.tensor([atomic_energies[int(a)] for a in A.detach().cpu()],
                                 dtype=pos.dtype, device=device), batch_idx)
                F0 = -torch.autograd.grad(E0_mol_total.sum(), pos0, create_graph=False)[0]

            num_atoms_per_mol = _mol_sum(torch.ones_like(batch_idx), batch_idx)
            # H5 y is paired delta_E / natoms and force is paired delta_F.
            # Do not subtract the short-range backbone from the labels again.
            E_res_target = target_energy.detach()
            F_res_target = force_ref.detach()
            E_disp_pred = (E_total - E0_mol_total.detach()) / num_atoms_per_mol
            F_disp_pred = F_pred - F0.detach()

            if args.shuffle_label:
                # Apply one reproducible graph permutation to both energy and force labels.
                g = torch.Generator(device=device).manual_seed(1234 + i)
                perm = torch.randperm(E_res_target.shape[0], generator=g, device=device)
                E_res_target = E_res_target[perm]
                F_res_target = torch.cat([F_res_target[batch_idx == graph] for graph in perm], dim=0)
            if args.center_energy_per_batch:
                E_disp_pred = E_disp_pred - E_disp_pred.mean()
                E_res_target = E_res_target - E_res_target.mean()
            e_loss = _smooth_l1(E_disp_pred / energy_scale, E_res_target / energy_scale)
            f_loss = _smooth_l1(F_disp_pred / force_scale, F_res_target / force_scale)
            loss = args.energy_weight * e_loss + args.force_weight * f_loss
            if training:
                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(opt_params, args.grad_clip)
                optimizer.step()
            run["loss"] += float(loss.detach())
            run["n"] += 1
            if i % args.log_interval == 0:
                print(f"  step {i}: loss={float(loss.detach()):.6f} "
                      f"E_res={float(e_loss.detach()):.6f} F_res={float(f_loss.detach()):.6f}",
                      flush=True)
        return run["loss"] / max(run["n"], 1)

    for ep in range(args.epochs):
        tr = run_epoch(train_loader, training=True)
        va = run_epoch(val_loader, training=False)
        print(f"[epoch {ep}] train_res_loss={tr:.4f} val_res_loss={va:.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.checkpoint)), exist_ok=True)
    ck2 = dict(ck)
    ck2["e3trans_state_dict"] = model.state_dict()
    ck2["epoch"] = args.epochs
    ck2["max_radius"] = max_radius
    ck2["dispersion_cutoff"] = float(args.dispersion_cutoff)
    ck2["dispersion_switch_start"] = float(args.dispersion_switch_start)
    ck2["training_hyperparameters"] = dict(th, **{
        "residual_label_training": True,
        "target_mode": f"paired_{args.label_kind}_delta",
        "paired_delta_label_kind": args.label_kind,
        "product_backend": args.product_backend,
        "effective_product_backend": str(model.ictd_fix_product_backend),
        "effective_product_backends": list(model.ictd_fix_effective_product_backends),
        "angular_basis": args.angular_basis,
        "angular_basis_folded_in_state_dict": bool(model._e3nn_folded),
        "dtype": args.dtype,
        "cueq_versions": {
            "cuequivariance": _package_version("cuequivariance"),
            "cuequivariance_torch": _package_version("cuequivariance-torch"),
            "cuequivariance_ops_cu12": _package_version(
                "cuequivariance-ops-cu12"
            ),
            "cuequivariance_ops_torch_cu12": _package_version(
                "cuequivariance-ops-torch-cu12"
            ),
        },
        "dispersion_comparison_mode": args.mode,
        "mbd_operator_backend": mode_spec.operator_backend,
        "mbd_anisotropic_polarizability": mode_spec.mbd_anisotropic,
        "mbd_pme_mesh_size": int(args.mbd_pme_mesh_size),
        "mbd_pme_assignment": args.mbd_pme_assignment,
        "explicit_dispersion_edges": require_explicit_edges,
        "used_explicit_dispersion_edges": (
            require_explicit_edges and not bool(args.disable_explicit_dispersion_edges)
        ),
        "energy_label_scale_eV_per_atom": energy_scale,
        "force_label_scale_eV_A": force_scale,
        "center_energy_per_batch": bool(args.center_energy_per_batch),
        "paired_delta_boundary_condition": (
            train_summary.boundary_condition if train_summary is not None else None
        ),
        "train_h5_sha256": _sha256(train_h5),
        "val_h5_sha256": _sha256(val_h5),
    })
    if train_summary is not None:
        ck2["training_hyperparameters"]["paired_delta_provenance"] = {
            "base_method": train_summary.base_method,
            "reference_method": train_summary.reference_method,
            "reference_backend": train_summary.reference_backend,
            "reference_settings_sha256": train_summary.reference_settings_sha256,
            "boundary_condition": train_summary.boundary_condition,
            "train_frames": train_summary.num_frames,
            "validation_frames": val_summary.num_frames,
        }
    torch.save(ck2, args.checkpoint)
    print(f"saved -> {args.checkpoint}")


if __name__ == "__main__":
    main(legacy_d3=True)
