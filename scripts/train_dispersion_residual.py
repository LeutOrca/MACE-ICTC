#!/usr/bin/env python3
"""Residual-label dispersion training: freeze the short-range backbone and fit
the dispersion head to the *interlayer residual* E_disp = E_DFT - E_backbone.

Why:  total-energy training forces the dispersion head to compete with the
backbone (the backbone already explains most of the training-window energy, so
the optimizer drives C6 -> 0).  Fitting the head to the residual removes that
competition:  the target explicitly carries the part the backbone cannot
express (the interlayer response beyond the backbone cutoff).

Loss (per batch):
  E_res_target  = E_DFT - E_backbone.detach()          (per graph)
  F_res_target  = F_ref - F_backbone.detach()          (per atom)
  E_disp_pred   = E_pred_total - E_backbone.detach()   (dispersion-only energy)
  F_disp_pred   = F_pred_total - F_backbone.detach()   (dispersion-only forces)
  loss = a * SmoothL1(E_disp_pred, E_res_target) + b * SmoothL1(F_disp_pred, F_res_target)
Only dispersion.* parameters receive gradients.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.utils.config import ModelConfig
from mace_ictc.models.pure_cartesian_ictd_fix import PureCartesianICTDFix
from mace_ictc.training.train_loop import _DEFAULT_E0_KEYS, _DEFAULT_E0_VALUES
from mace_ictc.utils.checkpoint_metadata import (
    build_dispersion_model_hyperparameters,
    get_arch_metadata,
    get_checkpoint_e3_state_dict,
    load_checkpoint_model_state,
    resolve_checkpoint_build_architecture,
    resolve_checkpoint_model_statistics,
)

log = logging.getLogger("residual_disp")


def _mol_sum(x, batch_idx):
    from mace_ictc.utils.scatter import scatter
    return scatter(x.squeeze(-1), batch_idx, dim=0, reduce="sum")


def _smooth_l1(pred, target, beta=0.5):
    return torch.nn.functional.smooth_l1_loss(pred, target, beta=beta)


RESIDUAL_MODES = ("c6", "mbd-isotropic", "mbd-anisotropic")


def configure_residual_trainability(model):
    """Freeze the backbone and return the dispersion-only parameters."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("dispersion."))
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def require_explicit_dispersion_edges(batch):
    extras = batch[10] if len(batch) > 10 else {}
    names = ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts")
    missing = [name for name in names if name not in extras]
    if missing:
        raise RuntimeError(
            "residual dispersion training requires explicit H5 dispersion_edge_*; "
            f"missing {missing} (dynamic/short-edge fallback is forbidden)"
        )
    return tuple(extras[name] for name in names)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-prefix", default="train")
    ap.add_argument("--val-prefix", default="val")
    ap.add_argument("--backbone-checkpoint", required=True, help="frozen short-range backbone (model_sr.pth)")
    ap.add_argument("--backbone-data-dir", default=None,
                    help="training-data directory used to reconstruct legacy backbone statistics")
    ap.add_argument("--mode", choices=RESIDUAL_MODES, default="c6")
    ap.add_argument("--checkpoint", default="model_disp_residual.pth")
    ap.add_argument("--final-checkpoint", default=None)
    ap.add_argument("--metrics-csv", default=None)
    ap.add_argument("--diagnostics-dir", default=None)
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
    ap.add_argument("--max-radius", type=float, default=3.0)
    ap.add_argument("--dispersion-cutoff", type=float, default=8.0)
    ap.add_argument("--dispersion-switch-start", type=float, default=0.0)
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--force-weight", type=float, default=10.0)
    ap.add_argument("--c6-prior", type=float, default=None,
                    help="initialize c6_head final bias so softplus(bias)~c6_prior")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True,
                    help="shuffle training graphs (default true, matching backbone training)")
    ap.add_argument("--shuffle-label", action="store_true",
                    help="control: permute energy labels within each batch (labels no longer "
                    "match structures -> a working dispersion channel must fail)")
    ap.add_argument("--freeze-head", action="store_true",
                    help="control: freeze c6/r0 heads at the C6-prior init, train only s6")
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--expected-backbone-force-rmse", type=float, default=None,
                    help="Abort before training unless a full validation pass reproduces this RMSE.")
    ap.add_argument("--backbone-rmse-tolerance", type=float, default=1e-3)
    ap.add_argument("--preflight-only", action="store_true",
                    help="Run graph/checkpoint/backbone parity validation and exit before optimization.")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="Also save a restartable milestone every N completed epochs (0 disables).")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.set_default_dtype(torch.float64)

    # ---- build model from backbone checkpoint (preserves architecture) ----
    ck = torch.load(args.backbone_checkpoint, map_location="cpu", weights_only=False)
    sd, state_source = get_checkpoint_e3_state_dict(ck)

    th = ck.get("training_hyperparameters", {}) if isinstance(ck.get("training_hyperparameters"), dict) else {}
    architecture = resolve_checkpoint_build_architecture(
        ck,
        state_dict=sd,
        fallback_channels=args.channels,
        fallback_lmax=args.lmax,
        fallback_max_ell=args.max_ell,
        fallback_num_interaction=args.num_interaction,
        fallback_correlation=args.correlation,
        fallback_max_radius=args.max_radius,
    )
    channels = architecture["channels"]
    num_interaction = architecture["num_interaction"]
    correlation = architecture["correlation"]
    max_radius = architecture["max_radius"]
    lmax = architecture["lmax"]
    print(f"[residual] inferred channels={channels} interactions={num_interaction} "
          f"correlation={correlation} max_radius={max_radius} lmax={lmax} "
          f"state={state_source}")

    keys = ck.get("atomic_energy_keys", _DEFAULT_E0_KEYS)
    values = ck.get("atomic_energy_values", _DEFAULT_E0_VALUES)
    keys = [int(k) for k in keys]
    values = [float(v) for v in values]
    atomic_energies = dict(zip(keys, values))

    from mace_ictc.cli.train import build_arg_parser
    parser = build_arg_parser()
    model_args = [
        "--data-dir", args.backbone_data_dir or args.data_dir,
        "--channels", str(channels),
        "--lmax", str(lmax),
        "--max-ell", str(architecture["max_ell"]),
        "--num-interaction", str(num_interaction),
        "--correlation", str(correlation),
        "--function-type", architecture["function_type"],
        "--product-backend", architecture["product_backend"],
        "--max-radius", str(max_radius),
        "--long-range-dispersion-mode", "pairwise-c6" if args.mode == "c6" else "mbd-slq",
        "--dispersion-cutoff", str(args.dispersion_cutoff),
        "--dispersion-switch-start", str(args.dispersion_switch_start),
        "--dtype", "float64",
        "--device", "cpu",
        "--scaling", "rms_forces_scaling",
    ]
    if args.mode == "mbd-anisotropic":
        model_args.append("--mbd-anisotropic")
    if args.mode.startswith("mbd-"):
        model_args.extend([
            "--mbd-operator-backend", "edge_sparse",
            "--dispersion-slq-num-probes", "8",
            "--dispersion-slq-lanczos-steps", "16",
        ])
    m_args = parser.parse_args(model_args)
    from mace_ictc.cli.train_mbd_monitor import (
        build_model_from_args as _bma,
        _atomic_inter_scale_shift_from_h5,
        _avg_num_neighbors_from_h5,
    )
    train_h5 = os.path.join(args.data_dir, f"processed_{args.train_prefix}.h5")
    backbone_train_h5 = os.path.join(
        args.backbone_data_dir or args.data_dir, "processed_train.h5"
    )
    fallback_ann = _avg_num_neighbors_from_h5(backbone_train_h5)
    fallback_scale, fallback_shift = _atomic_inter_scale_shift_from_h5(
        backbone_train_h5,
        atomic_energy_keys=keys,
        atomic_energy_values=values,
        scaling=m_args.scaling,
    )
    statistics = resolve_checkpoint_model_statistics(
        ck,
        fallback_avg_num_neighbors=fallback_ann,
        fallback_energy_output_scale=fallback_scale,
        fallback_energy_output_shift=fallback_shift,
    )
    ann = statistics["avg_num_neighbors"]
    scale = statistics["energy_output_scale"]
    shift = statistics["energy_output_shift"]
    print(f"[residual] avg_num_neighbors={ann:.4f} scale={scale:.6f} shift={shift:.6f}")
    model = _bma(m_args, device, torch.float64, ann, scale, shift, keys)
    load_checkpoint_model_state(
        model,
        sd,
        allow_missing_prefixes=("dispersion.",),
        allow_legacy_energy_output_buffers=not bool(get_arch_metadata(ck)),
    )
    model.to(device)

    # ---- backbone-only twin (no dispersion) for residual computation ----
    backbone_model = copy.deepcopy(model)
    backbone_model.dispersion = None  # remove dispersion term entirely
    backbone_model.to(device)
    for p in backbone_model.parameters():
        p.requires_grad_(False)

    # ---- freeze backbone, keep dispersion trainable ----
    opt_params = configure_residual_trainability(model)
    n_disp = sum(1 for name, p in model.named_parameters() if name.startswith("dispersion.") and p.requires_grad)
    n_back = sum(1 for name, p in model.named_parameters() if not name.startswith("dispersion.") and not p.requires_grad)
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
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.8, patience=50, min_lr=1e-6
    )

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

    def forward_full(batch, *, training):
        (pos, A, batch_idx, force_ref, target_energy, edge_src, edge_dst,
         edge_shifts, cell, stress) = batch[:10]
        disp_src, disp_dst, disp_shifts = require_explicit_dispersion_edges(batch)
        pos = pos.to(device).requires_grad_(True)
        A = A.to(device)
        batch_idx = batch_idx.to(device)
        force_ref = force_ref.to(device)
        target_energy = target_energy.to(device)
        cell = cell.to(device)
        edge_src, edge_dst, edge_shifts = edge_src.to(device), edge_dst.to(device), edge_shifts.to(device)
        fwd = {
            "dispersion_edge_src": disp_src.to(device),
            "dispersion_edge_dst": disp_dst.to(device),
            "dispersion_edge_shifts": disp_shifts.to(device),
        }
        out = model(pos, A, batch_idx, edge_src, edge_dst, edge_shifts, cell, **fwd)
        E_per_atom = out[0] if isinstance(out, tuple) else out
        E_conv_mol = _mol_sum(E_per_atom, batch_idx)
        E0 = torch.tensor([atomic_energies[int(a)] for a in A.detach().cpu()],
                          dtype=pos.dtype, device=device)
        E0_mol = _mol_sum(E0, batch_idx)
        E_total = E_conv_mol + E0_mol
        F_pred = -torch.autograd.grad(E_total.sum(), pos, create_graph=training)[0]
        return E_total, F_pred, (pos, A, batch_idx, force_ref, target_energy, cell)

    def run_epoch(loader, training):
        model.train(training)
        run = {"loss": 0.0, "energy_loss": 0.0, "force_loss": 0.0,
               "total_energy_sq": 0.0, "backbone_energy_sq": 0.0,
               "total_force_sq": 0.0, "backbone_force_sq": 0.0,
               "lr_energy_sq": 0.0, "lr_force_sq": 0.0,
               "energy_n": 0, "force_n": 0, "n": 0, "grad_norm": 0.0}
        for i, batch in enumerate(loader):
            E_total, F_pred, ctx = forward_full(batch, training=training)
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
            # targets are per-atom averaged in this pipeline (y == raw_E / natoms)
            # H5 ``y`` is total graph energy.  Form the total residual first,
            # then normalize per atom exactly as ForceTrainer does.
            E_res_target = ((target_energy - E0_mol_total.detach()) / num_atoms_per_mol).detach()
            F_res_target = (force_ref - F0).detach()
            E_disp_pred = (E_total - E0_mol_total.detach()) / num_atoms_per_mol
            F_disp_pred = F_pred - F0.detach()

            e_loss = _smooth_l1(E_disp_pred, E_res_target)
            f_loss = _smooth_l1(F_disp_pred, F_res_target)
            if args.energy_weight > 0.0:
                # remove per-batch constant offset (backbone E0 baseline): the
                # dispersion head can only express sep-dependent variation.
                if args.shuffle_label:
                    # control: permute targets within the batch (labels decoupled
                    # from structures) using a fixed seed so results are reproducible.
                    g = torch.Generator(device=device).manual_seed(1234)
                    perm = torch.randperm(E_res_target.shape[0], generator=g, device=device)
                    E_res_target = E_res_target[perm]
                e_loss = _smooth_l1(E_disp_pred - E_disp_pred.mean(),
                                    E_res_target - E_res_target.mean())
            loss = args.energy_weight * e_loss + args.force_weight * f_loss
            if training:
                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    opt_params, args.grad_clip if args.grad_clip > 0 else float("inf")
                )
                optimizer.step()
                run["grad_norm"] += float(grad_norm)
            run["loss"] += float(loss.detach())
            run["energy_loss"] += float(e_loss.detach())
            run["force_loss"] += float(f_loss.detach())
            energy_ref_total = target_energy / num_atoms_per_mol
            energy_pred_total = E_total / num_atoms_per_mol
            energy_backbone = E0_mol_total.detach() / num_atoms_per_mol
            run["total_energy_sq"] += float(((energy_pred_total - energy_ref_total) ** 2).sum().detach())
            run["backbone_energy_sq"] += float(((energy_backbone - energy_ref_total) ** 2).sum().detach())
            run["total_force_sq"] += float(((F_pred - force_ref) ** 2).sum().detach())
            run["backbone_force_sq"] += float(((F0 - force_ref) ** 2).sum().detach())
            run["lr_energy_sq"] += float((E_disp_pred ** 2).sum().detach())
            run["lr_force_sq"] += float(((F_pred - F0.detach()) ** 2).sum().detach())
            run["energy_n"] += int(target_energy.numel())
            run["force_n"] += int(force_ref.numel())
            run["n"] += 1
            if i % args.log_interval == 0:
                print(f"  step {i}: loss={float(loss.detach()):.6f} "
                      f"E_res={float(e_loss.detach()):.6f} F_res={float(f_loss.detach()):.6f}",
                      flush=True)
        n = max(run["n"], 1)
        return {
            "loss": run["loss"] / n,
            "energy_loss": run["energy_loss"] / n,
            "force_loss": run["force_loss"] / n,
            "total_energy_rmse": math.sqrt(run["total_energy_sq"] / max(run["energy_n"], 1)),
            "backbone_energy_rmse": math.sqrt(run["backbone_energy_sq"] / max(run["energy_n"], 1)),
            "total_force_rmse": math.sqrt(run["total_force_sq"] / max(run["force_n"], 1)),
            "backbone_force_rmse": math.sqrt(run["backbone_force_sq"] / max(run["force_n"], 1)),
            "long_range_energy_rms": math.sqrt(run["lr_energy_sq"] / max(run["energy_n"], 1)),
            "long_range_force_rms": math.sqrt(run["lr_force_sq"] / max(run["force_n"], 1)),
            "gradient_norm": run["grad_norm"] / n if training else 0.0,
        }

    metrics_path = Path(args.metrics_csv or Path(args.checkpoint).with_name("loss.csv"))
    diagnostics_dir = Path(args.diagnostics_dir or Path(args.checkpoint).with_name("diagnostics"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path, epoch, *, kind, val_loss):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ck2 = dict(ck)
        ck2["e3trans_state_dict"] = model.state_dict()
        ck2["optimizer_state_dict"] = optimizer.state_dict()
        ck2["scheduler_state_dict"] = scheduler.state_dict()
        ck2["epoch"] = int(epoch)
        ck2["max_radius"] = max_radius
        ck2["dispersion_cutoff"] = float(args.dispersion_cutoff)
        ck2["dispersion_switch_start"] = float(args.dispersion_switch_start)
        ck2["model_hyperparameters"] = build_dispersion_model_hyperparameters(
            ck,
            architecture,
            dispersion_mode="pairwise-c6" if args.mode == "c6" else "mbd-slq",
            dispersion_cutoff=args.dispersion_cutoff,
            dispersion_switch_start=args.dispersion_switch_start,
            avg_num_neighbors=ann,
            energy_output_scale=scale,
            energy_output_shift=shift,
        )
        ck2["training_hyperparameters"] = dict(th, **{
            "residual_label_training": True,
            "residual_mode": args.mode,
            "backbone_checkpoint": os.path.abspath(args.backbone_checkpoint),
            "checkpoint_kind": kind,
            "validation_residual_loss": float(val_loss),
            "explicit_dispersion_edges_required": True,
        })
        torch.save(ck2, path)
        print(f"saved {kind} -> {path}", flush=True)

    def collect_diagnostics(epoch):
        from mace_ictc.cli.train_mbd_monitor import _collect_l2_diagnostics
        batch = next(iter(val_loader))
        disp_src, disp_dst, disp_shifts = require_explicit_dispersion_edges(batch)
        payload = {
            "pos": batch[0].to(device), "A": batch[1].to(device),
            "batch_idx": batch[2].to(device), "edge_src": batch[5].to(device),
            "edge_dst": batch[6].to(device), "edge_shifts": batch[7].to(device),
            "cell": batch[8].to(device),
            "dispersion_edges": (disp_src.to(device), disp_dst.to(device), disp_shifts.to(device)),
        }
        diag = _collect_l2_diagnostics(model, payload)
        compact = {k: v for k, v in diag.items() if k not in {"l2_norm_per_atom", "l2_channel_norm"}}
        compact.update({
            "epoch": int(epoch), "mode": args.mode,
            "explicit_dispersion_edges": True,
            "trainable_parameters": [n for n, p in model.named_parameters() if p.requires_grad],
        })
        (diagnostics_dir / f"epoch_{epoch:04d}.json").write_text(json.dumps(compact, indent=2) + "\n")
        return compact

    best = math.inf
    fieldnames = ["epoch"] + [f"train_{k}" for k in (
        "loss", "energy_loss", "force_loss", "total_energy_rmse", "backbone_energy_rmse",
        "total_force_rmse", "backbone_force_rmse", "long_range_energy_rms",
        "long_range_force_rms", "gradient_norm"
    )] + [f"val_{k}" for k in (
        "loss", "energy_loss", "force_loss", "total_energy_rmse", "backbone_energy_rmse",
        "total_force_rmse", "backbone_force_rmse", "long_range_energy_rms", "long_range_force_rms"
    )]
    last_epoch = -1
    preflight = run_epoch(val_loader, training=False)
    print(f"[preflight] backbone_Frmse={preflight['backbone_force_rmse']:.6f} "
          f"backbone_Ermse={preflight['backbone_energy_rmse']:.6f}", flush=True)
    if args.expected_backbone_force_rmse is not None:
        delta = abs(preflight["backbone_force_rmse"] - args.expected_backbone_force_rmse)
        if delta > args.backbone_rmse_tolerance:
            raise RuntimeError(
                "frozen-backbone parity check failed before optimization: "
                f"observed={preflight['backbone_force_rmse']:.6f}, "
                f"expected={args.expected_backbone_force_rmse:.6f}, "
                f"tolerance={args.backbone_rmse_tolerance:.6f}"
            )
    if args.preflight_only:
        print("[preflight] PASS; exiting before optimization", flush=True)
        return
    with metrics_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for ep in range(args.epochs):
            tr = run_epoch(train_loader, training=True)
            va = run_epoch(val_loader, training=False)
            last_epoch = ep
            if not all(math.isfinite(v) for v in (*tr.values(), *va.values())):
                raise FloatingPointError(f"non-finite residual metric at epoch {ep}: train={tr} val={va}")
            scheduler.step(va["loss"])
            row = {"epoch": ep, **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items() if f"val_{k}" in fieldnames}}
            writer.writerow(row)
            stream.flush()
            diag = collect_diagnostics(ep)
            print(f"[epoch {ep}] train_res_loss={tr['loss']:.6f} val_res_loss={va['loss']:.6f} "
                  f"total_Frmse={va['total_force_rmse']:.6f} lr_Frms={va['long_range_force_rms']:.6f}",
                  flush=True)
            if va["loss"] < best:
                best = va["loss"]
                save_checkpoint(args.checkpoint, ep, kind="best_validation", val_loss=best)
            if args.checkpoint_every > 0 and (ep + 1) % args.checkpoint_every == 0:
                base = Path(args.checkpoint)
                milestone = base.with_name(
                    f"{base.stem}_epoch{ep + 1:04d}{base.suffix}"
                )
                save_checkpoint(
                    milestone,
                    ep,
                    kind=f"milestone_epoch_{ep + 1}",
                    val_loss=va["loss"],
                )
            mbd_diag = diag.get("mbd", {})
            if int(mbd_diag.get("pd_guard_triggered", 0)) > 0:
                raise RuntimeError(
                    f"raw-PD gate failed at epoch {ep}: pd_guard_triggered="
                    f"{mbd_diag['pd_guard_triggered']}; retaining negative result"
                )

    final_path = args.final_checkpoint or str(Path(args.checkpoint).with_name("model_final.pth"))
    save_checkpoint(final_path, last_epoch, kind="final", val_loss=va["loss"])


if __name__ == "__main__":
    main()
