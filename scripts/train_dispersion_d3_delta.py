#!/usr/bin/env python3
"""Fit a frozen-backbone dispersion head to exact paired D3-delta labels.

The input H5 labels must already be
E(PBE+D3)-E(PBE) and F(PBE+D3)-F(PBE).  They must *not* have the short-range
backbone subtracted again.  The prediction is isolated by subtracting a frozen
backbone twin from the full model.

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
import json
import logging
import math
import os
from pathlib import Path

import h5py
import numpy as np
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-prefix", default="train")
    ap.add_argument("--val-prefix", default="val")
    ap.add_argument("--backbone-checkpoint", required=True, help="frozen short-range backbone (model_sr.pth)")
    ap.add_argument("--backbone-data-dir", default=None,
                    help="training-data directory used to reconstruct legacy backbone statistics")
    ap.add_argument("--mode", choices=["c6", "mbd"], default="c6")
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
    ap.add_argument("--max-radius", type=float, default=3.0)
    ap.add_argument("--dispersion-cutoff", type=float, default=8.0)
    ap.add_argument("--dispersion-switch-start", type=float, default=0.0)
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--force-weight", type=float, default=1.0)
    ap.add_argument("--energy-scale", type=float, default=0.0,
                    help="label scale in eV/atom; <=0 computes it from the training H5")
    ap.add_argument("--force-scale", type=float, default=0.0,
                    help="label scale in eV/A; <=0 computes it from the training H5")
    ap.add_argument("--center-energy-per-batch", action="store_true",
                    help="remove per-batch mean from target and prediction (off for exact D3 labels)")
    ap.add_argument("--disable-explicit-dispersion-edges", action="store_true",
                    help="ablation: ignore stored 12 A edges and use only the regular graph")
    ap.add_argument("--c6-prior", type=float, default=None,
                    help="initialize c6_head final bias so softplus(bias)~c6_prior")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle train loader (default False: keep source-grouped order so "
                    "per-batch mean-removal == per-source mean-removal; set batch_size to the "
                    "per-source frame count, e.g. 11)")
    ap.add_argument("--shuffle-label", action="store_true",
                    help="control: permute energy labels within each batch (labels no longer "
                    "match structures -> a working dispersion channel must fail)")
    ap.add_argument("--freeze-head", action="store_true",
                    help="control: freeze c6/r0 heads at the C6-prior init, train only s6")
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="Also save a milestone every N completed epochs (0 disables).")
    ap.add_argument("--preflight-only", action="store_true",
                    help="Validate data, rebuild the backbone, and run one held-out pass only.")
    args = ap.parse_args(argv)

    if os.path.exists(args.checkpoint):
        raise FileExistsError(f"refusing to overwrite checkpoint: {args.checkpoint}")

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
    m_args = parser.parse_args(model_args)
    from mace_ictc.cli.train_mbd_monitor import (
        build_model_from_args as _bma,
        _atomic_inter_scale_shift_from_h5,
        _avg_num_neighbors_from_h5,
    )
    train_h5 = os.path.join(args.data_dir, f"processed_{args.train_prefix}.h5")
    measured_energy_scale, measured_force_scale = _validate_and_measure_h5(
        train_h5, args.dispersion_cutoff
    )
    val_h5 = os.path.join(args.data_dir, f"processed_{args.val_prefix}.h5")
    _validate_and_measure_h5(val_h5, args.dispersion_cutoff)
    energy_scale = float(args.energy_scale) if args.energy_scale > 0 else measured_energy_scale
    force_scale = float(args.force_scale) if args.force_scale > 0 else measured_force_scale
    print(f"[d3-delta] normalized label scales: energy={energy_scale:.6e} eV/atom "
          f"force={force_scale:.6e} eV/A")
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
        for k in ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"):
            if extras and k in extras:
                fwd[k] = extras[k].to(device)
        missing = {"dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts"}.difference(fwd)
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
            # H5 y is delta_E_D3 / natoms and force is already delta_F_D3.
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

    train_h5_sha256 = _sha256(train_h5)
    val_h5_sha256 = _sha256(val_h5)

    def save_checkpoint(path, epoch, *, kind, val_loss):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ck2 = dict(ck)
        ck2["e3trans_state_dict"] = model.state_dict()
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
            "target_mode": "paired_d3_delta",
            "checkpoint_kind": kind,
            "validation_residual_loss": float(val_loss),
            "explicit_dispersion_edges": True,
            "used_explicit_dispersion_edges": not bool(args.disable_explicit_dispersion_edges),
            "energy_label_scale_eV_per_atom": energy_scale,
            "force_label_scale_eV_A": force_scale,
            "center_energy_per_batch": bool(args.center_energy_per_batch),
            "train_h5_sha256": train_h5_sha256,
            "val_h5_sha256": val_h5_sha256,
        })
        torch.save(ck2, path)
        print(f"saved {kind} -> {path}", flush=True)

    preflight_loss = run_epoch(val_loader, training=False)
    if not math.isfinite(preflight_loss):
        raise FloatingPointError(f"non-finite preflight residual loss: {preflight_loss}")
    print(f"[preflight] heldout_res_loss={preflight_loss:.6f}", flush=True)
    if args.preflight_only:
        print("[preflight] PASS; exiting before optimization", flush=True)
        return

    final_val_loss = preflight_loss
    for ep in range(args.epochs):
        tr = run_epoch(train_loader, training=True)
        va = run_epoch(val_loader, training=False)
        if not math.isfinite(tr) or not math.isfinite(va):
            raise FloatingPointError(
                f"non-finite residual metric at epoch {ep}: train={tr} val={va}"
            )
        final_val_loss = va
        print(f"[epoch {ep}] train_res_loss={tr:.4f} val_res_loss={va:.4f}", flush=True)
        if args.checkpoint_every > 0 and (ep + 1) % args.checkpoint_every == 0:
            base = Path(args.checkpoint)
            milestone = base.with_name(
                f"{base.stem}_epoch{ep + 1:04d}{base.suffix}"
            )
            save_checkpoint(
                milestone,
                ep,
                kind=f"milestone_epoch_{ep + 1}",
                val_loss=va,
            )

    save_checkpoint(
        args.checkpoint,
        args.epochs,
        kind="final",
        val_loss=final_val_loss,
    )


if __name__ == "__main__":
    main()
