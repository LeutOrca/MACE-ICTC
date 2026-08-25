#!/usr/bin/env python3
"""Train MACE-ICTC with MBD/l=2 diagnostic collection.

Collects per-epoch diagnostics:
  - l=2 feature statistics (norm, distribution)
  - Anisotropic MBD health (gate, d_raw, B eigenvalues, rho_M, PD guard)

Usage (Eager):
    python -m mace_ictc.cli.train_mbd_monitor \
        --data-dir DATA --channels 32 --lmax 2 --num-interaction 1 \
        --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
        --epochs 20 --device cuda --dtype float64 \
        --diagnostics-dir out/eager/diagnostics

Usage (make_fx):
    python -m mace_ictc.cli.train_mbd_monitor \
        --data-dir DATA --channels 32 --lmax 2 --num-interaction 1 \
        --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
        --train-makefx-compile --makefx-buckets 4 \
        --epochs 20 --device cuda --dtype float64 \
        --diagnostics-dir out/makefx/diagnostics
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from typing import Any

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from mace_ictc.data import H5Dataset, collate_fn_h5, BucketBatchSampler
from mace_ictc.models.pure_cartesian_ictd_fix import PureCartesianICTDFix
from mace_ictc.models.pure_cartesian_ictd_layers import _split_irreps
from mace_ictc.utils.config import ModelConfig
from mace_ictc.training.train_loop import ForceTrainer, _DEFAULT_E0_KEYS, _DEFAULT_E0_VALUES, disable_tf32


def _collect_l2_diagnostics(model: PureCartesianICTDFix, batch_args: dict) -> dict:
    """Run one eager forward with diagnostics capture: l2 features + MBD health."""
    pos = batch_args["pos"]
    A = batch_args["A"]
    batch_idx = batch_args["batch_idx"]
    edge_src = batch_args["edge_src"]
    edge_dst = batch_args["edge_dst"]
    edge_shifts = batch_args["edge_shifts"]
    cell = batch_args["cell"]
    dispersion_edges = batch_args.get("dispersion_edges")

    model.eval()
    diag: dict[str, Any] = {}

    with torch.no_grad():
        # Run the model forward up to the point where l2 is extracted.
        # We replicate the key parts of the forward method to capture internals.
        dtype = next(model.parameters()).dtype
        pos = pos.to(dtype=dtype)
        cell = cell.to(dtype=dtype)
        edge_shifts = edge_shifts.to(dtype=dtype)

        # Edge vectors (mirrors pure_cartesian_ictd_fix.py forward)
        edge_batch_idx = batch_idx[edge_src.long()]
        edge_cells = cell[edge_batch_idx]
        # edge_shifts: [E, 3], edge_cells: [E, 3, 3]
        if edge_shifts.dim() == 1:
            edge_shifts = edge_shifts.view(-1, 3)
        shift_vecs = torch.einsum("ni,nij->nj", edge_shifts.to(dtype=dtype), edge_cells.to(dtype=dtype))
        edge_vec = pos[edge_dst] - pos[edge_src] + shift_vecs
        edge_length = edge_vec.norm(dim=1)
        n = edge_vec / edge_length.clamp(min=1e-8).unsqueeze(-1)

        from mace_ictc.models.ictd_irreps import direction_harmonics_all
        Y_list = direction_harmonics_all(n.to(dtype=dtype), model.ictd_fix_edge_lmax)
        if model.angular_basis == "e3nn":
            Y_list = [Y_list[l] @ model._e3nn_q_blocks[l].to(dtype=Y_list[l].dtype, device=Y_list[l].device)
                      for l in range(model.ictd_fix_edge_lmax + 1)]
        edge_attrs = {l: Y_list[l].to(dtype=dtype).unsqueeze(-2) for l in range(model.ictd_fix_edge_lmax + 1)}
        from mace_ictc.models.radial_basis import mace_radial_embedding
        edge_feats = mace_radial_embedding(
            edge_length, r_max=model.max_radius, number_of_basis=model.number_of_basis,
            function_type=model.function_type, polynomial_cutoff_p=model.polynomial_cutoff_p,
            sqrt_num_basis_norm=model.radial_sqrt_num_basis,
        ).to(dtype=dtype)

        edge_index = torch.stack([edge_src, edge_dst], dim=0)
        A_long = A.long()
        compact_idx = model.atomic_number_to_index[A_long]
        node_attrs = torch.nn.functional.one_hot(compact_idx, num_classes=model.num_elements).to(dtype=dtype)
        h = model.node_embedding(node_attrs)

        # Run through interactions to get last_preproduct_state
        last_preproduct_state = None
        for layer_idx, (interaction, product) in enumerate(zip(model.interactions, model.products)):
            message, sc = interaction(
                node_attrs=node_attrs, node_feats=h, edge_attrs=edge_attrs,
                edge_feats=edge_feats, edge_index=edge_index, edge_mask=None,
                edge_env=None, node_type_idx=compact_idx, sync_after_scatter=None,
            )
            h = product(node_feats=message, sc=sc, node_attrs=node_attrs)
            if layer_idx == model.num_interaction - 1:
                last_preproduct_state = message

        # Extract l=2 features from last pre-product state
        if last_preproduct_state is not None and model.lmax >= 2:
            l2_blocks = _split_irreps(last_preproduct_state, model.channels, model.lmax)
            disp_l2 = l2_blocks[2]  # [N, channels, 5]
            diag["l2_norm_per_atom"] = disp_l2.norm(dim=(-2, -1)).cpu().numpy().tolist()
            diag["l2_norm_mean"] = float(disp_l2.norm(dim=(-2, -1)).mean().cpu())
            diag["l2_norm_std"] = float(disp_l2.norm(dim=(-2, -1)).std().cpu())
            diag["l2_norm_max"] = float(disp_l2.norm(dim=(-2, -1)).max().cpu())
            diag["l2_channel_norm"] = disp_l2.norm(dim=-1).cpu().numpy().tolist()

        # Now run MBD diagnostics if the model has dispersion
        if model.dispersion is not None:
            last_state = h
            if last_state.shape[-1] == model.channels:
                disp_feat = last_state
            else:
                disp_feat = _split_irreps(last_state, model.channels, model.lmax)[0].reshape(
                    last_state.shape[0], model.channels
                )
            term = model.dispersion.term
            for label, head, floor in (
                ("c6", getattr(term, "c6_head", None), 0.0),
                ("r0", getattr(term, "r0_head", None), float(getattr(term, "r0_floor", 0.0))),
                ("alpha", getattr(term, "alpha_head", None), float(getattr(term, "alpha_floor", 0.0))),
                ("omega", getattr(term, "omega_head", None), float(getattr(term, "omega_floor", 0.0))),
            ):
                if head is not None:
                    values = torch.nn.functional.softplus(head(disp_feat)).squeeze(-1) + floor
                    diag[f"{label}_min"] = float(values.min().cpu())
                    diag[f"{label}_median"] = float(values.median().cpu())
                    diag[f"{label}_max"] = float(values.max().cpu())
                    diag[f"{label}_floor"] = floor
            if hasattr(term, "coupling_scale"):
                diag["coupling_scale"] = float(term.coupling_scale.detach().cpu())
            if not hasattr(term, "run_diagnostics"):
                return diag
            diag_src, diag_dst, diag_vec = edge_src, edge_dst, edge_vec
            if dispersion_edges is not None:
                diag_src, diag_dst, diag_shifts = dispersion_edges
                diag_cells = cell[batch_idx[diag_src.long()]]
                diag_vec = pos[diag_dst] - pos[diag_src] + torch.einsum(
                    "ni,nij->nj", diag_shifts.to(dtype=dtype), diag_cells.to(dtype=dtype)
                )
            disp_diag = model.dispersion.term.run_diagnostics(
                node_feats=disp_feat,
                batch=batch_idx,
                edge_src=diag_src,
                edge_dst=diag_dst,
                edge_vec=diag_vec,
                l2_feats=disp_l2 if last_preproduct_state is not None and model.lmax >= 2 else None,
                cell=cell,
            )
            diag["mbd"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in disp_diag.items()}

    return diag


class MBDMonitor:
    """Collects and saves per-epoch MBD/l=2 diagnostics during training."""

    def __init__(self, diagnostics_dir: str):
        self.diag_dir = diagnostics_dir
        os.makedirs(diagnostics_dir, exist_ok=True)
        self.all_epochs: list[dict] = []

    def collect(self, epoch: int, model: PureCartesianICTDFix,
                val_loader, device: torch.device) -> dict:
        """Collect diagnostics for one val batch."""
        model.eval()
        diag = {"epoch": epoch, "timestamp": time.time()}

        batch = next(iter(val_loader))
        if batch is None:
            return diag

        pos = batch[0].to(device)
        A = batch[1].to(device)
        batch_idx = batch[2].to(device)
        # batch[3] = force, batch[4] = target_energy (skipped for diagnostics)
        edge_src = batch[5].to(device)
        edge_dst = batch[6].to(device)
        edge_shifts = batch[7].to(device)
        cell = batch[8].to(device)

        batch_args = {
            "pos": pos, "A": A, "batch_idx": batch_idx,
            "edge_src": edge_src, "edge_dst": edge_dst,
            "edge_shifts": edge_shifts, "cell": cell,
        }
        extras = batch[10] if len(batch) > 10 else {}
        if all(k in extras for k in ("dispersion_edge_src", "dispersion_edge_dst", "dispersion_edge_shifts")):
            batch_args["dispersion_edges"] = (
                extras["dispersion_edge_src"].to(device),
                extras["dispersion_edge_dst"].to(device),
                extras["dispersion_edge_shifts"].to(device),
            )
        diag.update(_collect_l2_diagnostics(model, batch_args))

        self.all_epochs.append(diag)
        return diag

    def save(self, epoch: int, diag: dict) -> None:
        path = os.path.join(self.diag_dir, f"epoch_{epoch:04d}.json")
        diag_copy = {}
        for k, v in diag.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                diag_copy[k] = v
            elif isinstance(v, dict):
                diag_copy[k] = {sk: sv for sk, sv in v.items()
                                if isinstance(sv, (str, int, float, bool, type(None), list))}
            elif isinstance(v, list):
                diag_copy[k] = v
        with open(path, "w") as f:
            json.dump(diag_copy, f, indent=2)

    def save_summary(self) -> None:
        path = os.path.join(self.diag_dir, "diagnostics_summary.json")
        summary = []
        for d in self.all_epochs:
            s = {}
            for k, v in d.items():
                if isinstance(v, (str, int, float, bool, type(None))):
                    s[k] = v
                elif isinstance(v, dict):
                    s[k] = {sk: sv for sk, sv in v.items()
                             if isinstance(sv, (str, int, float, bool, type(None)))}
            summary.append(s)
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)


class MBDMonitorTrainer(ForceTrainer):
    """ForceTrainer with per-epoch MBD diagnostic collection."""

    def __init__(self, *args, diagnostics_dir: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._mbd_monitor = MBDMonitor(diagnostics_dir) if diagnostics_dir else None

    def fit(self, epochs=None, start_epoch: int = 0):
        import logging as _logging
        _log = _logging.getLogger(__name__)
        epochs = int(epochs) if epochs is not None else self.epochs
        best = math.inf
        if int(start_epoch) > 0 and self.val_loader is not None:
            resumed_val = self._val_pass()
            best = self._broadcast_float(resumed_val["total_loss"])
            if self.main_process:
                _log.info(
                    "resume baseline at epoch=%d: val loss=%.6f "
                    "Frmse=%.6f Ermse=%.6f",
                    int(start_epoch),
                    resumed_val["total_loss"],
                    resumed_val["force_rmse"],
                    resumed_val["energy_rmse_avg"],
                )
        for epoch in range(int(start_epoch), epochs):
            if self._reached_max_steps():
                break
            self._maybe_activate_stage_two(epoch)
            tr = self.train_epoch(epoch)

            # --- MBD Diagnostics (after each training epoch) ---
            if self._mbd_monitor is not None and self.val_loader is not None and self.main_process:
                try:
                    raw_model = self.model.module if hasattr(self.model, "module") else self.model
                    diag = self._mbd_monitor.collect(epoch, raw_model, self.val_loader, self.device)
                    self._mbd_monitor.save(epoch, diag)
                    mbd = diag.get("mbd", {})
                    l2_n = diag.get("l2_norm_mean", 0)
                    gate = mbd.get("gate_mean", 0)
                    rho = mbd.get("rho_M_max", 0)
                    pd = mbd.get("pd_guard_triggered", 0)
                    bmin = mbd.get("B_eigval_min_mean", 0)
                    msg = (f"[diag] epoch={epoch} l2_norm={l2_n:.4e} gate={gate:.4f} "
                           f"B_eig_min={bmin:.4e} rho_M={rho:.4f} pd_guard={pd}")
                    _log.info(msg)
                    print(msg, flush=True)
                except Exception as e:
                    _log.warning("MBD diagnostics collection failed at epoch %d: %s", epoch, e)

            sterm = f" S={tr['stress_loss']:.4f}" if self.c > 0 else ""
            phase = "stage2" if self._stage_two_active else "stage1"
            msg = (f"[epoch {epoch} step {self.global_step} {phase}] train loss={tr['total_loss']:.4f} "
                   f"E={tr['energy_loss']:.4f} F={tr['force_loss']:.4f}{sterm} "
                   f"Frmse={tr['force_rmse']:.4f} ({tr['time']:.1f}s)")
            if self.val_loader is not None and self.main_process:
                va = self._val_pass()
                msg += (f" | val loss={va['total_loss']:.4f} "
                        f"Frmse={va['force_rmse']:.4f} Ermse={va['energy_rmse_avg']:.4f}")
                cur = va["total_loss"]
            else:
                cur = tr["total_loss"]
            cur = self._broadcast_float(cur)
            if self.main_process:
                _log.info(msg)
                print(msg, flush=True)
            self._step_scheduler_after_epoch(cur)
            improved = cur < best
            if improved:
                best = cur
            should_save = self.checkpoint_path is not None and improved
            if should_save:
                self._sync_dispersion_graph_observation()
                if self.main_process:
                    self.save_checkpoint(self.checkpoint_path, epoch=epoch)
            if self._dist_ready():
                dist.barrier()
            if self._reached_max_steps():
                break
        if self._mbd_monitor is not None:
            self._mbd_monitor.save_summary()
        return best


# Standard train.py imports (for model building etc)
def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _set_global_seed(seed):
    if seed is None:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def _avg_num_neighbors_from_h5(path):
    tot_e = tot_n = 0
    with h5py.File(path, "r") as f:
        for k in f.keys():
            tot_e += int(f[k]["edge_src"].shape[0])
            tot_n += int(f[k]["pos"].shape[0])
    return float(tot_e) / max(tot_n, 1)


def _hidden_irreps(channels, lmax):
    from e3nn import o3
    return o3.Irreps(" + ".join(f"{int(channels)}x{l}{'e' if l%2==0 else 'o'}" for l in range(int(lmax)+1)))


def _atomic_inter_scale_shift_from_h5(path, *, atomic_energy_keys, atomic_energy_values, scaling):
    if scaling == "no_scaling":
        return 1.0, 0.0
    e0_by_z = {int(k): float(v) for k, v in zip(atomic_energy_keys, atomic_energy_values)}
    atom_inter = []
    force_sq_sum = 0.0
    n_f = 0
    with h5py.File(path, "r") as f:
        for k in f.keys():
            A = f[k]["A"][:]
            y = float(f[k]["y"][()])
            force = f[k]["force"][:]
            e0 = sum(e0_by_z.get(int(a), 0.0) for a in A)
            n_atom = len(A)
            atom_inter.append((y - e0) / n_atom)
            force_sq_sum += float((force ** 2).sum())
            n_f += force.size
    arr = np.array(atom_inter, dtype=np.float64)
    mean = float(arr.mean())
    if scaling == "rms_forces_scaling":
        scale = math.sqrt(force_sq_sum / max(n_f, 1))
    else:
        scale = float(arr.std()) if len(arr) > 1 else 1.0
    return max(scale, 1e-10), mean


def build_model_from_args(args, device, dtype, ann, scale, shift, atomic_numbers):
    cfg = ModelConfig(dtype=dtype)
    cfg.channel_in = args.channels
    cfg.irreps_output_conv_channels = args.channels
    cfg.lmax = args.lmax
    max_ell = args.lmax if args.max_ell is None else args.max_ell
    return PureCartesianICTDFix(
        max_embed_radius=args.max_radius,
        main_max_radius=args.max_radius,
        main_number_of_basis=args.num_basis,
        hidden_dim_conv=args.channels,
        hidden_dim_sh=cfg.get_hidden_dim_sh(),
        hidden_dim=64,
        channel_in2=32,
        embedding_dim=16,
        max_atomvalue=10,
        atomic_numbers=list(atomic_numbers),
        output_size=8,
        embed_size=cfg.embed_size,
        main_hidden_sizes3=cfg.main_hidden_sizes3,
        num_layers=cfg.num_layers,
        num_interaction=args.num_interaction,
        function_type_main=args.function_type,
        lmax=args.lmax,
        ictd_fix_route=args.route,
        ictd_fix_product_backend=args.product_backend,
        ictd_fix_fusion_scale_init=1.0,
        ictd_fix_fusion_heads=1,
        save_contraction_order=args.correlation,
        avg_num_neighbors=float(ann),
        internal_compute_dtype=dtype,
        device=device,
        ictd_fix_interaction_init=args.interaction_init,
        ictd_fix_conv_tp_scale_init=args.conv_tp_scale_init,
        ictd_fix_use_reduced_cg=args.use_reduced_cg,
        ictd_fix_first_layer_self_connection=args.first_layer_self_connection,
        ictd_fix_interaction_scale=args.interaction_scale,
        ictd_fix_edge_lmax=max_ell,
        polynomial_cutoff_p=args.polynomial_cutoff_p,
        angular_basis=args.angular_basis,
        ictd_fix_readout_hidden_channels=args.readout_hidden_channels,
        radial_sqrt_num_basis=args.radial_sqrt_num_basis,
        energy_output_scale=float(scale),
        energy_output_scale_enabled=(args.scaling != "no_scaling"),
        energy_output_shift=float(shift),
        energy_output_shift_enabled=(args.scaling != "no_scaling"),
        long_range_dispersion_mode=args.long_range_dispersion_mode,
        dispersion_cutoff=args.dispersion_cutoff,
        dispersion_switch_start=args.dispersion_switch_start,
        dispersion_slq_num_probes=args.dispersion_slq_num_probes,
        dispersion_slq_lanczos_steps=args.dispersion_slq_lanczos_steps,
        mbd_operator_backend=args.mbd_operator_backend,
        mbd_pme_mesh_size=args.mbd_pme_mesh_size,
        mbd_pme_assignment=args.mbd_pme_assignment,
        mbd_pme_k_norm_floor=args.mbd_pme_k_norm_floor,
        mbd_pme_assignment_window_floor=args.mbd_pme_assignment_window_floor,
        mbd_pme_ewald_alpha_prefactor=args.mbd_pme_ewald_alpha_prefactor,
        mbd_anisotropic_polarizability=args.mbd_anisotropic_polarizability,
    ).to(device=device, dtype=dtype)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)

    # Re-use the standard train.py argument parser
    from mace_ictc.cli.train import build_arg_parser

    ap = build_arg_parser()
    ap.add_argument("--diagnostics-dir", default=None,
                    help="Directory to save per-epoch MBD/l=2 diagnostics JSON files.")
    ap.add_argument("--mbd-coupling-scale-init", type=float, default=None,
                    help="Override the initial MBD coupling_scale (default 0.03).")
    args = ap.parse_args(argv)

    disable_tf32()
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    device = torch.device(args.device)
    _set_global_seed(args.seed)

    # Datasets
    train_ds = H5Dataset(prefix=args.train_prefix, data_dir=args.data_dir)
    val_h5 = os.path.join(args.data_dir, f"processed_{args.val_prefix}.h5")
    val_ds = H5Dataset(prefix=args.val_prefix, data_dir=args.data_dir) if os.path.exists(val_h5) else None

    train_h5 = os.path.join(args.data_dir, f"processed_{args.train_prefix}.h5")
    ann = args.avg_num_neighbors if args.avg_num_neighbors else _avg_num_neighbors_from_h5(train_h5)

    aek = aev = None
    if args.atomic_energy_keys and args.atomic_energy_values:
        aek = [int(x) for x in args.atomic_energy_keys.split(",")]
        aev = [float(x) for x in args.atomic_energy_values.split(",")]
    atomic_numbers = aek if aek is not None else [1, 6, 7, 8]
    aek = aek if aek is not None else _DEFAULT_E0_KEYS
    aev = aev if aev is not None else _DEFAULT_E0_VALUES

    scale, shift = _atomic_inter_scale_shift_from_h5(
        train_h5, atomic_energy_keys=aek, atomic_energy_values=aev, scaling=args.scaling,
    )
    log.info("avg_num_neighbors=%.4f  scale=%.6f  shift=%.6f", ann, scale, shift)

    model = build_model_from_args(args, device, dtype, ann, scale, shift, atomic_numbers)

    # Override MBD coupling_scale initial value if specified
    if args.mbd_coupling_scale_init is not None:
        cs = float(args.mbd_coupling_scale_init)
        found = 0
        for m in model.modules():
            if hasattr(m, 'coupling_scale'):
                m.coupling_scale.data.fill_(cs)
                found += 1
        log.info("Overrode MBD coupling_scale_init=%.4f on %d module(s)", cs, found)

    # Build data loaders
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=args.shuffle,
        num_workers=args.num_workers, collate_fn=collate_fn_h5, pin_memory=(device.type == "cuda"),
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_fn_h5, pin_memory=(device.type == "cuda"),
        )

    # Preserve the architecture needed for exact deployment reconstruction.
    # This metadata does not change optimization; it only closes the historical
    # monitored-trainer checkpoint gap.
    extra_hparams = {
        "num_interaction": int(args.num_interaction),
        "invariant_channels": int(args.invariant_channels),
        "ictd_fix_route": args.route,
        "ictd_fix_product_backend": args.product_backend,
        "ictd_fix_use_reduced_cg": bool(args.use_reduced_cg),
        "ictd_fix_first_layer_self_connection": bool(args.first_layer_self_connection),
        "ictd_fix_interaction_scale": args.interaction_scale,
        "ictd_fix_conv_tp_scale_init": args.conv_tp_scale_init,
        "ictd_fix_interaction_init": args.interaction_init,
        "ictd_fix_edge_lmax": (args.lmax if args.max_ell is None else args.max_ell),
        "ictd_fix_readout_hidden_channels": int(args.readout_hidden_channels),
        "save_contraction_order": int(args.correlation),
        "polynomial_cutoff_p": args.polynomial_cutoff_p,
        "angular_basis": args.angular_basis,
        "radial_sqrt_num_basis": bool(args.radial_sqrt_num_basis),
        "avg_num_neighbors": float(ann),
        "long_range_dispersion_mode": args.long_range_dispersion_mode,
        "long_range_dispersion": bool(args.long_range_dispersion_mode != "none"),
        "dispersion_cutoff": float(args.dispersion_cutoff),
        "dispersion_switch_start": float(args.dispersion_switch_start),
        "dispersion_slq_num_probes": int(args.dispersion_slq_num_probes),
        "dispersion_slq_lanczos_steps": int(args.dispersion_slq_lanczos_steps),
        "mbd_operator_backend": args.mbd_operator_backend,
        "mbd_anisotropic_polarizability": bool(args.mbd_anisotropic_polarizability),
        "atomic_numbers": list(atomic_numbers),
        "internal_compute_dtype": dtype,
    }

    trainer = MBDMonitorTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=str(device),
        dtype=dtype,
        max_radius=args.max_radius,
        energy_weight=args.energy_weight,
        force_weight=args.force_weight,
        stress_weight=args.stress_weight,
        force_shift_value=args.force_shift_value,
        loss_type=args.loss,
        loss_beta=args.loss_beta,
        atomic_energy_keys=aek,
        atomic_energy_values=aev,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        lr_scheduler=args.lr_scheduler,
        warmup_batches=args.warmup_batches,
        epochs=args.epochs,
        max_steps=args.max_steps,
        max_grad_norm=args.max_grad_norm,
        train_makefx_compile=args.train_makefx_compile,
        log_interval=args.log_interval,
        checkpoint_path=args.checkpoint,
        extra_hparams=extra_hparams,
        diagnostics_dir=args.diagnostics_dir,
    )
    start_epoch = 0
    if args.resume_checkpoint:
        start_epoch = trainer.load_checkpoint(
            args.resume_checkpoint,
            training_state=bool(args.resume_training_state),
            strict=not args.finetune,
        )
        log.info(
            "Resuming monitored training from %s at epoch %d",
            args.resume_checkpoint,
            start_epoch,
        )
    if args.eval_only:
        if not args.resume_checkpoint:
            raise ValueError("--eval-only requires --resume-checkpoint")
        val = trainer._val_pass()
        print(
            f"[EVAL-ONLY] ckpt={args.resume_checkpoint}\n"
            f"  val total_loss={val['total_loss']:.4f}\n"
            f"  RMSE: Frmse={val['force_rmse']:.4f} eV/A "
            f"Ermse={val['energy_rmse_avg']:.4f} eV/atom\n"
            f"  MAE: Fmae={val['force_mae']:.4f} eV/A "
            f"Emae={val['energy_mae_avg']:.4f} eV/atom",
            flush=True,
        )
        return
    trainer.fit(epochs=args.epochs, start_epoch=start_epoch)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
