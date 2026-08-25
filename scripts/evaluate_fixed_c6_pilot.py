#!/usr/bin/env python3
"""Evaluate the fixed-C6 pilot with matched long-range on/off ablations."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ase.io import iread
from torch.utils.data import DataLoader

from evaluate_remote_force_models import (
    load_calculator,
    load_reference_forces,
    response_metrics,
)
from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.utils.tensor_utils import map_tensor_values


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/absolute/path")
    name, path = value.split("=", 1)
    return name, Path(path)


def describe(values: list[np.ndarray]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "q05": None, "median": None,
                "mean": None, "q95": None, "max": None, "rms": None}
    x = np.concatenate([np.asarray(v).reshape(-1) for v in values]).astype(float)
    return {
        "count": int(x.size),
        "min": float(np.min(x)),
        "q05": float(np.quantile(x, 0.05)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "q95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
        "rms": float(np.sqrt(np.mean(np.square(x)))),
    }


def graph_sum(values: torch.Tensor, batch_idx: torch.Tensor, n_graphs: int) -> torch.Tensor:
    flat = values.reshape(values.shape[0], -1).sum(dim=1)
    out = values.new_zeros(n_graphs)
    return out.index_add(0, batch_idx, flat)


def head_parameter_summary(model: torch.nn.Module) -> dict:
    wrapper = getattr(model, "dispersion", None)
    if wrapper is None:
        return {"mode": "none"}
    term = wrapper.term
    result = {
        "mode": str(wrapper.mode),
        "cutoff_A": float(wrapper.cutoff),
        "parameter_norms": {
            name: float(param.detach().norm().cpu())
            for name, param in term.named_parameters()
        },
    }
    if hasattr(term, "s6"):
        result["s6"] = float(term.s6.detach().cpu())
    if hasattr(term, "coupling_scale"):
        result["coupling_scale"] = float(term.coupling_scale.detach().cpu())
    if hasattr(term, "mbd_beta"):
        result["beta"] = float(term.mbd_beta())
    for name in ("alpha_floor", "omega_floor", "pd_margin"):
        if hasattr(term, name):
            result[name] = float(getattr(term, name))
    return result


def install_head_hook(model: torch.nn.Module, sink: dict[str, list[np.ndarray]]):
    wrapper = getattr(model, "dispersion", None)
    if wrapper is None:
        return None
    term = wrapper.term

    def hook(module, args, kwargs):
        node_feats = args[0]
        with torch.no_grad():
            if wrapper.mode == "pairwise-c6":
                c6 = F.softplus(term.c6_head(node_feats)).squeeze(-1)
                r0 = F.softplus(term.r0_head(node_feats)).squeeze(-1) + term.r0_floor
                sink["c6"].append(c6.detach().cpu().numpy())
                sink["r0_A"].append(r0.detach().cpu().numpy())
            elif wrapper.mode in {"mbd", "mbd-slq"}:
                alpha = F.softplus(term.alpha_head(node_feats)).squeeze(-1) + term.alpha_floor
                omega = F.softplus(term.omega_head(node_feats)).squeeze(-1) + term.omega_floor
                sink["alpha"].append(alpha.detach().cpu().numpy())
                sink["omega"].append(omega.detach().cpu().numpy())
                l2_feats = kwargs.get("l2_feats")
                if hasattr(term, "polarizability_factor"):
                    _, diag = term.polarizability_factor(
                        node_feats, l2_feats, return_diagnostics=True
                    )
                    for key in ("b0", "gate", "B_eigval_min", "l2_norm", "d_raw_fnorm"):
                        if key in diag:
                            sink[key].append(diag[key].detach().cpu().numpy())

    return wrapper.register_forward_pre_hook(hook, with_kwargs=True)


def forward_energy_force(model, batch, keys, values, device):
    pos, A, batch_idx, force_ref, target = batch[:5]
    edge_src, edge_dst, edge_shifts, cell = batch[5:9]
    pos = pos.to(device=device, dtype=torch.float64)
    A = A.to(device=device)
    batch_idx = batch_idx.to(device=device, dtype=torch.long)
    force_ref = force_ref.to(device=device, dtype=torch.float64)
    target = target.to(device=device, dtype=torch.float64).view(-1)
    edge_src = edge_src.to(device=device, dtype=torch.long)
    edge_dst = edge_dst.to(device=device, dtype=torch.long)
    edge_shifts = edge_shifts.to(device=device, dtype=torch.float64)
    cell = cell.to(device=device, dtype=torch.float64)
    n_graphs = int(cell.shape[0])

    pos_leaf = pos.detach().requires_grad_(True)
    out = model(pos_leaf, A, batch_idx, edge_src, edge_dst, edge_shifts, cell)
    e_atom = out[0] if isinstance(out, tuple) else out
    e_conv = graph_sum(e_atom, batch_idx, n_graphs)
    e0_atom = map_tensor_values(A, keys, values).to(device=device, dtype=torch.float64)
    energy = e_conv + graph_sum(e0_atom, batch_idx, n_graphs)
    force = -torch.autograd.grad(energy.sum(), pos_leaf)[0]
    counts = torch.bincount(batch_idx, minlength=n_graphs)
    return energy.detach(), force.detach(), target.detach(), force_ref.detach(), counts.detach(), batch_idx.detach()


def evaluate_split_components(
    name,
    calculator,
    data_dir: Path,
    output_dir: Path,
    batch_size: int,
    split: str,
):
    model = calculator.model
    device = calculator.device
    dataset = H5Dataset(prefix=split, data_dir=str(data_dir))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_fn_h5)
    keys = calculator.keys
    values = calculator.values
    head_values: dict[str, list[np.ndarray]] = defaultdict(list)
    hook = install_head_hook(model, head_values)

    energy_rows = []
    force_rows = []
    totals = defaultdict(float)
    sample_offset = 0
    model.eval()
    for batch in loader:
        energy_on, force_on, target, force_ref, counts, batch_idx = forward_energy_force(
            model, batch, keys, values, device
        )
        saved_dispersion = model.dispersion
        model.dispersion = None
        try:
            energy_off, force_off, _, _, _, _ = forward_energy_force(
                model, batch, keys, values, device
            )
        finally:
            model.dispersion = saved_dispersion
        energy_lr = energy_on - energy_off
        force_lr = force_on - force_off
        n_graphs = int(target.numel())
        for local_idx in range(n_graphs):
            n_atoms = int(counts[local_idx].cpu())
            e_ref = float(target[local_idx].cpu())
            e_on = float(energy_on[local_idx].cpu())
            e_off = float(energy_off[local_idx].cpu())
            e_lr = float(energy_lr[local_idx].cpu())
            energy_rows.append({
                "model": name,
                "sample_index": sample_offset + local_idx,
                "num_atoms": n_atoms,
                "reference_energy": e_ref,
                "total_energy": e_on,
                "backbone_energy": e_off,
                "long_range_energy": e_lr,
                "total_error_per_atom": (e_on - e_ref) / n_atoms,
                "backbone_error_per_atom": (e_off - e_ref) / n_atoms,
                "long_range_energy_per_atom": e_lr / n_atoms,
            })
        sample_offset += n_graphs

        f_on = force_on.detach().cpu().numpy()
        f_off = force_off.detach().cpu().numpy()
        f_lr = force_lr.detach().cpu().numpy()
        f_ref = force_ref.detach().cpu().numpy()
        b_cpu = batch_idx.detach().cpu().numpy()
        local_atom = defaultdict(int)
        for atom_idx in range(f_on.shape[0]):
            g = int(b_cpu[atom_idx])
            force_rows.append({
                "model": name,
                "sample_index": sample_offset - n_graphs + g,
                "atom_index": local_atom[g],
                "reference_fx": f_ref[atom_idx, 0],
                "reference_fy": f_ref[atom_idx, 1],
                "reference_fz": f_ref[atom_idx, 2],
                "total_fx": f_on[atom_idx, 0],
                "total_fy": f_on[atom_idx, 1],
                "total_fz": f_on[atom_idx, 2],
                "backbone_fx": f_off[atom_idx, 0],
                "backbone_fy": f_off[atom_idx, 1],
                "backbone_fz": f_off[atom_idx, 2],
                "long_range_fx": f_lr[atom_idx, 0],
                "long_range_fy": f_lr[atom_idx, 1],
                "long_range_fz": f_lr[atom_idx, 2],
            })
            local_atom[g] += 1

        df_on = (force_on - force_ref).reshape(-1)
        df_off = (force_off - force_ref).reshape(-1)
        de_on = (energy_on - target) / counts
        de_off = (energy_off - target) / counts
        totals["force_abs_on"] += float(df_on.abs().sum().cpu())
        totals["force_abs_off"] += float(df_off.abs().sum().cpu())
        totals["force_sq_on"] += float(df_on.square().sum().cpu())
        totals["force_sq_off"] += float(df_off.square().sum().cpu())
        totals["force_n"] += int(df_on.numel())
        totals["energy_abs_on"] += float(de_on.abs().sum().cpu())
        totals["energy_abs_off"] += float(de_off.abs().sum().cpu())
        totals["energy_sq_on"] += float(de_on.square().sum().cpu())
        totals["energy_sq_off"] += float(de_off.square().sum().cpu())
        totals["energy_n"] += int(de_on.numel())
        totals["lr_force_sq"] += float(force_lr.square().sum().cpu())
        totals["lr_force_abs"] += float(force_lr.abs().sum().cpu())
        totals["lr_energy_abs_per_atom"] += float((energy_lr / counts).abs().sum().cpu())

    if hook is not None:
        hook.remove()
    fn = max(int(totals["force_n"]), 1)
    en = max(int(totals["energy_n"]), 1)
    summary = {
        "model": name,
        "split": split,
        "structures": len(dataset),
        "with_long_range": {
            "force_mae": totals["force_abs_on"] / fn,
            "force_rmse": math.sqrt(totals["force_sq_on"] / fn),
            "energy_mae_per_atom": totals["energy_abs_on"] / en,
            "energy_rmse_per_atom": math.sqrt(totals["energy_sq_on"] / en),
        },
        "backbone_only": {
            "force_mae": totals["force_abs_off"] / fn,
            "force_rmse": math.sqrt(totals["force_sq_off"] / fn),
            "energy_mae_per_atom": totals["energy_abs_off"] / en,
            "energy_rmse_per_atom": math.sqrt(totals["energy_sq_off"] / en),
        },
        "long_range_component": {
            "force_mae_magnitude": totals["lr_force_abs"] / fn,
            "force_rms_magnitude": math.sqrt(totals["lr_force_sq"] / fn),
            "mean_abs_energy_per_atom": totals["lr_energy_abs_per_atom"] / en,
        },
        "head_parameters": head_parameter_summary(model),
        "head_output_distributions": {
            key: describe(vals) for key, vals in sorted(head_values.items())
        },
    }
    summary["ablation_delta"] = {
        "force_mae_off_minus_on": (
            summary["backbone_only"]["force_mae"] - summary["with_long_range"]["force_mae"]
        ),
        "force_rmse_off_minus_on": (
            summary["backbone_only"]["force_rmse"] - summary["with_long_range"]["force_rmse"]
        ),
        "energy_mae_off_minus_on": (
            summary["backbone_only"]["energy_mae_per_atom"] - summary["with_long_range"]["energy_mae_per_atom"]
        ),
    }

    model_dir = output_dir / name / split
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("test_energy_components.csv", energy_rows),
                           ("test_force_components.csv", force_rows)):
        with (model_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (model_dir / "component_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def evaluate_remote_sweep(name, calculator, cases_path, manifest, reference_forces,
                          multipliers, output_rows):
    model = calculator.model
    wrapper = getattr(model, "dispersion", None)
    if wrapper is None:
        return
    term = wrapper.term
    parameter = term.s6 if hasattr(term, "s6") else term.coupling_scale
    base = parameter.detach().clone()
    cases = {a.info["case_id"]: a for a in iread(cases_path, index=":")}
    try:
        for multiplier in multipliers:
            with torch.no_grad():
                parameter.copy_(base * float(multiplier))
            predictions = {}
            for case_id, atoms in cases.items():
                evaluated = atoms.copy()
                evaluated.calc = calculator
                predictions[case_id] = np.asarray(evaluated.get_forces())
            norms = []
            refs = []
            rmses = []
            maes = []
            for case in manifest["cases"]:
                if case["distance_label"] != "near":
                    continue
                near_id = case["case_id"]
                far_id = near_id.removesuffix("_near") + "_far"
                n = int(case["target_atoms"])
                delta = predictions[near_id][:n] - predictions[far_id][:n]
                ref = reference_forces[near_id][:n] - reference_forces[far_id][:n]
                metrics = response_metrics(delta, ref)
                norms.append(metrics["model_response_norm"])
                refs.append(metrics["reference_response_norm"])
                rmses.append(metrics["response_rmse"])
                maes.append(metrics["response_mae"])
            mean_norm = float(np.mean(norms))
            mean_ref = float(np.mean(refs))
            output_rows.append({
                "model": name,
                "scaled_parameter": "s6" if hasattr(term, "s6") else "coupling_scale",
                "base_value": float(base.cpu()),
                "multiplier": float(multiplier),
                "scaled_value": float((base * float(multiplier)).cpu()),
                "mean_model_response_norm": mean_norm,
                "mean_reference_response_norm": mean_ref,
                "response_norm_fraction": mean_norm / max(mean_ref, 1.0e-20),
                "mean_response_mae": float(np.mean(maes)),
                "mean_response_rmse": float(np.mean(rmses)),
            })
    finally:
        with torch.no_grad():
            parameter.copy_(base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", type=parse_named_path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-forces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--multipliers", default="0,1")
    parser.add_argument("--splits", default="valid,test")
    parser.add_argument("--dispersion-cutoff-override", type=float, default=None)
    parser.add_argument("--dispersion-switch-start-override", type=float, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text())
    reference_forces = load_reference_forces(args.reference_forces)
    multipliers = [float(x) for x in args.multipliers.split(",")]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]

    summaries = []
    sweep_rows = []
    for name, checkpoint in args.checkpoint:
        calculator = load_calculator(name, checkpoint, device, data_dir=args.data_dir)
        if args.dispersion_cutoff_override is not None:
            cutoff = float(args.dispersion_cutoff_override)
            calculator.model.dispersion_cutoff = cutoff
            calculator.model.dispersion.cutoff = cutoff
            calculator.dispersion_radius = cutoff
        if args.dispersion_switch_start_override is not None:
            switch_start = float(args.dispersion_switch_start_override)
            calculator.model.dispersion_switch_start = switch_start
            calculator.model.dispersion.switch_start = switch_start
        for split in splits:
            summaries.append(evaluate_split_components(
                name,
                calculator,
                args.data_dir,
                args.output_dir,
                args.batch_size,
                split,
            ))
        if name != "short_range":
            evaluate_remote_sweep(
                name, calculator, args.cases, manifest, reference_forces,
                multipliers, sweep_rows,
            )
        del calculator
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (args.output_dir / "all_component_summaries.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    if sweep_rows:
        with (args.output_dir / "remote_parameter_sweep.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0]))
            writer.writeheader()
            writer.writerows(sweep_rows)
    completion = {
        "models": [name for name, _ in args.checkpoint],
        "splits": splits,
        "structures": {
            f"{x['model']}:{x['split']}": x["structures"] for x in summaries
        },
        "sweep_rows": len(sweep_rows),
        "finite": all(
            math.isfinite(row["mean_model_response_norm"]) and
            math.isfinite(row["mean_response_rmse"])
            for row in sweep_rows
        ),
    }
    completion["pass"] = bool(
        completion["finite"]
        and len(summaries) == len(args.checkpoint) * len(splits)
    )
    (args.output_dir / "complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(completion, indent=2), flush=True)
    if not completion["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
