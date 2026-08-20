#!/usr/bin/env python3
"""Evaluate matched electrostatic-head on/off response on one processed H5 split."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from ase.data import chemical_symbols
from torch.utils.data import DataLoader

from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.evaluation.electrostatic_evaluator import (
    evaluate_matched_batch,
    extract_reciprocal_source,
)
from mace_ictc.evaluation.electrostatic_response import (
    bootstrap_group_mean,
    decode_reciprocal_source,
    summarize_electrostatic_response,
    summarize_electrostatic_sources,
)
from mace_ictc.interfaces.lammps_mliap import LAMMPS_MLIAP_MFF


_MATCHED_BASE_KEYS = (
    "reference_energy",
    "reference_force",
    "total_energy",
    "total_force",
    "backbone_energy",
    "backbone_force",
    "atom_counts",
    "force_mask",
)


def _named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=/absolute/path")
    name, raw_path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("checkpoint name cannot be empty")
    return name, Path(raw_path)


def _as_list(value) -> list:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return list(value)


def _load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    keys = checkpoint.get("atomic_energy_keys")
    values = checkpoint.get("atomic_energy_values")
    if keys is None or values is None:
        raise RuntimeError(f"checkpoint lacks atomic reference energies: {checkpoint_path}")
    atomic_numbers = [int(value) for value in _as_list(keys)]
    try:
        element_types = [chemical_symbols[z] for z in atomic_numbers]
    except IndexError as exc:
        raise RuntimeError(f"invalid atomic number in checkpoint: {atomic_numbers}") from exc
    wrapper = LAMMPS_MLIAP_MFF.from_checkpoint(
        str(checkpoint_path),
        element_types=element_types,
        device=str(device),
    )
    model = wrapper.wrapper.model
    model.eval()
    return model, wrapper.wrapper.atomic_energy_keys, wrapper.wrapper.atomic_energy_values, checkpoint


def _head_parameter_summary(model) -> dict:
    head = getattr(model, "long_range_module", None)
    if head is None:
        return {"mode": "none", "parameter_norms": {}}
    result = {
        "mode": str(getattr(model, "long_range_mode", "unknown")),
        "boundary": str(getattr(model, "long_range_boundary", "unknown")),
        "reciprocal_backend": str(
            getattr(model, "long_range_reciprocal_backend", "unknown")
        ),
        "mesh_size": int(getattr(model, "long_range_mesh_size", 0)),
        "max_multipole_l": int(getattr(model, "long_range_max_multipole_l", 0)),
        "parameter_norms": {
            name: float(parameter.detach().norm().cpu())
            for name, parameter in head.named_parameters()
        },
    }
    readout = getattr(model, "multipole_readout", None)
    if readout is not None:
        result["multipole_readout_parameter_norms"] = {
            name: float(parameter.detach().norm().cpu())
            for name, parameter in readout.named_parameters()
        }
        result["multipole_gate"] = float(readout.source_scale.detach().cpu())
    return result


def _cat(values: list[torch.Tensor]) -> np.ndarray:
    return torch.cat([value.detach().cpu() for value in values], dim=0).numpy()


def _append_matched_batch(accumulated: dict, matched: dict) -> None:
    for key in _MATCHED_BASE_KEYS:
        accumulated[key].append(matched[key])
    for key in ("rank_ablated_energy", "rank_ablated_force"):
        if key in matched:
            accumulated.setdefault(key, []).append(matched[key])


def _resolve_group_ids(manifest: dict, *, split: str, structures: int) -> tuple[np.ndarray, str]:
    for key, basis in (
        ("environment_group_ids", "environment_group_id"),
        ("source_ids", "structure_id_fallback"),
        ("source_indices", "structure_id_fallback"),
    ):
        values = manifest.get(key)
        if isinstance(values, dict) and split in values:
            group_ids = np.asarray(values[split]).reshape(-1)
            if group_ids.size != structures:
                raise RuntimeError(
                    f"manifest {key}[{split!r}] has {group_ids.size} entries; "
                    f"expected {structures}"
                )
            return group_ids, basis
    return np.arange(structures), "structure_position_fallback"


def _per_graph_force_mae_delta(
    *,
    reference: np.ndarray,
    full: np.ndarray,
    ablated: np.ndarray,
    atom_counts: np.ndarray,
    force_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = []
    retained_graphs = []
    offset = 0
    for graph_index, raw_count in enumerate(atom_counts):
        count = int(raw_count)
        graph_slice = slice(offset, offset + count)
        selected = np.asarray(force_mask[graph_slice], dtype=bool)
        offset += count
        if not selected.any():
            continue
        full_error = np.mean(np.abs(full[graph_slice][selected] - reference[graph_slice][selected]))
        ablated_error = np.mean(
            np.abs(ablated[graph_slice][selected] - reference[graph_slice][selected])
        )
        values.append(float(ablated_error - full_error))
        retained_graphs.append(graph_index)
    if offset != reference.shape[0]:
        raise RuntimeError("atom_counts do not cover the force arrays")
    if not values:
        raise RuntimeError("force_mask selects no atoms in any graph")
    return np.asarray(values), np.asarray(retained_graphs, dtype=np.int64)


def _evaluate_checkpoint(
    *,
    name: str,
    checkpoint_path: Path,
    dataset,
    loader,
    device: torch.device,
    log_interval: int,
    group_ids: np.ndarray,
    grouping_basis: str,
) -> dict:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, atomic_energy_keys, atomic_energy_values, checkpoint = _load_model(
        checkpoint_path, device
    )
    accumulated: dict[str, list[torch.Tensor]] = {key: [] for key in _MATCHED_BASE_KEYS}
    source_monopole: list[np.ndarray] = []
    source_dipole: list[np.ndarray] = []
    source_quadrupole: list[np.ndarray] = []
    source_batch: list[np.ndarray] = []
    source_total_charge: list[np.ndarray] = []
    graph_offset = 0
    multipole_gate = None
    start = time.perf_counter()
    for batch_index, batch in enumerate(loader):
        matched = evaluate_matched_batch(
            model,
            batch,
            atomic_energy_keys=atomic_energy_keys,
            atomic_energy_values=atomic_energy_values,
            device=device,
        )
        _append_matched_batch(accumulated, matched)

        source = extract_reciprocal_source(model, batch, device=device)
        if source is not None:
            decoded = decode_reciprocal_source(
                source["packed"].detach().cpu().numpy(),
                source_channels=source["source_channels"],
                max_multipole_l=source["max_multipole_l"],
            )
            source_monopole.append(decoded["monopole"][:, 0])
            if "dipole" in decoded:
                source_dipole.append(decoded["dipole"][:, 0, :])
            if "quadrupole" in decoded:
                source_quadrupole.append(decoded["quadrupole"][:, 0, :, :])
            local_batch = source["batch"].detach().cpu().numpy()
            source_batch.append(local_batch + graph_offset)
            local_charge = source["total_charge"].detach().cpu().numpy()
            source_total_charge.append(local_charge)
            graph_offset += int(local_charge.size)
            multipole_gate = source["multipole_gate"]
        if log_interval > 0 and (batch_index + 1) % log_interval == 0:
            print(
                f"[{name}] evaluated {min((batch_index + 1) * loader.batch_size, len(dataset))}/"
                f"{len(dataset)} structures",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    arrays = {key: _cat(values) for key, values in accumulated.items()}
    response = summarize_electrostatic_response(
        reference_energy=arrays["reference_energy"],
        reference_force=arrays["reference_force"],
        total_energy=arrays["total_energy"],
        total_force=arrays["total_force"],
        backbone_energy=arrays["backbone_energy"],
        backbone_force=arrays["backbone_force"],
        atom_counts=arrays["atom_counts"],
        force_mask=arrays["force_mask"],
        rank_ablated_energy=(
            arrays.get("rank_ablated_energy")
        ),
        rank_ablated_force=(
            arrays.get("rank_ablated_force")
        ),
        rank_ablation_l=(
            int(getattr(model, "long_range_max_multipole_l", 0))
            if "rank_ablated_energy" in accumulated
            else None
        ),
    )
    head_delta, retained_graphs = _per_graph_force_mae_delta(
        reference=arrays["reference_force"],
        full=arrays["total_force"],
        ablated=arrays["backbone_force"],
        atom_counts=arrays["atom_counts"],
        force_mask=arrays["force_mask"],
    )
    bootstrap = {
        "grouping_basis": grouping_basis,
        "head_force_mae_delta": bootstrap_group_mean(
            head_delta, group_ids[retained_graphs]
        ),
    }
    if "rank_ablated_force" in arrays:
        rank_delta, rank_graphs = _per_graph_force_mae_delta(
            reference=arrays["reference_force"],
            full=arrays["total_force"],
            ablated=arrays["rank_ablated_force"],
            atom_counts=arrays["atom_counts"],
            force_mask=arrays["force_mask"],
        )
        bootstrap["rank_force_mae_delta"] = bootstrap_group_mean(
            rank_delta, group_ids[rank_graphs]
        )
    sources = None
    if source_monopole:
        sources = summarize_electrostatic_sources(
            monopole=np.concatenate(source_monopole),
            batch=np.concatenate(source_batch),
            total_charge=np.concatenate(source_total_charge),
            dipole=np.concatenate(source_dipole) if source_dipole else None,
            quadrupole=np.concatenate(source_quadrupole) if source_quadrupole else None,
            multipole_gate=multipole_gate,
        )
    summary = {
        "model": name,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_global_step": int(checkpoint.get("global_step", -1)),
        "structures": len(dataset),
        "atoms": int(sum(int(value.sum()) for value in accumulated["atom_counts"])),
        "wall_seconds": elapsed,
        "peak_cuda_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else 0.0
        ),
        "response": response,
        "bootstrap": bootstrap,
        "sources": sources,
        "head": _head_parameter_summary(model),
    }
    charge_ok = sources is None or sources["charge_residual"]["max_abs"] <= 1.0e-5
    summary["pass"] = bool(
        response["finite"]
        and (sources is None or sources["finite"])
        and charge_ok
        and math.isfinite(elapsed)
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--checkpoint", action="append", type=_named_path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=25)
    args = parser.parse_args(argv)

    data_dir = args.data_dir.resolve()
    manifest = {}
    if args.data_manifest is not None:
        manifest = json.loads(args.data_manifest.read_text())
        if Path(manifest["processed_data_dir"]).resolve() != data_dir:
            raise RuntimeError("manifest processed_data_dir does not match --data-dir")
        if manifest.get("contains_explicit_water") is True:
            if manifest.get("total_charge_e") != 0.0 or manifest.get("charge_background") != "none":
                raise RuntimeError("explicit-water pilot requires Q_total=0 and charge_background=none")
    split_path = data_dir / f"processed_{args.split}.h5"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    for _, checkpoint_path in args.checkpoint:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but torch.cuda.is_available() is false")
    dataset = H5Dataset(prefix=args.split, data_dir=str(data_dir))
    group_ids, grouping_basis = _resolve_group_ids(
        manifest, split=args.split, structures=len(dataset)
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_h5,
        pin_memory=device.type == "cuda",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, checkpoint_path in args.checkpoint:
        summary = _evaluate_checkpoint(
            name=name,
            checkpoint_path=checkpoint_path,
            dataset=dataset,
            loader=loader,
            device=device,
            log_interval=args.log_interval,
            group_ids=group_ids,
            grouping_basis=grouping_basis,
        )
        summaries.append(summary)
        (args.output_dir / f"{name}.response.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
    completion = {
        "split": args.split,
        "data_dir": str(data_dir),
        "models": [summary["model"] for summary in summaries],
        "pass": all(summary["pass"] for summary in summaries),
    }
    (args.output_dir / "all_response_summaries.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "complete.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(completion, indent=2, sort_keys=True), flush=True)
    return 0 if completion["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
