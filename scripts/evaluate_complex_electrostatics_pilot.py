#!/usr/bin/env python3
"""Evaluate the dry complex-electrostatics pilot and apply its gate.

The manifest defines ``val`` as the ID split and ``test`` as the size-OOD split.
This driver evaluates the actual checkpoints on both splits, audits the learned
physical monopole source against ``total_charge``, and writes one formal gate
result for every non-SR-4 model.  It deliberately does not evaluate explicit-water
systems.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase.data import chemical_symbols
from torch.utils.data import DataLoader, Dataset, Subset

from mace_ictc.data import H5Dataset, collate_fn_h5
from mace_ictc.evaluation.complex_electrostatics import (
    charge_conservation_metrics,
    force_metrics,
)
from mace_ictc.interfaces.lammps_mliap import LAMMPS_MLIAP_MFF
from mace_ictc.utils.tensor_utils import map_tensor_values


MODELS = ("SR-4", "SR-4-param", "SR-8", "ES-q", "ES-mp2")


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("use NAME=/absolute/or/relative/path")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("use NAME=/absolute/or/relative/path")
    return name, Path(raw_path).expanduser()


def _capped_dataset(dataset: Dataset, *, max_samples: int) -> Dataset:
    if max_samples <= 0:
        return dataset
    return Subset(dataset, range(min(len(dataset), max_samples)))


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"cannot JSON-serialize {type(value).__name__}")


class ChargeSourceCapture:
    """Capture the projected monopole consumed by the long-range kernel."""

    def __init__(self, model: torch.nn.Module):
        self.source: torch.Tensor | None = None
        self._handles = []
        self._patched_owner: Any | None = None
        self._patched_had_instance_value = False
        self._patched_instance_value: Any = None
        long_range = getattr(model, "long_range_module", None)
        self.required = long_range is not None
        multipole = getattr(model, "multipole_readout", None) is not None
        self.source_kind = (
            "multipole_monopole"
            if multipole and self.required
            else getattr(long_range, "source_kind", None)
        )
        if not self.required:
            return
        kernel = getattr(long_range, "kernel", None)
        if kernel is None:
            raise RuntimeError("long-range model has no kernel for charge-source audit")
        if multipole:
            self._patch_multipole_energy(kernel)
        else:
            self._register_kernel_hook(kernel)

    def _capture(self, source: torch.Tensor) -> None:
        if not torch.is_tensor(source):
            raise RuntimeError("long-range kernel source is not a tensor")
        self.source = source

    def _register_kernel_hook(self, kernel: torch.nn.Module) -> None:
        parameters = list(inspect.signature(kernel.forward).parameters)
        if "source" not in parameters:
            raise RuntimeError("long-range kernel forward has no source parameter")
        source_position = parameters.index("source")

        def capture_source(_module, inputs, kwargs):
            source = kwargs.get("source")
            if source is None and source_position < len(inputs):
                source = inputs[source_position]
            if source is None:
                raise RuntimeError("long-range kernel call did not provide source")
            self._capture(source)

        self._handles.append(
            kernel.register_forward_pre_hook(capture_source, with_kwargs=True)
        )

    def _patch_multipole_energy(self, kernel: torch.nn.Module) -> None:
        if not hasattr(kernel, "multipole_energy"):
            raise RuntimeError("multipole long-range kernel has no multipole_energy method")
        original = kernel.multipole_energy
        signature = inspect.signature(original)
        charge_parameter = next(
            (name for name in ("source", "monopole") if name in signature.parameters),
            None,
        )
        if charge_parameter is None:
            raise RuntimeError("multipole_energy has no source or monopole parameter")
        self._patched_owner = kernel
        self._patched_had_instance_value = "multipole_energy" in kernel.__dict__
        if self._patched_had_instance_value:
            self._patched_instance_value = kernel.__dict__["multipole_energy"]

        def capture_multipole_source(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            self._capture(bound.arguments[charge_parameter])
            return original(*args, **kwargs)

        kernel.multipole_energy = capture_multipole_source

    def reset(self) -> None:
        self.source = None

    def consume(self) -> torch.Tensor | None:
        if not self.required:
            return None
        if self.source is None:
            raise RuntimeError("required charge audit did not capture a kernel source")
        source = self.source
        self.source = None
        return source

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._patched_owner is not None:
            if self._patched_had_instance_value:
                self._patched_owner.multipole_energy = self._patched_instance_value
            else:
                delattr(self._patched_owner, "multipole_energy")
            self._patched_owner = None


def _split_metrics(
    predicted_forces: list[np.ndarray],
    reference_forces: list[np.ndarray],
    graph_indices: list[np.ndarray],
    predicted_energies: list[np.ndarray],
    reference_energies: list[np.ndarray],
    atom_counts: list[np.ndarray],
) -> dict[str, Any]:
    predicted_force = np.concatenate(predicted_forces, axis=0)
    reference_force = np.concatenate(reference_forces, axis=0)
    graph_index = np.concatenate(graph_indices, axis=0)
    force = force_metrics(predicted_force, reference_force, graph_index)
    predicted_energy = np.concatenate(predicted_energies, axis=0)
    reference_energy = np.concatenate(reference_energies, axis=0)
    counts = np.concatenate(atom_counts, axis=0).astype(np.float64)
    energy_error = predicted_energy - reference_energy
    per_atom_energy_error = energy_error / counts
    force.update(
        {
            "samples": int(predicted_energy.shape[0]),
            "energy_rmse": float(np.sqrt(np.mean(np.square(energy_error)))),
            "energy_mae": float(np.mean(np.abs(energy_error))),
            "energy_rmse_per_atom": float(
                np.sqrt(np.mean(np.square(per_atom_energy_error)))
            ),
            "energy_mae_per_atom": float(np.mean(np.abs(per_atom_energy_error))),
        }
    )
    return force


def _empty_charge_summary(*, applicable: bool, source_kind: str | None) -> dict[str, Any]:
    return {
        "applicable": bool(applicable),
        "passed": True if not applicable else False,
        "finite": True if not applicable else False,
        "graphs": 0,
        "max_abs_residual": 0.0 if not applicable else math.nan,
        "tolerance": 1.0e-5,
        "source_kind": source_kind,
    }


def _combine_charge_summaries(
    summaries: list[dict[str, Any]],
    *,
    applicable: bool,
    source_kind: str | None,
    tolerance: float,
) -> dict[str, Any]:
    if not summaries:
        return _empty_charge_summary(applicable=applicable, source_kind=source_kind)
    return {
        "applicable": True,
        "passed": bool(all(row["passed"] for row in summaries)),
        "finite": bool(all(row["finite"] for row in summaries)),
        "graphs": int(sum(row["graphs"] for row in summaries)),
        "max_abs_residual": float(max(row["max_abs_residual"] for row in summaries)),
        "tolerance": float(tolerance),
        "source_kind": source_kind,
    }


def evaluate_split(
    model: torch.nn.Module,
    atomic_energy_keys: torch.Tensor,
    atomic_energy_values: torch.Tensor,
    data_path: Path,
    *,
    split: str,
    device: torch.device,
    batch_size: int,
    max_samples: int,
    charge_capture: ChargeSourceCapture,
    charge_tolerance: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset = _capped_dataset(
        H5Dataset(prefix=split, file_path=data_path),
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_h5,
    )
    predicted_forces: list[np.ndarray] = []
    reference_forces: list[np.ndarray] = []
    graph_indices: list[np.ndarray] = []
    predicted_energies: list[np.ndarray] = []
    reference_energies: list[np.ndarray] = []
    atom_counts: list[np.ndarray] = []
    charge_rows: list[dict[str, Any]] = []
    graph_offset = 0
    samples_seen = 0
    model.eval()

    for batch in loader:
        if len(batch) != 11:
            raise RuntimeError(
                f"{data_path} batch did not contain canonical total_charge extras"
            )
        (
            pos,
            atomic_numbers,
            batch_index,
            force_reference,
            energy_reference,
            edge_src,
            edge_dst,
            edge_shifts,
            cell,
            _stress,
            extras,
        ) = batch
        pos = pos.to(device=device).requires_grad_(True)
        atomic_numbers = atomic_numbers.to(device=device)
        batch_index = batch_index.to(device=device, dtype=torch.long)
        force_reference = force_reference.to(device=device)
        energy_reference = energy_reference.to(device=device).reshape(-1)
        edge_src = edge_src.to(device=device, dtype=torch.long)
        edge_dst = edge_dst.to(device=device, dtype=torch.long)
        edge_shifts = edge_shifts.to(device=device)
        cell = cell.to(device=device)
        total_charge = extras["total_charge"].to(device=device, dtype=pos.dtype).reshape(-1)
        charge_capture.reset()

        with torch.enable_grad():
            output = model(
                pos,
                atomic_numbers,
                batch_index,
                edge_src,
                edge_dst,
                edge_shifts,
                cell,
                total_charge=total_charge,
            )
            atom_energy = output[0] if isinstance(output, tuple) else output
            mapped_energy = map_tensor_values(
                atomic_numbers.to(dtype=atomic_energy_values.dtype),
                atomic_energy_keys,
                atomic_energy_values,
            ).to(dtype=atom_energy.dtype, device=atom_energy.device)
            atom_energy = atom_energy.reshape(-1) + mapped_energy.reshape(-1)
            graph_energy = atom_energy.new_zeros(cell.shape[0])
            graph_energy.index_add_(0, batch_index, atom_energy)
            force_prediction = -torch.autograd.grad(
                graph_energy.sum(), pos, create_graph=False
            )[0]

        predicted_forces.append(force_prediction.detach().cpu().numpy())
        reference_forces.append(force_reference.detach().cpu().numpy())
        graph_indices.append(
            (batch_index.detach().cpu().numpy() + graph_offset).astype(np.int64)
        )
        predicted_energies.append(graph_energy.detach().cpu().numpy())
        reference_energies.append(energy_reference.detach().cpu().numpy())
        atom_counts.append(
            np.bincount(
                batch_index.detach().cpu().numpy(),
                minlength=int(cell.shape[0]),
            )
        )

        captured_source = charge_capture.consume()
        if captured_source is not None:
            charge_rows.append(
                charge_conservation_metrics(
                    captured_source.detach().cpu().numpy(),
                    batch_index.detach().cpu().numpy(),
                    total_charge.detach().cpu().numpy(),
                    tolerance=charge_tolerance,
                )
            )
        graph_offset += int(cell.shape[0])
        samples_seen += int(energy_reference.shape[0])

    if samples_seen == 0:
        raise RuntimeError(f"no samples evaluated from {data_path}")
    metrics = _split_metrics(
        predicted_forces,
        reference_forces,
        graph_indices,
        predicted_energies,
        reference_energies,
        atom_counts,
    )
    charge = _combine_charge_summaries(
        charge_rows,
        applicable=charge_capture.required,
        source_kind=charge_capture.source_kind,
        tolerance=charge_tolerance,
    )
    if charge_capture.required and charge["graphs"] != samples_seen:
        raise RuntimeError(
            f"charge audit covered {charge['graphs']} graphs but evaluated {samples_seen}"
        )
    return metrics, charge


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_keys = checkpoint.get("atomic_energy_keys")
    if raw_keys is None:
        raise KeyError(f"{checkpoint_path} has no atomic_energy_keys")
    atomic_numbers = [int(value) for value in raw_keys.detach().cpu().tolist()]
    element_types = [chemical_symbols[z] for z in atomic_numbers]
    loaded = LAMMPS_MLIAP_MFF.from_checkpoint(
        str(checkpoint_path), element_types=element_types, device=str(device)
    )
    model = loaded.wrapper.model
    return loaded, model, checkpoint


def evaluate_model(
    name: str,
    checkpoint_path: Path,
    data_paths: dict[str, Path],
    *,
    device: torch.device,
    batch_size: int,
    max_samples: int,
    charge_tolerance: float,
) -> dict[str, Any]:
    loaded, model, checkpoint = load_checkpoint(checkpoint_path, device)
    keys = loaded.wrapper.atomic_energy_keys.to(device=device)
    values = loaded.wrapper.atomic_energy_values.to(device=device)
    capture = ChargeSourceCapture(model)
    try:
        splits: dict[str, Any] = {}
        charge_summaries: list[dict[str, Any]] = []
        for split, path in data_paths.items():
            split_metrics, charge = evaluate_split(
                model,
                keys,
                values,
                path,
                split=split,
                device=device,
                batch_size=batch_size,
                max_samples=max_samples,
                charge_capture=capture,
                charge_tolerance=charge_tolerance,
            )
            splits[split] = split_metrics
            if charge["applicable"]:
                charge_summaries.append(charge)
        charge = _combine_charge_summaries(
            charge_summaries,
            applicable=capture.required,
            source_kind=capture.source_kind,
            tolerance=charge_tolerance,
        )
        finite = bool(
            all(
                math.isfinite(float(value))
                for split in splits.values()
                for key, value in split.items()
                if key not in {"samples", "graphs", "force_components", "response_cosine_defined_graphs", "response_ratio_defined_graphs"}
            )
            and charge["finite"]
        )
        response_metrics_complete = bool(
            all(split["response_complete"] for split in splits.values())
        )
        return {
            "checkpoint": str(checkpoint_path.resolve()),
            "epoch": int(checkpoint.get("epoch", -1)),
            "global_step": int(checkpoint.get("global_step", -1)),
            "dtype": str(checkpoint.get("dtype", "unknown")),
            "splits": splits,
            "id_force_rmse": float(splits["val"]["rmse"]),
            "ood_force_rmse": float(splits["test"]["rmse"]),
            "response_cosine": float(splits["test"]["response_cosine"]),
            "response_ratio": float(splits["test"]["response_ratio"]),
            "response_metrics_complete": response_metrics_complete,
            "charge_conservation": charge,
            "stable": finite,
            "finite": finite,
        }
    finally:
        capture.close()
        del loaded
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _gate_input(summary_by_name: dict[str, dict[str, Any]], candidate: str) -> dict[str, Any]:
    def gate_values(name: str) -> dict[str, Any]:
        summary = summary_by_name[name]
        return {
            "ood_force_rmse": summary["ood_force_rmse"],
            "id_force_rmse": summary["id_force_rmse"],
            "response_cosine": summary["response_cosine"],
            "response_ratio": summary["response_ratio"],
            "response_metrics_complete": bool(summary["response_metrics_complete"]),
            "charge_conservation": bool(summary["charge_conservation"]["passed"]),
            "stable": bool(summary["stable"]),
        }

    return {"SR-4": gate_values("SR-4"), "candidate": gate_values(candidate)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("contains_explicit_water") is not False:
        raise RuntimeError("pilot evaluation requires contains_explicit_water=false")
    if not manifest.get("theory_id") or manifest["theory_id"] == "mixed":
        raise RuntimeError("pilot evaluation requires one non-mixed theory_id")
    data_dir = Path(manifest["processed_data_dir"]).resolve()
    data_paths = {
        "val": data_dir / "processed_val.h5",
        "test": data_dir / "processed_test.h5",
    }
    for path in data_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoints = dict(args.checkpoint)
    if len(checkpoints) != len(args.checkpoint):
        raise ValueError("checkpoint model names must be unique")
    if "SR-4" not in checkpoints:
        raise ValueError("the pilot gate requires an SR-4 checkpoint")
    unknown = sorted(set(checkpoints) - set(MODELS))
    if unknown:
        raise ValueError(f"unknown pilot model names: {unknown}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.snapshot.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    summary_by_name: dict[str, dict[str, Any]] = {}
    for name, checkpoint_path in checkpoints.items():
        checkpoint_path = checkpoint_path.resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        print(f"[EVAL] loading {name} from {checkpoint_path}", flush=True)
        summary_by_name[name] = evaluate_model(
            name,
            checkpoint_path,
            data_paths,
            device=args.device,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            charge_tolerance=args.charge_tolerance,
        )
        print(
            f"[EVAL] {name} ID Frmse={summary_by_name[name]['id_force_rmse']:.6f} "
            f"OOD Frmse={summary_by_name[name]['ood_force_rmse']:.6f} "
            f"cos={summary_by_name[name]['response_cosine']:.6f}",
            flush=True,
        )

    formal_gate = args.max_samples == 0
    gate_results: dict[str, Any] = {}
    if formal_gate:
        # Keep the existing evaluator as the single source of threshold definitions.
        scripts_dir = Path(__file__).resolve().parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from complex_electrostatics_gate import evaluate as evaluate_gate

        for candidate in sorted(name for name in summary_by_name if name != "SR-4"):
            gate_result = evaluate_gate(_gate_input(summary_by_name, candidate), "pilot")
            gate_results[candidate] = gate_result
            (args.output_dir / f"gate_{candidate}.json").write_text(
                json.dumps(gate_result, indent=2, sort_keys=True) + "\n"
            )

    summary = {
        "schema": "mace-ictc-complex-electrostatics-pilot-evaluation-v1",
        "manifest": str(args.manifest.resolve()),
        "data_dir": str(data_dir),
        "device": str(args.device),
        "batch_size": int(args.batch_size),
        "max_samples_per_split": int(args.max_samples),
        "formal_gate": formal_gate,
        "response_definition": "per-graph predicted-vs-Psi4 reference force-vector cosine and norm ratio on processed_test.h5",
        "models": summary_by_name,
        "pilot_gates": gate_results,
        "all_models_finite": bool(all(row["finite"] for row in summary_by_name.values())),
        "all_gate_results_written": bool(
            formal_gate and len(gate_results) == max(len(summary_by_name) - 1, 0)
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_value) + "\n"
    )
    rows = []
    for name, model_summary in summary_by_name.items():
        for split, split_summary in model_summary["splits"].items():
            rows.append(
                {
                    "model": name,
                    "split": split,
                    "samples": split_summary["samples"],
                    "force_rmse": split_summary["rmse"],
                    "force_mae": split_summary["mae"],
                    "response_cosine": split_summary["response_cosine"],
                    "response_ratio": split_summary["response_ratio"],
                    "energy_rmse": split_summary["energy_rmse"],
                    "energy_rmse_per_atom": split_summary["energy_rmse_per_atom"],
                }
            )
    with (args.output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "gates": gate_results}, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_named_path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="per-split smoke cap; 0 evaluates every sample (capped runs are not formal gates)",
    )
    parser.add_argument("--charge-tolerance", type=float, default=1.0e-5)
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="return 2 when any candidate gate fails; default keeps completed evaluations successful",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.max_samples < 0:
        parser.error("--max-samples must be >= 0")
    if args.max_samples > 0 and args.fail_on_gate:
        parser.error("--fail-on-gate cannot be used with a capped smoke evaluation")
    if args.charge_tolerance <= 0:
        parser.error("--charge-tolerance must be positive")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but torch.cuda.is_available() is false")
    summary = run(args)
    if args.fail_on_gate and not all(result["passed"] for result in summary["pilot_gates"].values()):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
