#!/usr/bin/env python3
"""Apply the MBD-specific acceptance gates to auditable prediction bundles.

Prediction is deliberately separate from aggregation: every model writes an
NPZ with the same ordered observables, and this script refuses missing or
shape-mismatched comparisons.  A manifest labels C6, isotropic, anisotropic,
shuffle, no-long-range, and backbone controls without inferring intent from a
filename.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mace_ictc.dispersion_delta_eval import (
    anisotropic_upgrade_gate,
    evaluate_response,
    mbd_specificity_gate,
    ordinary_force_gate,
)


ALLOWED_FAMILIES = {
    "backbone",
    "no-long-range",
    "c6",
    "mbd-isotropic",
    "mbd-anisotropic",
    "shuffle-label",
}


def _resolve_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else manifest_path.parent / path


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("schema") != "mace-ictc-mbd-comparison-manifest-v1":
        raise ValueError("unsupported or missing comparison-manifest schema")
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("comparison manifest requires a non-empty models list")
    names = [str(model.get("name", "")) for model in models]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("model names must be non-empty and unique")
    for model in models:
        family = str(model.get("family", ""))
        if family not in ALLOWED_FAMILIES:
            raise ValueError(f"unsupported model family {family!r}")
        model["path"] = str(_resolve_path(path, str(model["path"])))
    payload["reference"] = str(_resolve_path(path, str(payload["reference"])))
    return payload


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def _required(bundle: dict[str, np.ndarray], name: str, owner: str) -> np.ndarray:
    if name not in bundle:
        raise ValueError(f"{owner} prediction bundle is missing {name!r}")
    return bundle[name]


def evaluate_manifest(manifest_path: Path, *, n_resamples: int = 2000) -> dict:
    manifest = load_manifest(manifest_path)
    reference = _load_npz(manifest["reference"])
    reference_response = _required(reference, "response_force", "reference")
    models = {entry["name"]: entry for entry in manifest["models"]}
    predictions = {
        name: _load_npz(entry["path"])
        for name, entry in models.items()
    }
    backbone_names = [
        name for name, entry in models.items() if entry["family"] == "backbone"
    ]
    if len(backbone_names) > 1:
        raise ValueError("at most one backbone prediction bundle is allowed")
    backbone_name = backbone_names[0] if backbone_names else None

    results: dict[str, dict] = {}
    for name, entry in models.items():
        bundle = predictions[name]
        result = {
            "family": entry["family"],
            "seed": entry.get("seed"),
            "prediction_path": entry["path"],
            "response_force": evaluate_response(
                _required(bundle, "response_force", name), reference_response
            ),
        }
        if "response_energy" in reference or "response_energy" in bundle:
            result["response_energy"] = evaluate_response(
                _required(bundle, "response_energy", name),
                _required(reference, "response_energy", "reference"),
            )
        if "ordinary_force" in reference and backbone_name is not None:
            result["ordinary_force"] = ordinary_force_gate(
                _required(bundle, "ordinary_force", name),
                _required(predictions[backbone_name], "ordinary_force", backbone_name),
                reference["ordinary_force"],
            )
        if entry["family"] in {"mbd-isotropic", "mbd-anisotropic"}:
            baseline_name = str(entry.get("c6_baseline", ""))
            if not baseline_name or baseline_name not in predictions:
                raise ValueError(f"{name} requires a valid c6_baseline")
            result["mbd_specificity"] = mbd_specificity_gate(
                bundle,
                predictions[baseline_name],
                reference,
                n_resamples=n_resamples,
                seed=int(entry.get("seed", 0) or 0),
            )
        results[name] = result

    upgrade_groups: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for name, entry in models.items():
        family = entry["family"]
        if family not in {"mbd-isotropic", "mbd-anisotropic"}:
            continue
        group = str(entry.get("comparison_group", "default"))
        error = float(_required(predictions[name], "direction_sensitive_error", name).reshape(-1)[0])
        upgrade_groups.setdefault(group, {}).setdefault(family, []).append(
            (int(entry.get("seed", -1)), error)
        )
    anisotropic_upgrade: dict[str, dict] = {}
    for group, families in upgrade_groups.items():
        if set(families) != {"mbd-isotropic", "mbd-anisotropic"}:
            continue
        iso = sorted(families["mbd-isotropic"])
        aniso = sorted(families["mbd-anisotropic"])
        if [seed for seed, _ in iso] != [seed for seed, _ in aniso]:
            raise ValueError(f"anisotropic comparison group {group!r} has unmatched seeds")
        anisotropic_upgrade[group] = anisotropic_upgrade_gate(
            [error for _, error in iso], [error for _, error in aniso]
        )

    return {
        "schema": "mace-ictc-mbd-comparison-evaluation-v1",
        "manifest": str(manifest_path),
        "reference": manifest["reference"],
        "models": results,
        "anisotropic_upgrade": anisotropic_upgrade,
        "important": (
            "absolute response norms are reported but never used as a size or MBD pass gate"
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_manifest(
        args.manifest, n_resamples=args.bootstrap_resamples
    )
    (args.output_dir / "mbd_comparison_evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    rows = []
    for name, result in report["models"].items():
        metrics = result["response_force"]["metrics"]
        rows.append({
            "model": name,
            "family": result["family"],
            "seed": result["seed"],
            "response_reference_ratio": metrics["response_reference_ratio"],
            "response_cosine": metrics["response_cosine"],
            "direction_rate": metrics["direction_rate"],
            "spearman": metrics["spearman"],
            "response_rmse": metrics["rmse"],
            "generic_response_pass": result["response_force"]["gate"]["pass"],
            "ordinary_force_pass": result.get("ordinary_force", {}).get("pass"),
            "mbd_specificity_pass": result.get("mbd_specificity", {}).get("pass"),
        })
    with (args.output_dir / "mbd_comparison_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "models": len(rows),
        "anisotropic_upgrade": report["anisotropic_upgrade"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
