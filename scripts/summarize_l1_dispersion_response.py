#!/usr/bin/env python3
"""Aggregate the matched L=1/L=2 ATATCGCG and graphene response pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def classify_response(amplification: float, ratio: float, cosine: float) -> str:
    if amplification < 2.0:
        return "no_amplification_evidence"
    if 0.5 <= ratio <= 2.0 and cosine >= 0.8:
        return "physically_useful"
    return "amplified_but_not_physical"


def read_atat_response(path: Path) -> dict[str, float]:
    with Path(path).open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["model"] == "pairwise_c6" and row["system"] == "AT-AT-CG-CG"
        ]
    if not rows:
        raise ValueError(f"no pairwise_c6 AT-AT-CG-CG rows in {path}")
    predicted = float(np.mean([float(row["model_response_norm"]) for row in rows]))
    reference = float(
        np.mean([float(row["reference_response_norm"]) for row in rows])
    )
    cosine = float(np.nanmean([float(row["response_cosine"]) for row in rows]))
    return {
        "predicted_response_norm": predicted,
        "reference_response_norm": reference,
        "response_ratio": predicted / max(reference, 1.0e-20),
        "response_cosine": cosine,
        "response_cases": len(rows),
    }


def read_graphene_response(path: Path) -> dict[str, object]:
    report = json.loads(Path(path).read_text())
    models = report.get("models", {})
    if len(models) != 1:
        raise ValueError(f"expected one focused graphene model in {path}, found {list(models)}")
    label, model = next(iter(models.items()))
    aggregate = model["aggregate"]
    return {
        "model_label": label,
        "predicted_response_norm": float(aggregate["predicted_force_norm"]),
        "reference_response_norm": float(aggregate["reference_force_norm"]),
        "response_ratio": float(aggregate["force_response_ratio"]),
        "response_cosine": float(aggregate["force_response_cosine"]),
        "dispersion_force_rmse": float(aggregate["atomic_force_rmse_eV_A"]),
        "per_source": model["per_source"],
    }


def parse_backbone_force_rmse(path: Path, *, checkpoint_epoch: int | None = None) -> float:
    text = Path(path).read_text()
    eval_matches = re.findall(r"RMSE:\s*Frmse=([0-9.eE+-]+)", text)
    if eval_matches:
        return float(eval_matches[-1])
    if checkpoint_epoch is not None:
        pattern = re.compile(
            rf"^\[epoch {checkpoint_epoch}\b.*?\|\s*val.*?Frmse=([0-9.eE+-]+)",
            re.MULTILINE,
        )
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    val_matches = re.findall(r"\|\s*val.*?Frmse=([0-9.eE+-]+)", text)
    if val_matches:
        return float(val_matches[-1])
    raise ValueError(f"could not parse force RMSE from {path}")


def _plot_atat(rows: list[dict[str, object]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_depth = {row["architecture"]: row for row in rows}
    labels = ["L=1", "L=2", "Reference"]
    values = [
        by_depth["L1"]["predicted_response_norm"],
        by_depth["L2"]["predicted_response_norm"],
        by_depth["L1"]["reference_response_norm"],
    ]
    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.bar(labels, values, color=["#2878B5", "#9AC9DB", "#D73027"])
    axis.set_ylabel("Mean remote force-response norm (kcal mol$^{-1}$ Å$^{-1}$)")
    axis.set_title("ATATCGCG explicit-dispersion response")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_graphene(
    l1: dict[str, object], l2: dict[str, object], output: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sources = sorted(set(l1["per_source"]) & set(l2["per_source"]))
    if not sources:
        raise ValueError("graphene reports have no common held-out sources")
    fig, axes = plt.subplots(1, len(sources), figsize=(5.2 * len(sources), 4.2))
    axes = np.atleast_1d(axes)
    for axis, source in zip(axes, sources):
        first = l1["per_source"][source]
        second = l2["per_source"][source]
        seps = np.asarray(first["seps"], dtype=float)
        axis.plot(seps, first["ref_normal_force_eV_A"], "k-o", label="Reference")
        axis.plot(seps, first["pred_normal_force_eV_A"], "o-", label="L=1")
        axis.plot(seps, second["pred_normal_force_eV_A"], "s--", label="L=2")
        axis.axhline(0.0, color="0.6", linewidth=0.8)
        axis.set_title(source)
        axis.set_xlabel("Layer separation (Å)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Layer-normal D3 force response (eV Å$^{-1}$)")
    axes[-1].legend()
    fig.suptitle("Graphene held-out exact D3-delta response")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _overall_interpretation(decisions: dict[str, str]) -> str:
    amplified = {
        system: verdict != "no_amplification_evidence"
        for system, verdict in decisions.items()
    }
    if amplified["ATATCGCG"] and amplified["graphene"]:
        return "Both systems support a receptive-field amplification mechanism."
    if not amplified["ATATCGCG"] and amplified["graphene"]:
        return (
            "The C6 head can express a stronger response, but ATATCGCG remains limited by "
            "label competition, loss weighting, or optimization."
        )
    if amplified["ATATCGCG"] and not amplified["graphene"]:
        return "ATATCGCG is amplified, but the exact D3-delta positive control is inconclusive."
    return "Neither system supports two-hop short-range leakage as the main bottleneck."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atat-l1-response", type=Path, required=True)
    parser.add_argument("--atat-l2-response", type=Path, required=True)
    parser.add_argument("--atat-l1-backbone-log", type=Path, required=True)
    parser.add_argument("--atat-l2-backbone-log", type=Path, required=True)
    parser.add_argument("--graphene-l1-report", type=Path, required=True)
    parser.add_argument("--graphene-l2-report", type=Path, required=True)
    parser.add_argument("--graphene-l1-backbone-log", type=Path, required=True)
    parser.add_argument("--graphene-l2-backbone-log", type=Path, required=True)
    parser.add_argument("--graphene-l2-checkpoint-epoch", type=int, default=7)
    parser.add_argument("--backbone-job")
    parser.add_argument("--residual-job")
    parser.add_argument("--evaluation-job")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    atat = {
        "L1": read_atat_response(args.atat_l1_response),
        "L2": read_atat_response(args.atat_l2_response),
    }
    graphene = {
        "L1": read_graphene_response(args.graphene_l1_report),
        "L2": read_graphene_response(args.graphene_l2_report),
    }
    amplification = {
        "ATATCGCG": atat["L1"]["predicted_response_norm"]
        / max(atat["L2"]["predicted_response_norm"], 1.0e-20),
        "graphene": graphene["L1"]["predicted_response_norm"]
        / max(graphene["L2"]["predicted_response_norm"], 1.0e-20),
    }
    decisions = {
        "ATATCGCG": classify_response(
            amplification["ATATCGCG"],
            atat["L1"]["response_ratio"],
            atat["L1"]["response_cosine"],
        ),
        "graphene": classify_response(
            amplification["graphene"],
            graphene["L1"]["response_ratio"],
            graphene["L1"]["response_cosine"],
        ),
    }
    backbone_rmse = {
        ("ATATCGCG", "L1"): parse_backbone_force_rmse(args.atat_l1_backbone_log),
        ("ATATCGCG", "L2"): parse_backbone_force_rmse(args.atat_l2_backbone_log),
        ("graphene", "L1"): parse_backbone_force_rmse(args.graphene_l1_backbone_log),
        ("graphene", "L2"): parse_backbone_force_rmse(
            args.graphene_l2_backbone_log,
            checkpoint_epoch=args.graphene_l2_checkpoint_epoch,
        ),
    }

    rows: list[dict[str, object]] = []
    for system, responses, cutoff in (
        ("ATATCGCG", atat, 5.0),
        ("graphene", graphene, 3.0),
    ):
        for depth, architecture in ((1, "L1"), (2, "L2")):
            response = responses[architecture]
            rows.append(
                {
                    "system": system,
                    "architecture": architecture,
                    "num_interaction": depth,
                    "short_cutoff_A": cutoff,
                    "nominal_receptive_field_A": cutoff * depth,
                    "backbone_force_rmse": backbone_rmse[(system, architecture)],
                    "dispersion_force_rmse": response.get("dispersion_force_rmse", ""),
                    "predicted_response_norm": response["predicted_response_norm"],
                    "reference_response_norm": response["reference_response_norm"],
                    "response_ratio": response["response_ratio"],
                    "response_cosine": response["response_cosine"],
                    "l1_over_l2_amplification": amplification[system],
                    "verdict": decisions[system] if architecture == "L1" else "matched_baseline",
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema": "mace-ictc-l1-dispersion-response-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "amplification_min": 2.0,
            "physical_response_ratio": [0.5, 2.0],
            "physical_response_cosine_min": 0.8,
        },
        "jobs": {
            "backbone": args.backbone_job,
            "residual": args.residual_job,
            "evaluation": args.evaluation_job,
        },
        "rows": rows,
        "decisions": decisions,
        "overall_interpretation": _overall_interpretation(decisions),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    _plot_atat([row for row in rows if row["system"] == "ATATCGCG"], args.output_dir / "atat_response.png")
    _plot_graphene(graphene["L1"], graphene["L2"], args.output_dir / "graphene_response.png")

    table_lines = [
        "| 体系 | 架构 | 名义感受野 (Å) | Backbone F RMSE | 响应比 | 余弦 | L1/L2 放大倍数 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        table_lines.append(
            "| {system} | {architecture} | {nominal_receptive_field_A:.1f} | "
            "{backbone_force_rmse:.6g} | {response_ratio:.6g} | {response_cosine:.6g} | "
            "{l1_over_l2_amplification:.6g} | {verdict} |".format(**row)
        )
    readme = "\n".join(
        [
            "# L=1 色散响应最小验证",
            "",
            *table_lines,
            "",
            f"结论：{payload['overall_interpretation']}",
            "",
            "判据：L1/L2 ≥ 2 为响应放大；预测/参考响应比在 0.5–2 且余弦 ≥ 0.8 为物理可用。",
        ]
    )
    (args.output_dir / "README.md").write_text(readme + "\n")
    print(json.dumps({"decisions": decisions, "overall": payload["overall_interpretation"]}, indent=2))


if __name__ == "__main__":
    main()
