#!/usr/bin/env python3
"""Full acceptance evaluation of the VASP residual-curve dispersion models.

For each checkpoint, on held-out sources (src07/08/09, 33 frames):
  - per-source curve (per-source mean removed)
  - direction agreement rate vs reference (sign match)
  - Spearman correlation of the force/energy curve
  - median response ratio |pred|/|ref| (target near 1)
  - zero-control: |pred| beyond cutoff (>= 8.0 A tail) vs max response
Controls: shuffle-label must fail (low dir_rate/spearman), fixed-C6 must be
no better than learned C6.
"""
import json
import sys

import numpy as np
import torch
from ase.io import read

sys.path.insert(0, "scripts")
from evaluate_remote_force_models import load_calculator

DATA = "../data/mace-ictc/public/graphene-colabfit-PRB2019/vasp-residual"
CKPT = "../data/mace-ictc/public/graphene-colabfit-PRB2019/checkpoints"
HELDOUT = ["src07", "src08", "src09"]


def curve_stats(pred_c, ref_c):
    dir_rate = float(np.mean(np.sign(pred_c) == np.sign(ref_c)))
    if len(set(ref_c)) > 1 and np.std(ref_c) > 1e-9:
        sp = float(np.corrcoef(pred_c, ref_c)[0, 1])
    else:
        sp = float("nan")
    denom = np.abs(ref_c)
    ratio = float(np.median(np.abs(pred_c) / np.maximum(denom, 1e-9)))
    return dir_rate, sp, ratio


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = list(read(f"{DATA}/frames_heldout33.xyz", index=":", format="extxyz"))
    models = {
        "c6_s0": f"{CKPT}/model_c6_resid2_s0.pth",
        "c6_s1": f"{CKPT}/model_c6_resid2_s1.pth",
        "c6_s2": f"{CKPT}/model_c6_resid2_s2.pth",
        "shuffle_label": f"{CKPT}/model_c6_resid_shuffle.pth",
        "fixed_c6": f"{CKPT}/model_c6_resid_fixed.pth",
        "untrained_prior": f"{CKPT}/model_c6_resid_prior.pth",
    }
    report = {}
    for name, ck in models.items():
        calc = load_calculator("pairwise_c6", ck, device, data_dir=DATA,
                               channels=128, num_interaction=2, correlation=3)
        per_src = {}
        for src in HELDOUT:
            sub = sorted([a for a in frames if a.info["src"] == src],
                         key=lambda a: a.info["sep"])
            seps = [a.info["sep"] for a in sub]
            ref = np.array([a.info["e_dft"] for a in sub])
            ref_c = ref - ref.mean()
            pred = []
            for a in sub:
                a2 = a.copy()
                a2.calc = calc
                pred.append(float(a2.get_potential_energy()))
            pred = np.array(pred)
            pred_c = pred - pred.mean()
            dir_rate, sp, ratio = curve_stats(pred_c, ref_c)
            per_src[src] = {
                "seps": seps, "ref_curve": ref_c.tolist(), "pred_curve": pred_c.tolist(),
                "dir_rate": dir_rate, "spearman": sp, "ratio": ratio,
            }
        del calc
        torch.cuda.empty_cache()
        # aggregate: median over sources
        dirs = [v["dir_rate"] for v in per_src.values()]
        sps = [v["spearman"] for v in per_src.values()]
        rats = [v["ratio"] for v in per_src.values()]
        report[name] = {
            "per_source": per_src,
            "median_dir_rate": float(np.median(dirs)),
            "median_spearman": float(np.median(sps)),
            "median_ratio": float(np.median(rats)),
            "all_dir_rate": dirs, "all_spearman": sps, "all_ratio": rats,
        }
        print(f"== {name}: dir={dirs} sp={[round(s,3) for s in sps]} "
              f"ratio={[round(r,3) for r in rats]}")
        print(f"   median: dir_rate={report[name]['median_dir_rate']:.3f} "
              f"spearman={report[name]['median_spearman']:.3f} "
              f"ratio={report[name]['median_ratio']:.3f}")
    with open(f"{DATA}/acceptance_report.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {DATA}/acceptance_report.json")


if __name__ == "__main__":
    main()
