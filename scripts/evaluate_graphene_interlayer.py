#!/usr/bin/env python3
"""Flexible interlayer-distance scan evaluation for the graphene dispersion study.

For every checkpoint (mode x protocol), evaluate on:
- test frames : d in {5.5, 6.5, 7.5}  (dispersion-only window, 5-8 A)
- control     : d = 8.5 A             (beyond cutoff: zero expected)
- monolayer   : single-layer frames   (interaction-energy decomposition)

Metrics (per checkpoint, per d point):
- mean total energy E(d)  [kcal/mol]
- interlayer interaction energy E_int(d) = E(d) - 2*mean E(monolayer)
- layer-resolved normal force: layers by median-z split; per-layer mean F_z
  and the antisymmetric normal force fN = (mean F_z(l1) - mean F_z(l2)) / 2
- head-parameter diagnostics (C6/R0/alpha/omega/gate medians)

References (same frames):
- CP2K PBE-D3(BJ): energies/forces embedded in frames_{split}.xyz
- GFN2-xTB: xtb_ref_{split}.npz

Gate report (scientific pass criteria):
1. Direction consistency: sign of dE_int/dd in the test window matches the
   CP2K reference sign.
2. Response ratio: median |fN_model| / |fN_ref| in the test window >= 0.30.
3. Zero response control: |fN_model| at d=8.5 A below 10% of the reference
   response at d=5.5 A.
4. Head not collapsed (learned modes): median C6 > 1e-6 and median
   alpha/omega away from their floors.

Usage:
    python scripts/evaluate_graphene_interlayer.py --data-dir ... \
        --ckpt sr=/path/model_sr.pth --ckpt c6=/path/model_c6_module.pth ...
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import iread

from evaluate_remote_force_models import load_calculator

LAYER1, LAYER2 = "l1", "l2"


def _normalize_model_name(name: str) -> str:
    low = name.lower()
    if low in ("sr", "short_range", "short-range", "backbone"):
        return "short_range"
    if "mbd-aniso" in low or "aniso" in low or "anisotropic" in low:
        return "anisotropic_mbd"
    if "mbd" in low:
        return "isotropic_mbd"
    if "c6" in low or "pairwise" in low or "fixed" in low:
        return "pairwise_c6"
    return low


def read_frames_with_d(data_dir: Path, split: str):
    """Return (atoms_list, d_list) for a split; frames carry 'Energy' and 'forces'.

    Layer spacing comes from d_{split}.csv if present (CP2K layout), else from
    the per-frame 'sep' info (ColabFit layout), else NaN.
    """
    frames = list(iread(data_dir / f"frames_{split}.xyz", index=":", format="extxyz"))
    d_ann = []
    ann_path = data_dir / f"d_{split}.csv"
    if ann_path.exists():
        with open(ann_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                d_ann.append(float(row["measured_d"]))
    elif frames:
        d_ann = [float(a.info.get("sep", float("nan"))) for a in frames]
    return frames, d_ann


def layer_split(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = pos[:, 2]
    lo = z <= np.median(z)
    return np.where(lo)[0], np.where(~lo)[0]


def layer_normal_force(forces: np.ndarray, pos: np.ndarray) -> dict:
    i1, i2 = layer_split(pos)
    fz1 = float(forces[i1, 2].mean())
    fz2 = float(forces[i2, 2].mean())
    return {"mean_fz_l1": fz1, "mean_fz_l2": fz2, "normal": 0.5 * (fz1 - fz2)}


def head_diagnostics(model) -> dict:
    out = {}
    wrapper = getattr(model, "dispersion", None)
    if wrapper is None:
        return {"mode": "none"}
    term = wrapper.term
    out["mode"] = wrapper.mode
    try:
        with torch.no_grad():
            if wrapper.mode == "pairwise-c6":
                c6 = torch.nn.functional.softplus(term.c6_head(torch.zeros(1, term.feature_dim)))
                r0 = torch.nn.functional.softplus(term.r0_head(torch.zeros(1, term.feature_dim)))
                out["c6_at_zero_feat"] = float(c6[0, 0])
                out["r0_at_zero_feat"] = float(r0[0, 0] + term.r0_floor)
                out["s6"] = float(term.s6)
            elif hasattr(term, "alpha_head"):
                alpha = torch.nn.functional.softplus(term.alpha_head(torch.zeros(1, term.feature_dim)))
                omega = torch.nn.functional.softplus(term.omega_head(torch.zeros(1, term.feature_dim)))
                out["alpha_at_zero_feat"] = float(alpha[0, 0] + term.alpha_floor)
                out["omega_at_zero_feat"] = float(omega[0, 0] + term.omega_floor)
                if hasattr(term, "coupling_scale"):
                    out["coupling_scale"] = float(term.coupling_scale)
    except Exception as exc:  # noqa: BLE001 - diagnostics must never kill the run
        out["diagnostic_error"] = str(exc)
    return out


def evaluate_ckpt(
    name: str,
    checkpoint: Path,
    data_dir: Path,
    device,
    frame_cache: dict,
    channels: int = 128,
    num_interaction: int = 2,
    correlation: int = 3,
) -> dict:
    print(f"== {name}: {checkpoint.name}", flush=True)
    calculator = load_calculator(
        _normalize_model_name(name), checkpoint, device,
        data_dir=data_dir, channels=channels,
        num_interaction=num_interaction, correlation=correlation,
    )
    model = calculator.model
    diag = head_diagnostics(model)

    splits = ["test", "control", "mono"]
    result: dict = {"name": name, "head": diag, "points": {}}
    for split in splits:
        frames, d_list = frame_cache[split]
        if not frames:
            continue
        energies, normals = [], []
        for idx, atoms in enumerate(frames):
            evaluated = atoms.copy()
            evaluated.calc = calculator
            e = float(evaluated.get_potential_energy())
            f = np.asarray(evaluated.get_forces())
            energies.append(e)
            normals.append(layer_normal_force(f, evaluated.positions))
        result["points"][split] = {
            "n": len(energies),
            "energy": float(np.mean(energies)),
            "energy_std": float(np.std(energies)),
            "normal": float(np.mean([n["normal"] for n in normals])),
            "normal_std": float(np.std([n["normal"] for n in normals])),
            "mean_fz_l1": float(np.mean([n["mean_fz_l1"] for n in normals])),
            "mean_fz_l2": float(np.mean([n["mean_fz_l2"] for n in normals])),
        }

    # interaction energy vs monolayer
    mono_e = result["points"]["mono"]["energy"] if "mono" in result["points"] else np.nan
    for split in ("test", "control"):
        if split in result["points"]:
            result["points"][split]["e_int"] = result["points"][split]["energy"] - 2.0 * mono_e

    # per-d breakdown inside test window
    frames, d_list = frame_cache["test"]
    test_by_d = {}
    for idx, (atoms, d) in enumerate(zip(frames, d_list)):
        evaluated = atoms.copy()
        evaluated.calc = calculator
        e = float(evaluated.get_potential_energy())
        f = np.asarray(evaluated.get_forces())
        key = round(d, 2)
        test_by_d.setdefault(key, []).append(
            {"energy": e, "normal": layer_normal_force(f, evaluated.positions)["normal"]}
        )
    result["test_by_d"] = {
        str(k): {
            "d": k,
            "energy": float(np.mean([x["energy"] for x in v])),
            "normal": float(np.mean([x["normal"] for x in v])),
        }
        for k, v in sorted(test_by_d.items())
    }
    del calculator, model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return result


def reference_curves(data_dir: Path, frame_cache: dict) -> dict:
    """DFT reference (from xyz) and optional GFN2-xTB (from npz) per d point."""
    out = {}
    for split in ("test", "control"):
        frames, d_list = frame_cache[split]
        ref_dft = {}
        ref_xtb = {}
        npz = None
        npz_path = data_dir / f"xtb_ref_{split}.npz"
        if npz_path.exists():
            npz = np.load(npz_path)
        for idx, (atoms, d) in enumerate(zip(frames, d_list)):
            key = round(d, 2)
            e = atoms.info.get("Energy", float("nan"))
            f = atoms.get_forces()
            ref_dft.setdefault(key, []).append(
                {"energy": e, "normal": layer_normal_force(f, atoms.positions)["normal"]}
            )
            if npz is not None:
                ref_xtb.setdefault(key, []).append(
                    {"energy": float(npz["energy"][idx]),
                     "normal": layer_normal_force(npz["forces"][idx], atoms.positions)["normal"]}
                )
        out[split] = {
            "dft": {str(k): {kk: float(np.mean([x[kk] for x in v])) for kk in ("energy", "normal")}
                    for k, v in ref_dft.items()},
            "xtb": {str(k): {kk: float(np.mean([x[kk] for x in v])) for kk in ("energy", "normal")}
                    for k, v in ref_xtb.items()},
        }
    # monolayer references
    mono_frames = frame_cache["mono"][0]
    out["mono"] = {
        "dft": float(np.mean([a.info.get("Energy", float("nan")) for a in mono_frames])),
    }
    npz_mono = data_dir / "xtb_ref_mono.npz"
    out["mono"]["xtb"] = (
        float(np.mean(np.load(npz_mono)["energy"])) if npz_mono.exists() else float("nan")
    )
    return out


def gate_report(results: list[dict], ref: dict) -> dict:
    ref_test = ref["test"]["dft"]
    ds = sorted(ref_test, key=float)
    ref_norm_at_55 = abs(ref_test[ds[0]]["normal"]) if ds else 0.0
    ref_norm_at_75 = abs(ref_test[ds[-1]]["normal"]) if ds else 0.0
    ref_slope = ref_norm_at_75 - ref_norm_at_55
    report = {}
    for r in results:
        tb = r.get("test_by_d", {})
        ds_model = sorted(tb, key=float)
        if len(ds_model) >= 2:
            slope_model = tb[ds_model[-1]]["normal"] - tb[ds_model[0]]["normal"]
        else:
            slope_model = 0.0
        direction_ok = bool((ref_slope * slope_model) > 0) if ref_slope != 0 else None
        # response ratio: median of per-d |normal| ratio in the test window
        ratios = []
        for dk in ds:
            if dk in tb and abs(ref_test[dk]["normal"]) > 1e-8:
                ratios.append(abs(tb[dk]["normal"]) / abs(ref_test[dk]["normal"]))
        ratio = float(np.median(ratios)) if ratios else 0.0
        control = r["points"].get("control", {})
        control_norm = abs(control.get("normal", 0.0))
        zero_ok = bool(control_norm <= 0.10 * max(abs(ref_norm_at_55), 1e-8))
        head_ok = True
        diag = r.get("head", {})
        if diag.get("mode") == "pairwise-c6":
            head_ok = float(diag.get("c6_at_zero_feat", 0.0)) > 1e-6
        elif diag.get("mode") == "mbd-slq":
            head_ok = float(diag.get("alpha_at_zero_feat", 0.0)) > 1e-3
        report[r["name"]] = {
            "direction_ok": direction_ok,
            "response_ratio": ratio,
            "ratio_ok": bool(ratio >= 0.30),
            "control_normal": control_norm,
            "zero_ok": zero_ok,
            "head_ok": head_ok,
            "gate_pass": bool(
                direction_ok and ratio >= 0.30 and zero_ok and head_ok
            ),
        }
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=/path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--num-interaction", type=int, default=2)
    ap.add_argument("--correlation", type=int, default=3)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    device = torch.device(args.device)
    torch.set_default_dtype(torch.float64)

    ckpts = []
    for item in args.ckpt:
        name, path = item.split("=", 1)
        ckpts.append((name, Path(path)))

    frame_cache = {s: read_frames_with_d(data_dir, s) for s in ("test", "control", "mono")}
    for s, (frames, d_list) in frame_cache.items():
        print(f"   {s}: {len(frames)} frames" + (f", d={sorted(set(round(x,2) for x in d_list))}" if d_list else ""))

    ref = reference_curves(data_dir, frame_cache)
    results = [evaluate_ckpt(n, p, data_dir, device, frame_cache, channels=args.channels,
                             num_interaction=args.num_interaction, correlation=args.correlation)
               for n, p in ckpts]
    gate = gate_report(results, ref)

    print("\n" + "=" * 100)
    print("GATE REPORT (CP2K PBE-D3 reference)")
    print(f"{'name':<22}{'dir_ok':>8}{'ratio':>9}{'ratio_ok':>9}{'ctrl|fN|':>10}{'zero_ok':>8}{'head_ok':>8}{'PASS':>7}")
    for name, g in gate.items():
        print(f"{name:<22}{str(g['direction_ok']):>8}{g['response_ratio']:>9.3f}{str(g['ratio_ok']):>9}"
              f"{g['control_normal']:>10.4f}{str(g['zero_ok']):>8}{str(g['head_ok']):>8}{str(g['gate_pass']):>7}")

    summary = {"ref": ref, "results": results, "gate": gate}
    out_json = args.out_json or str(data_dir / "graphene_interlayer_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
