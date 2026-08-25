#!/usr/bin/env python3
"""Parse one paired PBE-only calculation and construct exact D3 differences."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_vasp(run_dir: Path) -> dict:
    outcar = run_dir / "OUTCAR"
    oszicar = run_dir / "OSZICAR"
    if not outcar.is_file() or not oszicar.is_file():
        raise FileNotFoundError("OUTCAR or OSZICAR missing")
    out = outcar.read_text(errors="replace")
    osz = oszicar.read_text(errors="replace")
    energies = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+.\dEe]+)", out)
    blocks = re.findall(
        r"TOTAL-FORCE \(eV/Angst\)\s*\n\s*-+\s*\n(.*?)\n\s*--+", out, re.S
    )
    if not energies or not blocks:
        raise ValueError("energy or force block missing")
    positions, forces = [], []
    for line in blocks[-1].strip().splitlines():
        fields = line.split()
        if len(fields) == 6:
            positions.append([float(value) for value in fields[:3]])
            forces.append([float(value) for value in fields[3:]])
    de_values = re.findall(r"F=\s*[-+.\dEe]+.*?d E\s*=\s*([-+.\dEe]+)", osz)
    last_de = float(de_values[-1]) if de_values else None
    return {
        "energy_eV": float(energies[-1]),
        "positions_A": positions,
        "forces_eV_A": forces,
        "last_dE_eV": last_de,
        "electronic_converged": last_de is not None and abs(last_de) < 1.0e-5,
        "run_complete": "General timing and accounting informations" in out,
        "outcar_sha256": sha256(outcar),
        "oszicar_sha256": sha256(oszicar),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pbe-result-dir", type=Path, required=True)
    parser.add_argument("--delta-result-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    pair = json.loads((run_dir / "PAIR.json").read_text())
    reference_result_path = Path(pair["reference_result"])
    reference_run = Path(pair["reference_run"])
    if sha256(reference_result_path) != pair["reference_result_sha256"]:
        raise ValueError("reference result changed after pairing")
    if sha256(reference_run / "OUTCAR") != pair["reference_outcar_sha256"]:
        raise ValueError("reference OUTCAR changed after pairing")

    pbe = parse_vasp(run_dir)
    reference = json.loads(reference_result_path.read_text())
    d3_positions = np.asarray(reference["pos"], dtype=float)
    d3_forces = np.asarray(reference["forces"], dtype=float)
    pbe_positions = np.asarray(pbe["positions_A"], dtype=float)
    pbe_forces = np.asarray(pbe["forces_eV_A"], dtype=float)
    if d3_positions.shape != (64, 3) or pbe_positions.shape != (64, 3):
        raise ValueError("paired calculation does not contain 64 positions")
    position_max_abs_diff = float(np.max(np.abs(d3_positions - pbe_positions)))
    if position_max_abs_diff > 2.0e-6:
        raise ValueError(f"paired positions differ by {position_max_abs_diff:.3e} A")

    delta_forces = d3_forces - pbe_forces
    delta_energy = float(reference["energy_eV"] - pbe["energy_eV"])
    z = d3_positions[:, 2]
    upper = z > np.median(z)
    lower = ~upper
    upper_fz = float(delta_forces[upper, 2].mean())
    lower_fz = float(delta_forces[lower, 2].mean())
    normal_antisymmetric = 0.5 * (upper_fz - lower_fz)
    net_force = delta_forces.sum(axis=0)

    d3_out = (reference_run / "OUTCAR").read_text(errors="replace")
    edisp_values = re.findall(r"Edisp \(eV\)\s*([-+.\dEe]+)", d3_out)
    edisp = float(edisp_values[-1]) if edisp_values else None
    edisp_abs_error = abs(delta_energy - edisp) if edisp is not None else None

    valid = bool(
        pbe["electronic_converged"]
        and pbe["run_complete"]
        and len(pbe_forces) == 64
        and math.isfinite(delta_energy)
        and np.isfinite(delta_forces).all()
    )
    pbe_payload = {
        "schema": "mace-ictc-pbe-only-v1",
        "name": pair["name"],
        "parsed_utc": datetime.now(timezone.utc).isoformat(),
        "valid": valid,
        **pbe,
    }
    delta_payload = {
        "schema": "mace-ictc-d3-delta-v1",
        "name": pair["name"],
        "valid": valid,
        "reference_result_sha256": pair["reference_result_sha256"],
        "pbe_outcar_sha256": pbe["outcar_sha256"],
        "position_max_abs_diff_A": position_max_abs_diff,
        "delta_energy_eV": delta_energy,
        "vasp_edisp_eV": edisp,
        "edisp_abs_error_eV": edisp_abs_error,
        "delta_forces_eV_A": delta_forces.tolist(),
        "net_delta_force_eV_A": net_force.tolist(),
        "net_delta_force_norm_eV_A": float(np.linalg.norm(net_force)),
        "upper_delta_fz_mean_eV_A": upper_fz,
        "lower_delta_fz_mean_eV_A": lower_fz,
        "normal_antisymmetric_delta_fz_eV_A": normal_antisymmetric,
    }
    args.pbe_result_dir.mkdir(parents=True, exist_ok=True)
    args.delta_result_dir.mkdir(parents=True, exist_ok=True)
    (args.pbe_result_dir / f"{pair['name']}.json").write_text(json.dumps(pbe_payload, indent=2) + "\n")
    (args.delta_result_dir / f"{pair['name']}.json").write_text(json.dumps(delta_payload, indent=2) + "\n")
    print(json.dumps({key: delta_payload[key] for key in (
        "name", "valid", "delta_energy_eV", "vasp_edisp_eV", "edisp_abs_error_eV",
        "net_delta_force_norm_eV_A", "normal_antisymmetric_delta_fz_eV_A",
    )}, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
