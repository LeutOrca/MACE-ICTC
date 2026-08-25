#!/usr/bin/env python3
"""Parse one hash-linked Graphene PBE/PBE+MBD@rsSCS pair."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read

from mace_ictc.dispersion_delta import periodic_geometry_sha256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_vasp_text(outcar_text: str, oszicar_text: str) -> dict:
    version = re.search(r"vasp\.([0-9.]+)", outcar_text)
    ivdw_values = re.findall(r"(?mi)^\s*IVDW\s*=\s*(-?\d+)", outcar_text)
    energies = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-+.\dEe]+)", outcar_text)
    force_blocks = re.findall(
        r"TOTAL-FORCE \(eV/Angst\)\s*\n\s*-+\s*\n(.*?)\n\s*--+",
        outcar_text,
        re.S,
    )
    fft_values = re.findall(
        r"dimension x,y,z NGXF=\s*(\d+) NGYF=\s*(\d+) NGZF=\s*(\d+)",
        outcar_text,
    )
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
    edisp_values = re.findall(
        rf"(?mi)^\s*Edisp\(N=inf\):\s*({number})\s*$", outcar_text
    )
    if not edisp_values:
        edisp_values = re.findall(
            rf"(?mi)^\s*Edisp \(eV\)\s*=?\s*({number})\s*$", outcar_text
        )
    if not version or not energies or not force_blocks:
        raise ValueError("VASP version, energy, or force block is missing")
    positions, forces = [], []
    for line in force_blocks[-1].strip().splitlines():
        fields = line.split()
        if len(fields) == 6:
            positions.append([float(value) for value in fields[:3]])
            forces.append([float(value) for value in fields[3:]])
    de_values = re.findall(r"F=\s*[-+.\dEe]+.*?d E\s*=\s*([-+.\dEe]+)", oszicar_text)
    last_de = float(de_values[-1]) if de_values else None
    return {
        "vasp_version": version.group(1),
        "ivdw": int(ivdw_values[-1]) if ivdw_values else None,
        "energy_eV": float(energies[-1]),
        "positions_A": positions,
        "forces_eV_A": forces,
        "last_dE_eV": last_de,
        "electronic_converged": last_de is not None and abs(last_de) < 1.0e-5,
        "run_complete": "General timing and accounting informations" in outcar_text,
        "fft_grid": [int(value) for value in fft_values[-1]] if fft_values else None,
        "edisp_eV": float(edisp_values[-1]) if edisp_values else None,
        "pd_failure_signature": "d_lr(pp)<=0" in outcar_text,
    }


def parse_run(run_dir: Path) -> dict:
    outcar = run_dir / "OUTCAR"
    oszicar = run_dir / "OSZICAR"
    if not outcar.is_file() or not oszicar.is_file():
        raise FileNotFoundError(f"OUTCAR or OSZICAR missing in {run_dir}")
    parsed = parse_vasp_text(
        outcar.read_text(errors="replace"), oszicar.read_text(errors="replace")
    )
    parsed["outcar_sha256"] = sha256(outcar)
    parsed["oszicar_sha256"] = sha256(oszicar)
    return parsed


def _audit_inputs(pair: dict) -> None:
    for method, payload in pair["methods"].items():
        run_dir = Path(payload["run_dir"])
        for filename, expected in payload["input_sha256"].items():
            actual = sha256(run_dir / filename)
            if actual != expected:
                raise ValueError(
                    f"{method} {filename} changed after pairing: {actual} != {expected}"
                )


def parse_pair(pair_dir: Path) -> dict:
    mbd_dir = pair_dir / "mbd-rsscs"
    pbe_dir = pair_dir / "pbe"
    pair = json.loads((mbd_dir / "PAIR.json").read_text())
    _audit_inputs(pair)
    mbd = parse_run(mbd_dir)
    if pair["existing_pbe_reuse_eligible"]:
        pbe_result_path = Path(pair["existing_pbe_result"])
        if sha256(pbe_result_path) != pair["existing_pbe_result_sha256"]:
            raise ValueError("existing PBE result changed after pairing")
        pbe = json.loads(pbe_result_path.read_text())
        pbe_source = "reused-existing-pbe"
    else:
        pbe = parse_run(pbe_dir)
        pbe_source = "new-paired-pbe"

    poscar_atoms = read(mbd_dir / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        poscar_atoms.positions,
        poscar_atoms.numbers,
        poscar_atoms.cell.array,
        poscar_atoms.pbc,
    )
    if geometry_hash != pair["periodic_geometry_sha256"]:
        raise ValueError("periodic geometry hash no longer matches PAIR.json")
    mbd_positions = np.asarray(mbd["positions_A"], dtype=float)
    pbe_positions = np.asarray(pbe["positions_A"], dtype=float)
    mbd_forces = np.asarray(mbd["forces_eV_A"], dtype=float)
    pbe_forces = np.asarray(pbe["forces_eV_A"], dtype=float)
    expected_shape = (len(poscar_atoms), 3)
    if mbd_positions.shape != expected_shape or pbe_positions.shape != expected_shape:
        raise ValueError("PBE or MBD result has the wrong atom count")
    input_positions = np.asarray(poscar_atoms.positions, dtype=float)
    position_max_abs_diff = float(np.max(np.abs(mbd_positions - pbe_positions)))
    position_input_max_abs_diff = float(
        max(
            np.max(np.abs(mbd_positions - input_positions)),
            np.max(np.abs(pbe_positions - input_positions)),
        )
    )
    if position_max_abs_diff > 2.0e-6 or position_input_max_abs_diff > 2.0e-5:
        raise ValueError(
            "paired PBE/MBD positions are not the immutable input geometry: "
            f"pair_diff={position_max_abs_diff:.3e} A, "
            f"input_diff={position_input_max_abs_diff:.3e} A"
        )
    delta_energy = float(mbd["energy_eV"] - pbe["energy_eV"])
    delta_forces = mbd_forces - pbe_forces
    edisp_error = (
        abs(delta_energy - float(mbd["edisp_eV"]))
        if mbd["edisp_eV"] is not None
        else math.inf
    )
    z = mbd_positions[:, 2]
    upper = z > np.median(z)
    lower = ~upper
    upper_fz = float(delta_forces[upper, 2].mean())
    lower_fz = float(delta_forces[lower, 2].mean())
    net_force = delta_forces.sum(axis=0)
    pbe_valid = bool(
        pbe.get("valid", True)
        and pbe.get("electronic_converged", True)
        and pbe.get("run_complete", True)
        and pbe.get("vasp_version") == pair["expected_vasp_version"]
        and pbe.get("ivdw") == 0
    )
    requested_fft_grid = pair.get("requested_fft_grid")
    fft_grid_matches = bool(
        requested_fft_grid is None
        or (
            list(mbd.get("fft_grid") or []) == list(requested_fft_grid)
            and list(pbe.get("fft_grid") or []) == list(requested_fft_grid)
        )
    )
    valid = bool(
        pbe_valid
        and mbd["vasp_version"] == pair["expected_vasp_version"]
        and mbd["ivdw"] == 202
        and mbd["electronic_converged"]
        and mbd["run_complete"]
        and mbd["fft_grid"] is not None
        and fft_grid_matches
        and mbd["edisp_eV"] is not None
        and not mbd["pd_failure_signature"]
        and np.isfinite(delta_forces).all()
        and math.isfinite(delta_energy)
        and edisp_error <= 2.0e-4
    )
    return {
        "schema": "mace-ictc-vasp-mbd-rsscs-delta-v1",
        "parsed_utc": datetime.now(timezone.utc).isoformat(),
        "valid": valid,
        "name": pair["name"],
        "kmesh": pair["kmesh"],
        "base_method": pair["base_method"],
        "reference_method": pair["reference_method"],
        "reference_backend": pair["reference_backend"],
        "boundary_condition": pair["boundary_condition"],
        "periodic_geometry_sha256": pair["periodic_geometry_sha256"],
        "common_settings_sha256": pair["common_settings_sha256"],
        "pbe_source": pbe_source,
        "pbe_result_sha256": (
            pair["existing_pbe_result_sha256"]
            if pbe_source == "reused-existing-pbe"
            else pbe["outcar_sha256"]
        ),
        "mbd_outcar_sha256": mbd["outcar_sha256"],
        "vasp_version": mbd["vasp_version"],
        "ivdw": mbd["ivdw"],
        "fft_grid": mbd["fft_grid"],
        "pbe_fft_grid": pbe.get("fft_grid"),
        "requested_fft_grid": requested_fft_grid,
        "fft_grid_matches_request": fft_grid_matches,
        "position_max_abs_diff_A": position_max_abs_diff,
        "position_input_max_abs_diff_A": position_input_max_abs_diff,
        "pbe_vasp_version": pbe.get("vasp_version"),
        "pbe_ivdw": pbe.get("ivdw"),
        "pbe_energy_eV": float(pbe["energy_eV"]),
        "mbd_energy_eV": float(mbd["energy_eV"]),
        "delta_energy_eV": delta_energy,
        "vasp_edisp_eV": mbd["edisp_eV"],
        "edisp_abs_error_eV": edisp_error,
        "positions_A": mbd_positions.tolist(),
        "atomic_numbers": poscar_atoms.numbers.tolist(),
        "cell_A": poscar_atoms.cell.array.tolist(),
        "delta_forces_eV_A": delta_forces.tolist(),
        "net_delta_force_eV_A": net_force.tolist(),
        "net_delta_force_norm_eV_A": float(np.linalg.norm(net_force)),
        "upper_delta_fz_mean_eV_A": upper_fz,
        "lower_delta_fz_mean_eV_A": lower_fz,
        "normal_antisymmetric_delta_fz_eV_A": 0.5 * (upper_fz - lower_fz),
        "pd_guard_triggered": int(mbd["pd_failure_signature"]),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite parsed MBD delta: {args.output}")
    payload = parse_pair(args.pair_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in (
        "name",
        "kmesh",
        "valid",
        "pbe_source",
        "delta_energy_eV",
        "vasp_edisp_eV",
        "edisp_abs_error_eV",
        "normal_antisymmetric_delta_fz_eV_A",
        "fft_grid",
    )}, indent=2))
    if not payload["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
