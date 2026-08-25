#!/usr/bin/env python3
"""Prepare one immutable MD22 VASP MBD energy-only run directory."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.io import read, write

from mace_ictc.dispersion_delta import periodic_geometry_sha256


SPECIES_ORDER = ("H", "C", "N", "O")
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"


def _load_helper(filename: str, module_name: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load helper module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DATA = _load_helper("md22_mbd_data.py", "md22_mbd_data")
geometry_sha256 = _DATA.geometry_sha256
iter_extended_xyz = _DATA.iter_extended_xyz
molecular_geometry_sha256 = _DATA.molecular_geometry_sha256
sha256_file = _DATA.sha256_file
validate_charge_contract = _DATA.validate_charge_contract


def potcar_metadata(
    path: str | Path, *, expected_symbols: Sequence[str] | None = None
) -> dict:
    """Return and validate the ordered TITEL/ZVAL/ENMAX POTCAR contract."""

    source = Path(path)
    text = source.read_text(encoding="latin-1")
    symbols = re.findall(r"(?m)^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)", text)
    zvals = [float(value) for value in re.findall(rf"\bZVAL\s*=\s*({_NUMBER})", text)]
    enmax = [float(value) for value in re.findall(rf"\bENMAX\s*=\s*({_NUMBER})", text)]
    if not symbols or len(zvals) != len(symbols) or len(enmax) != len(symbols):
        raise ValueError("POTCAR does not contain one TITEL/ZVAL/ENMAX triplet per dataset")
    if expected_symbols is not None and symbols != list(expected_symbols):
        raise ValueError(
            f"POTCAR species order {symbols} != expected {list(expected_symbols)}"
        )
    if not all(math.isfinite(value) and value > 0.0 for value in zvals + enmax):
        raise ValueError("POTCAR contains invalid ZVAL or ENMAX metadata")
    return {
        "sha256": sha256_file(source),
        "symbols": symbols,
        "zval": zvals,
        "enmax_eV": enmax,
        "max_enmax_eV": max(enmax),
    }


def _find_frame(source: Path, frame_index: int) -> dict:
    if frame_index < 0:
        raise ValueError("frame index must be non-negative")
    for frame in iter_extended_xyz(source):
        if frame["index"] == frame_index:
            return frame
    raise ValueError(f"source does not contain frame {frame_index}")


def _group_species(symbols: Sequence[str]) -> tuple[list[int], list[int]]:
    unexpected = sorted(set(symbols) - set(SPECIES_ORDER))
    if unexpected:
        raise ValueError(f"source contains unsupported species: {unexpected}")
    poscar_to_original = sorted(
        range(len(symbols)), key=lambda index: SPECIES_ORDER.index(symbols[index])
    )
    original_to_poscar = [-1] * len(symbols)
    for poscar_index, original_index in enumerate(poscar_to_original):
        original_to_poscar[original_index] = poscar_index
    return poscar_to_original, original_to_poscar


def _cell_and_positions(
    positions_A: np.ndarray, *, net_gap_A: float, cell_shape: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(positions_A, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("source positions must be a finite N x 3 array")
    if not math.isfinite(net_gap_A) or net_gap_A <= 0.0:
        raise ValueError("net image gap must be finite and positive")
    spans = np.ptp(positions, axis=0)
    if cell_shape == "orthorhombic":
        lengths = spans + net_gap_A
    elif cell_shape == "cubic":
        lengths = np.full(3, float(spans.max() + net_gap_A))
    else:
        raise ValueError("cell shape must be 'orthorhombic' or 'cubic'")
    shifted = positions - positions.min(axis=0, keepdims=True)
    shifted += 0.5 * (lengths - spans)
    return np.diag(lengths), shifted, spans


def _write_incar(path: Path, name: str) -> None:
    path.write_text(
        f"SYSTEM = {name}\n"
        "PREC = Accurate\n"
        "ENCUT = 400\n"
        "EDIFF = 1e-06\n"
        "NELM = 200\n"
        "ISMEAR = 0\n"
        "SIGMA = 0.10\n"
        "IVDW = 202\n"
        "NSW = 0\n"
        "IBRION = -1\n"
        "ISIF = 2\n"
        "LREAL = .FALSE.\n"
        "LORBIT = 11\n"
        "NPAR = 1\n"
        "ALGO = Fast\n"
        "LWAVE = .FALSE.\n"
        "LCHARG = .FALSE.\n"
        "VDW_SR = 0.83\n"
        "LSCSGRAD = .FALSE.\n"
        "LVDWEXPANSION = .TRUE.\n"
        "ITIM = -1\n"
    )


def _write_kpoints(path: Path, name: str) -> None:
    path.write_text(
        f"MD22 {name}, Gamma-centered 1x1x1\n"
        "0\n"
        "Gamma\n"
        "1 1 1\n"
        "0 0 0\n"
    )


def _stage_potcar(potcar_root: Path, output: Path) -> tuple[dict, dict[str, str]]:
    individual_hashes: dict[str, str] = {}
    with output.open("xb") as destination:
        for symbol in SPECIES_ORDER:
            source = potcar_root / symbol / "POTCAR"
            if not source.is_file():
                raise FileNotFoundError(f"missing {symbol} POTCAR: {source}")
            metadata = potcar_metadata(source, expected_symbols=[symbol])
            individual_hashes[symbol] = metadata["sha256"]
            destination.write(source.read_bytes())
    combined = potcar_metadata(output, expected_symbols=SPECIES_ORDER)
    expected_zval = [1.0, 4.0, 5.0, 6.0]
    if not np.allclose(combined["zval"], expected_zval, atol=1.0e-12, rtol=0.0):
        raise ValueError(f"POTCAR ZVAL contract mismatch: {combined['zval']}")
    return combined, individual_hashes


def prepare_md22_run(
    source_xyz: str | Path,
    output_root: str | Path,
    *,
    system: str,
    frame_index: int,
    potcar_root: str | Path,
    net_gap_A: float,
    cell_shape: str,
    role: str,
    source_commit: str,
    source_audit_semantic_sha256: str,
    primary_split: str | None = None,
) -> dict:
    """Prepare a single fixed-geometry, Gamma-only MD22 VASP input set."""

    source = Path(source_xyz).resolve()
    output = Path(output_root).resolve()
    potentials = Path(potcar_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite prepared root: {output}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase Git SHA1")
    if not re.fullmatch(r"[0-9a-f]{64}", source_audit_semantic_sha256):
        raise ValueError("source audit semantic SHA256 must be 64 lowercase hex characters")
    if role not in {"numerical_gate_only", "production_label"}:
        raise ValueError("role must be numerical_gate_only or production_label")
    if role == "numerical_gate_only" and primary_split is not None:
        raise ValueError("numerical-gate frames cannot carry a primary split")
    if primary_split not in {None, "train", "validation", "test"}:
        raise ValueError("invalid primary split")

    frame = _find_frame(source, int(frame_index))
    symbols = frame["symbols"]
    charge = validate_charge_contract(system, dict(Counter(symbols)))
    poscar_to_original, original_to_poscar = _group_species(symbols)
    grouped_symbols = [symbols[index] for index in poscar_to_original]
    grouped_source_positions = frame["positions_A"][poscar_to_original]
    cell, shifted_positions, source_spans = _cell_and_positions(
        grouped_source_positions, net_gap_A=float(net_gap_A), cell_shape=cell_shape
    )
    atoms = Atoms(
        grouped_symbols,
        positions=shifted_positions,
        cell=cell,
        pbc=True,
    )

    part = output.with_name(output.name + f".part.{os.getpid()}")
    if part.exists():
        raise FileExistsError(f"staging root already exists: {part}")
    try:
        run_dir = part / "run"
        for child in (run_dir, part / "results", part / "logs", part / "provenance"):
            child.mkdir(parents=True, exist_ok=False)
        name = f"md22-{system.lower()}-f{frame_index:05d}-{cell_shape}-g{net_gap_A:g}"
        _write_incar(run_dir / "INCAR", name)
        _write_kpoints(run_dir / "KPOINTS", name)
        combined_potcar, individual_potcar_hashes = _stage_potcar(
            potentials, run_dir / "POTCAR"
        )
        write(
            run_dir / "POSCAR",
            atoms,
            format="vasp",
            direct=True,
            vasp5=True,
            sort=False,
        )
        staged = read(run_dir / "POSCAR")
        if staged.get_chemical_symbols() != grouped_symbols:
            raise ValueError("POSCAR atom permutation differs from frozen grouping")
        staged_spans = np.ptp(staged.positions, axis=0)
        actual_gaps = staged.cell.lengths() - staged_spans
        if not np.allclose(actual_gaps, net_gap_A, atol=1.0e-8, rtol=0.0):
            if cell_shape != "cubic" or np.any(actual_gaps < net_gap_A - 1.0e-8):
                raise ValueError("staged POSCAR does not satisfy the net image-gap contract")

        input_hashes = {
            filename: sha256_file(run_dir / filename)
            for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        }
        metadata = {
            "schema": "mace-ictc-vasp-mbd-energy-input-v2",
            "name": name,
            "scope": "md22-mbd-energy-component",
            "label_kind": "mbd_energy_component",
            "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
            "reference_backend": "VASP k-space MBD@rsSCS",
            "boundary_condition": "periodic-3d isolated-molecule supercell",
            "expected_vasp_version": "6.4.1",
            "source_system": system,
            "source_frame_index": int(frame_index),
            "source_xyz": str(source),
            "source_xyz_sha256": sha256_file(source),
            "source_geometry_sha256": geometry_sha256(symbols, frame["positions_A"]),
            "source_molecular_geometry_sha256": molecular_geometry_sha256(
                symbols, frame["positions_A"]
            ),
            "source_energy_kcal_mol": frame["energy_kcal_mol"],
            "source_audit_semantic_sha256": source_audit_semantic_sha256,
            "formal_charge": charge["formal_charge"],
            "expected_valence_electrons": charge["expected_valence_electrons"],
            "incar_nelect_override": False,
            "species_order": list(SPECIES_ORDER),
            "species_counts": [grouped_symbols.count(symbol) for symbol in SPECIES_ORDER],
            "original_atom_order": list(symbols),
            "poscar_to_original_index": poscar_to_original,
            "original_to_poscar_index": original_to_poscar,
            "cell_policy": f"span-plus-net-gap-{cell_shape}",
            "cell_shape": cell_shape,
            "net_gap_A": float(net_gap_A),
            "source_span_A": source_spans.tolist(),
            "actual_axis_gap_A": actual_gaps.tolist(),
            "periodic_geometry_sha256": periodic_geometry_sha256(
                staged.positions, staged.numbers, staged.cell.array, staged.pbc
            ),
            "num_atoms": len(staged),
            "kmesh": [1, 1, 1],
            "kpoint_scheme": "Gamma",
            "kpoint_shift": [0, 0, 0],
            "ismear": 0,
            "sigma_eV": 0.10,
            "encut_eV": 400.0,
            "ediff_eV": 1.0e-6,
            "lreal": False,
            "role": role,
            "primary_split": primary_split,
            "force_label_available": False,
            "stress_label_available": False,
            "potcar": combined_potcar,
            "individual_potcar_sha256": individual_potcar_hashes,
            "input_sha256": input_hashes,
            "source_commit": source_commit,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "RUN.json").write_text(json.dumps(metadata, indent=2) + "\n")
        os.replace(part, output)
        return metadata
    except Exception:
        if part.exists():
            shutil.rmtree(part)
        raise


def _audit_semantic_for_source(
    audit_path: Path, *, system: str, source_xyz: Path
) -> str:
    audit_module = _load_helper("audit_md22_source_v2.py", "audit_md22_source_v2")
    payload = json.loads(audit_path.read_text())
    semantic = audit_module.verify_semantic_sha256(payload)
    try:
        expected = payload["systems"][system]["xyz_audit"]["xyz_sha256"]
    except KeyError as exc:
        raise ValueError(f"source audit does not contain system {system}") from exc
    actual = sha256_file(source_xyz)
    if actual != expected:
        raise ValueError(f"source XYZ SHA256 differs from audited {system} source")
    return semantic


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-xyz", required=True, type=Path)
    parser.add_argument("--source-audit", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--system", required=True, choices=("AT-AT", "AT-AT-CG-CG"))
    parser.add_argument("--frame-index", required=True, type=int)
    parser.add_argument("--potcar-root", required=True, type=Path)
    parser.add_argument("--net-gap-A", required=True, type=float)
    parser.add_argument(
        "--cell-shape", choices=("orthorhombic", "cubic"), default="orthorhombic"
    )
    parser.add_argument(
        "--role", choices=("numerical_gate_only", "production_label"), required=True
    )
    parser.add_argument("--primary-split", choices=("train", "validation", "test"))
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    semantic = _audit_semantic_for_source(
        args.source_audit.resolve(),
        system=args.system,
        source_xyz=args.source_xyz.resolve(),
    )
    metadata = prepare_md22_run(
        args.source_xyz,
        args.output_root,
        system=args.system,
        frame_index=args.frame_index,
        potcar_root=args.potcar_root,
        net_gap_A=args.net_gap_A,
        cell_shape=args.cell_shape,
        role=args.role,
        primary_split=args.primary_split,
        source_commit=args.source_commit,
        source_audit_semantic_sha256=semantic,
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "name",
                    "source_system",
                    "source_frame_index",
                    "formal_charge",
                    "expected_valence_electrons",
                    "periodic_geometry_sha256",
                    "net_gap_A",
                    "cell_shape",
                    "role",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
