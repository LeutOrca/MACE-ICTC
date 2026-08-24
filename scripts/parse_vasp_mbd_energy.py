#!/usr/bin/env python3
"""Parse one immutable VASP MBD energy-component calculation.

This contract intentionally contains no force or stress labels.  Scientific
parity to an earlier calculation is reported separately from artifact validity
so a completed VASP run is not represented as a scheduler failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from ase.io import read

from mace_ictc.dispersion_delta import periodic_geometry_sha256


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
_INPUT_SCHEMA_V1 = "mace-ictc-vasp-mbd-energy-input-v1"
_INPUT_SCHEMA_V2 = "mace-ictc-vasp-mbd-energy-input-v2"
_MD22_CONTRACTS = {
    "AT-AT": {
        "species_order": ["H", "C", "N", "O"],
        "species_counts": [22, 20, 14, 4],
        "expected_valence_electrons": 196,
    },
    "AT-AT-CG-CG": {
        "species_order": ["H", "C", "N", "O"],
        "species_counts": [42, 38, 30, 8],
        "expected_valence_electrons": 392,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _last_match(pattern: str, text: str, *, flags: int = 0) -> str | None:
    values = re.findall(pattern, text, flags)
    return values[-1] if values else None


def _parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().strip(".").upper()
    if normalized in {"T", "TRUE"}:
        return True
    if normalized in {"F", "FALSE"}:
        return False
    return None


def parse_vasp_energy_text(outcar_text: str, oszicar_text: str) -> dict:
    version = re.search(r"vasp\.([0-9.]+)", outcar_text)
    ivdw = _last_match(r"(?mi)^\s*IVDW\s*=\s*(-?\d+)", outcar_text)
    vdw_sr = _last_match(
        rf"(?mi)^\s*VDW_SR\s*=\s*({_NUMBER})", outcar_text
    )
    lscsgrad = _last_match(
        r"(?mi)^\s*LSCSGRAD\s*=\s*(\.?[A-Za-z]+\.?)", outcar_text
    )
    energies = re.findall(
        rf"free\s+energy\s+TOTEN\s*=\s*({_NUMBER})", outcar_text
    )
    edisp_values = re.findall(
        rf"(?mi)^\s*Edisp\(N=inf\):\s*({_NUMBER})\s*$", outcar_text
    )
    if not edisp_values:
        edisp_values = re.findall(
            rf"(?mi)^\s*Edisp \(eV\)\s*=?\s*({_NUMBER})\s*$", outcar_text
        )
    fft_values = re.findall(
        r"dimension x,y,z NGXF=\s*(\d+) NGYF=\s*(\d+) NGZF=\s*(\d+)",
        outcar_text,
    )
    de_values = re.findall(
        rf"(?mi)^\s*(?:DAV|RMM|CG|DIA)\s*:\s*\d+\s+{_NUMBER}\s+({_NUMBER})",
        oszicar_text,
    )
    nelect = _last_match(rf"(?mi)^\s*NELECT\s*=\s*({_NUMBER})", outcar_text)
    nions = _last_match(r"\bNIONS\s*=\s*(\d+)", outcar_text)
    zval_line = _last_match(r"(?mi)^\s*ZVAL\s*=\s*([^\n]+)", outcar_text)
    zval = (
        [float(value) for value in re.findall(_NUMBER, zval_line)]
        if zval_line is not None
        else None
    )
    title_symbols = re.findall(
        r"(?mi)^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)", outcar_text
    )
    potcar_symbols = re.findall(
        r"(?mi)^\s*POTCAR:\s*PAW_PBE\s+(\S+)", outcar_text
    )
    if title_symbols:
        outcar_species = title_symbols
    else:
        outcar_species = list(dict.fromkeys(potcar_symbols))
    if not version or not energies:
        raise ValueError("VASP version or total energy is missing")
    return {
        "vasp_version": version.group(1),
        "ivdw": int(ivdw) if ivdw is not None else None,
        "vdw_sr": float(vdw_sr) if vdw_sr is not None else None,
        "lscsgrad": _parse_bool(lscsgrad),
        "total_energy_eV": float(energies[-1]),
        "mbd_energy_eV": float(edisp_values[-1]) if edisp_values else None,
        "last_dE_eV": float(de_values[-1]) if de_values else None,
        "ediff_reached": "aborting loop because EDIFF is reached" in outcar_text,
        "run_complete": "General timing and accounting informations" in outcar_text,
        "fft_grid": [int(value) for value in fft_values[-1]] if fft_values else None,
        "pd_failure_signature": "d_lr(pp)<=0" in outcar_text,
        "nelect": float(nelect) if nelect is not None else None,
        "nions": int(nions) if nions is not None else None,
        "zval": zval,
        "potcar_symbols": outcar_species,
    }


def _parse_incar(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip().upper()] = value.strip()
    return values


def parse_kpoints(path: Path) -> dict:
    lines = [line.strip() for line in path.read_text().splitlines()]
    if len(lines) < 5 or lines[1] != "0":
        raise ValueError("KPOINTS must use an automatic mesh")
    scheme = lines[2]
    if scheme.lower() != "gamma":
        raise ValueError("KPOINTS must use a Gamma-centered mesh")
    try:
        mesh = [int(value) for value in lines[3].split()]
        shift = [int(value) for value in lines[4].split()]
    except ValueError as error:
        raise ValueError("KPOINTS mesh or shift is not integral") from error
    if len(mesh) != 3 or any(value <= 0 for value in mesh):
        raise ValueError("KPOINTS mesh must contain three positive integers")
    if len(shift) != 3 or shift != [0, 0, 0]:
        raise ValueError("KPOINTS shift must be explicitly zero")
    return {"scheme": "Gamma", "mesh": mesh, "shift": shift}


def _audit_inputs(run_dir: Path, metadata: dict) -> dict[str, str]:
    actual = {}
    for filename, expected in metadata["input_sha256"].items():
        path = run_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"required input is missing: {path}")
        actual[filename] = sha256(path)
        if actual[filename] != expected:
            raise ValueError(
                f"{filename} changed after staging: {actual[filename]} != {expected}"
            )
    return actual


def _parse_potcar_metadata(path: Path) -> dict:
    text = path.read_text(encoding="latin-1")
    symbols = re.findall(r"(?mi)^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)", text)
    zval = [float(value) for value in re.findall(rf"\bZVAL\s*=\s*({_NUMBER})", text)]
    if not symbols or len(zval) != len(symbols):
        raise ValueError("POTCAR TITEL/ZVAL metadata is incomplete")
    return {"symbols": symbols, "zval": zval}


def _validate_md22_v2_inputs(
    run_dir: Path,
    metadata: dict,
    incar: dict[str, str],
    atoms,
    parsed: dict,
) -> dict:
    if "NELECT" in incar:
        raise ValueError("MD22 v2 INCAR must not override NELECT")
    if "ADDGRID" in incar:
        raise ValueError("MD22 v2 INCAR must not set ADDGRID")
    if metadata.get("force_label_available") is not False:
        raise ValueError("MD22 v2 input must explicitly disable force labels")
    if metadata.get("stress_label_available") is not False:
        raise ValueError("MD22 v2 input must explicitly disable stress labels")

    system = metadata.get("source_system")
    if system not in _MD22_CONTRACTS:
        raise ValueError(f"unsupported MD22 source system: {system!r}")
    frozen = _MD22_CONTRACTS[system]
    for key in ("species_order", "species_counts", "expected_valence_electrons"):
        if metadata.get(key) != frozen[key]:
            raise ValueError(f"MD22 v2 {key} differs from frozen {system} contract")
    if metadata.get("formal_charge") != 0:
        raise ValueError("MD22 first-batch formal charge must be neutral")
    if metadata.get("incar_nelect_override") is not False:
        raise ValueError("MD22 v2 metadata must forbid an INCAR NELECT override")

    chemical_symbols = atoms.get_chemical_symbols()
    actual_species_order = list(dict.fromkeys(chemical_symbols))
    actual_species_counts = [chemical_symbols.count(symbol) for symbol in actual_species_order]
    if actual_species_order != frozen["species_order"]:
        raise ValueError(
            f"POSCAR species order {actual_species_order} != {frozen['species_order']}"
        )
    if actual_species_counts != frozen["species_counts"]:
        raise ValueError("POSCAR species counts differ from frozen MD22 contract")

    potcar = _parse_potcar_metadata(run_dir / "POTCAR")
    if potcar["symbols"] != frozen["species_order"]:
        raise ValueError(
            f"POTCAR species order {potcar['symbols']} != {frozen['species_order']}"
        )
    if parsed["potcar_symbols"] != frozen["species_order"]:
        raise ValueError(
            "OUTCAR POTCAR species order does not match the frozen input contract"
        )

    count = len(atoms)
    poscar_to_original = metadata.get("poscar_to_original_index")
    original_to_poscar = metadata.get("original_to_poscar_index")
    original_symbols = metadata.get("original_atom_order")
    expected_permutation = list(range(count))
    if not (
        isinstance(poscar_to_original, list)
        and isinstance(original_to_poscar, list)
        and isinstance(original_symbols, list)
        and sorted(poscar_to_original) == expected_permutation
        and sorted(original_to_poscar) == expected_permutation
        and len(original_symbols) == count
    ):
        raise ValueError("MD22 v2 atom permutation metadata is not bijective")
    for poscar_index, original_index in enumerate(poscar_to_original):
        if original_to_poscar[original_index] != poscar_index:
            raise ValueError("MD22 v2 atom permutation maps are not inverses")
        if original_symbols[original_index] != chemical_symbols[poscar_index]:
            raise ValueError("POSCAR atom permutation differs from RUN.json")

    expected_electrons = float(frozen["expected_valence_electrons"])
    electron_sum = sum(
        count_value * zval
        for count_value, zval in zip(frozen["species_counts"], potcar["zval"])
    )
    electron_contract_valid = bool(
        math.isclose(electron_sum, expected_electrons, abs_tol=1.0e-12)
        and parsed["nelect"] is not None
        and math.isclose(parsed["nelect"], expected_electrons, abs_tol=1.0e-8)
        and parsed["nions"] == count
        and parsed["zval"] is not None
        and len(parsed["zval"]) == len(potcar["zval"])
        and all(
            math.isclose(actual, expected, abs_tol=1.0e-12)
            for actual, expected in zip(parsed["zval"], potcar["zval"])
        )
    )
    return {
        "source_system": system,
        "source_frame_index": metadata.get("source_frame_index"),
        "formal_charge": metadata["formal_charge"],
        "expected_valence_electrons": int(expected_electrons),
        "outcar_nelect": parsed["nelect"],
        "outcar_nions": parsed["nions"],
        "outcar_zval": parsed["zval"],
        "electron_contract_valid": electron_contract_valid,
        "species_contract_valid": True,
    }


def reference_parity(
    reference: float | None,
    mbd_energy: float,
    num_atoms: int,
    tolerance: float,
) -> dict:
    if reference is None:
        return {
            "available": False,
            "delta_eV": None,
            "abs_delta_eV_per_atom": None,
            "pass": None,
        }
    delta = float(mbd_energy - float(reference))
    delta_per_atom = abs(delta) / num_atoms
    return {
        "available": True,
        "delta_eV": delta,
        "abs_delta_eV_per_atom": delta_per_atom,
        "pass": delta_per_atom <= tolerance,
    }


def parse_energy_label(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    metadata_path = run_dir / "RUN.json"
    outcar = run_dir / "OUTCAR"
    oszicar = run_dir / "OSZICAR"
    if not metadata_path.is_file() or not outcar.is_file() or not oszicar.is_file():
        raise FileNotFoundError(f"RUN.json, OUTCAR, or OSZICAR missing in {run_dir}")
    metadata = json.loads(metadata_path.read_text())
    input_schema = metadata.get("schema")
    if input_schema not in {_INPUT_SCHEMA_V1, _INPUT_SCHEMA_V2}:
        raise ValueError("unsupported energy-label input schema")
    input_sha256 = _audit_inputs(run_dir, metadata)
    parsed = parse_vasp_energy_text(
        outcar.read_text(errors="replace"), oszicar.read_text(errors="replace")
    )
    incar = _parse_incar(run_dir / "INCAR")
    kpoints = parse_kpoints(run_dir / "KPOINTS")
    try:
        ismear = int(incar["ISMEAR"])
        sigma_eV = float(incar["SIGMA"])
        encut_eV = float(incar["ENCUT"])
    except (KeyError, ValueError) as error:
        raise ValueError("INCAR must contain numeric ENCUT, ISMEAR, and SIGMA") from error
    atoms = read(run_dir / "POSCAR")
    geometry_hash = periodic_geometry_sha256(
        atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
    )
    if geometry_hash != metadata["periodic_geometry_sha256"]:
        raise ValueError("periodic geometry hash no longer matches RUN.json")
    if len(atoms) != int(metadata["num_atoms"]):
        raise ValueError("POSCAR atom count no longer matches RUN.json")

    v2_contract = {
        "source_system": None,
        "source_frame_index": None,
        "formal_charge": None,
        "expected_valence_electrons": None,
        "outcar_nelect": parsed["nelect"],
        "outcar_nions": parsed["nions"],
        "outcar_zval": parsed["zval"],
        "electron_contract_valid": None,
        "species_contract_valid": None,
    }
    if input_schema == _INPUT_SCHEMA_V2:
        v2_contract = _validate_md22_v2_inputs(
            run_dir, metadata, incar, atoms, parsed
        )

    ediff = float(incar.get("EDIFF", "1e-5"))
    lreal = _parse_bool(incar.get("LREAL"))
    electronic_converged = bool(
        parsed["ediff_reached"]
        and parsed["last_dE_eV"] is not None
        and abs(float(parsed["last_dE_eV"])) <= ediff
    )
    settings_valid = bool(
        incar.get("IVDW") == "202"
        and _parse_bool(incar.get("LSCSGRAD")) is False
        and incar.get("NSW") == "0"
        and incar.get("IBRION") == "-1"
        and math.isclose(float(incar.get("VDW_SR", "nan")), 0.83, abs_tol=1.0e-12)
        and kpoints["mesh"] == list(metadata["kmesh"])
        and (
            "ismear" not in metadata
            or ismear == int(metadata["ismear"])
        )
        and (
            "sigma_eV" not in metadata
            or math.isclose(
                sigma_eV,
                float(metadata["sigma_eV"]),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        )
        and (
            "encut_eV" not in metadata
            or math.isclose(
                encut_eV,
                float(metadata["encut_eV"]),
                rel_tol=0.0,
                abs_tol=1.0e-9,
            )
        )
        and (
            "ediff_eV" not in metadata
            or math.isclose(
                ediff,
                float(metadata["ediff_eV"]),
                rel_tol=0.0,
                abs_tol=1.0e-15,
            )
        )
        and ("lreal" not in metadata or lreal is metadata["lreal"])
        and (
            input_schema != _INPUT_SCHEMA_V2
            or (
                incar.get("PREC", "").strip().lower() == "accurate"
                and _parse_bool(incar.get("LVDWEXPANSION")) is True
                and incar.get("ITIM") == "-1"
                and "NELECT" not in incar
                and "ADDGRID" not in incar
                and kpoints["mesh"] == [1, 1, 1]
                and kpoints["shift"] == [0, 0, 0]
            )
        )
    )
    energies_finite = bool(
        math.isfinite(parsed["total_energy_eV"])
        and parsed["mbd_energy_eV"] is not None
        and math.isfinite(parsed["mbd_energy_eV"])
    )
    valid = bool(
        parsed["vasp_version"] == metadata["expected_vasp_version"]
        and parsed["ivdw"] == 202
        and parsed["lscsgrad"] is False
        and parsed["vdw_sr"] is not None
        and math.isclose(parsed["vdw_sr"], 0.83, abs_tol=1.0e-12)
        and parsed["fft_grid"] is not None
        and parsed["run_complete"]
        and electronic_converged
        and energies_finite
        and not parsed["pd_failure_signature"]
        and settings_valid
        and (
            input_schema != _INPUT_SCHEMA_V2
            or (
                v2_contract["electron_contract_valid"] is True
                and v2_contract["species_contract_valid"] is True
            )
        )
    )

    num_atoms = len(atoms)
    reference = metadata.get("reference_mbd_energy_eV")
    tolerance = float(metadata.get("parity_tolerance_eV_per_atom", 1.0e-5))
    parity = reference_parity(
        reference,
        float(parsed["mbd_energy_eV"]),
        num_atoms,
        tolerance,
    )
    return {
        "schema": (
            "mace-ictc-vasp-mbd-energy-label-v2"
            if input_schema == _INPUT_SCHEMA_V2
            else "mace-ictc-vasp-mbd-energy-label-v1"
        ),
        "input_schema": input_schema,
        "parsed_utc": datetime.now(timezone.utc).isoformat(),
        "valid": valid,
        "name": metadata["name"],
        "label_kind": metadata["label_kind"],
        "reference_method": metadata["reference_method"],
        "reference_backend": metadata["reference_backend"],
        "boundary_condition": metadata["boundary_condition"],
        "periodic_geometry_sha256": geometry_hash,
        "num_atoms": num_atoms,
        "atomic_numbers": atoms.numbers.tolist(),
        "positions_A": atoms.positions.tolist(),
        "cell_A": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
        "kmesh": kpoints["mesh"],
        "kpoint_scheme": kpoints["scheme"],
        "kpoint_shift": kpoints["shift"],
        "ismear": ismear,
        "sigma_eV": sigma_eV,
        "encut_eV": encut_eV,
        "ediff_eV": ediff,
        "lreal": lreal,
        "input_sha256": input_sha256,
        "run_manifest_sha256": sha256(metadata_path),
        "outcar_sha256": sha256(outcar),
        "oszicar_sha256": sha256(oszicar),
        "vasp_version": parsed["vasp_version"],
        "ivdw": parsed["ivdw"],
        "vdw_sr": parsed["vdw_sr"],
        "lscsgrad": parsed["lscsgrad"],
        "fft_grid": parsed["fft_grid"],
        "electronic_converged": electronic_converged,
        "ediff_reached": parsed["ediff_reached"],
        "run_complete": parsed["run_complete"],
        "pd_guard_triggered": int(parsed["pd_failure_signature"]),
        "total_energy_eV": parsed["total_energy_eV"],
        "mbd_energy_eV": parsed["mbd_energy_eV"],
        "mbd_energy_eV_per_atom": parsed["mbd_energy_eV"] / num_atoms,
        "force_label_available": False,
        "stress_label_available": False,
        "reference_mbd_energy_eV": reference,
        "reference_parity_available": parity["available"],
        "reference_parity_delta_eV": parity["delta_eV"],
        "reference_parity_abs_delta_eV_per_atom": parity["abs_delta_eV_per_atom"],
        "reference_parity_tolerance_eV_per_atom": tolerance,
        "reference_parity_pass": parity["pass"],
        **v2_contract,
    }


def artifact_exit_code(payload: dict) -> int:
    return 0 if payload.get("valid") is True else 2


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite MBD energy label: {args.output}")
    payload = parse_energy_label(args.run_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in (
        "name",
        "valid",
        "mbd_energy_eV",
        "mbd_energy_eV_per_atom",
        "reference_parity_abs_delta_eV_per_atom",
        "reference_parity_pass",
        "fft_grid",
    )}, indent=2))
    raise SystemExit(artifact_exit_code(payload))


if __name__ == "__main__":
    main()
