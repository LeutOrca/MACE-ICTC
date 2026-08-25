#!/usr/bin/env python3
"""Prepare hash-linked PBE/PBE+MBD@rsSCS calculations for Graphene."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ase.io import read

from mace_ictc.dispersion_delta import periodic_geometry_sha256


METHOD_TAGS = {"IVDW", "VDW_SR", "LSCSGRAD", "LVDWEXPANSION", "ITIM"}
EXPECTED_VASP_VERSION = "6.4.1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tag_map(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip().upper()] = " ".join(value.strip().split())
    return result


def _set_tag(text: str, key: str, value: str) -> str:
    pattern = rf"(?mi)^\s*{re.escape(key)}\s*=.*$"
    replacement = f"{key} = {value}"
    if re.search(pattern, text):
        return re.sub(pattern, replacement, text)
    return text.rstrip() + "\n" + replacement + "\n"


def build_method_incar(source: str, method: str) -> str:
    if method not in {"pbe", "mbd-rsscs"}:
        raise ValueError(f"unsupported VASP pair method {method!r}")
    tags = _tag_map(source)
    if tags.get("PREC", "").lower() != "accurate":
        raise ValueError("MBD@rsSCS requires PREC=Accurate")
    if tags.get("ADDGRID", "").upper() in {".TRUE.", "TRUE", "T"}:
        raise ValueError("VASP MBD@rsSCS is incompatible with ADDGRID=.TRUE.")
    result = source
    for key, value in (
        ("NSW", "0"),
        ("IBRION", "-1"),
        ("LWAVE", ".FALSE."),
        ("LCHARG", ".FALSE."),
        ("IVDW", "0" if method == "pbe" else "202"),
    ):
        result = _set_tag(result, key, value)
    if method == "mbd-rsscs":
        for key, value in (
            ("VDW_SR", "0.83"),
            ("LSCSGRAD", ".TRUE."),
            ("LVDWEXPANSION", ".TRUE."),
            ("ITIM", "-1"),
        ):
            result = _set_tag(result, key, value)
    else:
        result = "\n".join(
            line
            for line in result.splitlines()
            if not (
                "=" in line
                and line.split("=", 1)[0].strip().upper() in METHOD_TAGS - {"IVDW"}
            )
        ) + "\n"
    return result


def canonical_common_incar(text: str) -> str:
    tags = _tag_map(text)
    common = {key: value for key, value in tags.items() if key not in METHOD_TAGS}
    return json.dumps(common, sort_keys=True, separators=(",", ":"))


def gamma_kpoints(mesh: int) -> str:
    if mesh <= 0:
        raise ValueError("k-point mesh must be positive")
    return f"Graphene Gamma-centered {mesh}x{mesh}x1\n0\nGamma\n{mesh} {mesh} 1\n0 0 0\n"


def parse_fft_grid(value: str | None) -> tuple[int, int, int] | None:
    if value is None:
        return None
    fields = tuple(int(field.strip()) for field in value.split(","))
    if len(fields) != 3 or any(field <= 0 for field in fields):
        raise argparse.ArgumentTypeError("FFT grid must be NGXF,NGYF,NGZF with positive integers")
    return fields


def apply_explicit_fft_grid(incar: str, grid: tuple[int, int, int] | None) -> str:
    if grid is None:
        return incar
    result = incar
    for name, value in zip(("NGXF", "NGYF", "NGZF"), grid):
        result = _set_tag(result, name, str(value))
    return result


def apply_common_numeric_overrides(
    incar: str,
    *,
    ediff: float | None,
    lreal: str | None,
) -> str:
    result = incar
    if ediff is not None:
        if not math.isfinite(ediff) or ediff <= 0.0:
            raise ValueError("EDIFF override must be finite and positive")
        result = _set_tag(result, "EDIFF", f"{ediff:.12g}")
    if lreal is not None:
        values = {"auto": "Auto", "false": ".FALSE."}
        if lreal not in values:
            raise ValueError(f"unsupported LREAL override {lreal!r}")
        result = _set_tag(result, "LREAL", values[lreal])
    return result


def canonical_kpoints(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 5 or lines[1] != "0" or lines[2].lower() != "gamma":
        raise ValueError("expected an automatic Gamma-centered KPOINTS file")
    grid = [int(value) for value in lines[3].split()]
    shift = [float(value) for value in lines[4].split()]
    if len(grid) != 3 or len(shift) != 3:
        raise ValueError("invalid KPOINTS grid or shift")
    return json.dumps(
        {"mode": "Gamma", "grid": grid, "shift": shift},
        sort_keys=True,
        separators=(",", ":"),
    )


def _settings_hash(common_incar: str, kpoints: str, potcar_hash: str) -> str:
    payload = {
        "schema": "mace-ictc-graphene-mbd-settings-v1",
        "common_incar": common_incar,
        "kpoints": canonical_kpoints(kpoints),
        "potcar_sha256": potcar_hash,
        "expected_vasp_version": EXPECTED_VASP_VERSION,
        "boundary_condition": "periodic-3d",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _method_hash(incar: str, poscar_hash: str, kpoints_hash: str, potcar_hash: str) -> str:
    payload = {
        "incar": incar,
        "poscar_sha256": poscar_hash,
        "kpoints_sha256": kpoints_hash,
        "potcar_sha256": potcar_hash,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _source_names(root: Path) -> list[str]:
    manifest = json.loads((root / "full_manifest.json").read_text())
    names = [str(record["name"]) for record in manifest]
    if len(names) != 110 or len(names) != len(set(names)):
        raise ValueError("expected 110 unique Graphene structures in full_manifest.json")
    return names


def _reuse_eligible(
    source_result: Path,
    *,
    mesh: int,
    expected_name: str,
    expected_geometry_hash: str,
    expected_settings_hash: str,
    expected_input_sha256: dict[str, str],
) -> tuple[bool, str]:
    if mesh != 1:
        return False, "existing PBE result is Gamma-only"
    if not source_result.is_file():
        return False, "existing PBE result is missing"
    payload = json.loads(source_result.read_text())
    if not bool(payload.get("valid")):
        return False, "existing PBE result is not valid"
    recorded_inputs = payload.get("input_sha256")
    if not isinstance(recorded_inputs, dict):
        return False, "existing PBE result lacks immutable input hashes"
    checks = {
        "name": str(payload.get("name", "")) == expected_name,
        "geometry": str(payload.get("periodic_geometry_sha256", ""))
        == expected_geometry_hash,
        "settings": str(payload.get("common_settings_sha256", ""))
        == expected_settings_hash,
        "inputs": all(
            str(recorded_inputs.get(filename, "")) == digest
            for filename, digest in expected_input_sha256.items()
        ),
        "vasp_version": str(payload.get("vasp_version", "")) == EXPECTED_VASP_VERSION,
        "ivdw": payload.get("ivdw") == 0,
    }
    if all(checks.values()):
        return True, "immutable geometry, inputs, VASP version, and common settings match"
    failed = ",".join(name for name, passed in checks.items() if not passed)
    return False, f"strict provenance mismatch: {failed}"


def prepare_pairs(
    source_root: Path,
    output_root: Path,
    *,
    scope: str,
    smoke_name: str,
    smoke_mesh: int,
    convergence_meshes: tuple[int, ...],
    production_mesh: int | None,
    fft_grid: tuple[int, int, int] | None,
    ediff: float | None = None,
    lreal: str | None = None,
) -> dict:
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    names = _source_names(source_root)
    if smoke_name not in names:
        raise ValueError(f"unknown smoke structure {smoke_name!r}")
    if scope == "smoke":
        cases = [(smoke_name, smoke_mesh)]
    elif scope == "convergence":
        cases = [(smoke_name, mesh) for mesh in convergence_meshes]
    elif scope == "full":
        if production_mesh is None or production_mesh <= 0:
            raise ValueError("full preparation requires a positive --production-mesh")
        if fft_grid is None:
            raise ValueError(
                "full preparation requires an explicit converged --fft-grid"
            )
        cases = [(name, production_mesh) for name in names]
    else:
        raise ValueError(f"unsupported preparation scope {scope!r}")

    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    tasks = []
    for pair_index, (name, mesh) in enumerate(cases, start=1):
        source_run = source_root / "pbe-only" / "runs" / name
        source_result = source_root / "pbe-only" / "results" / f"{name}.json"
        required = [source_run / filename for filename in ("INCAR", "POSCAR", "POTCAR")]
        if not all(path.is_file() for path in required):
            raise FileNotFoundError(f"incomplete existing PBE input for {name}")
        source_incar = apply_common_numeric_overrides(
            apply_explicit_fft_grid((source_run / "INCAR").read_text(), fft_grid),
            ediff=ediff,
            lreal=lreal,
        )
        pbe_incar = build_method_incar(source_incar, "pbe")
        mbd_incar = build_method_incar(source_incar, "mbd-rsscs")
        kpoints = gamma_kpoints(mesh)
        pair_dir = output_root / "runs" / name / f"k{mesh:02d}"
        method_payloads = {}
        for method, incar in (("pbe", pbe_incar), ("mbd-rsscs", mbd_incar)):
            run_dir = pair_dir / method
            run_dir.mkdir(parents=True, exist_ok=False)
            shutil.copy2(source_run / "POSCAR", run_dir / "POSCAR")
            shutil.copy2(source_run / "POTCAR", run_dir / "POTCAR")
            (run_dir / "KPOINTS").write_text(kpoints)
            (run_dir / "INCAR").write_text(incar)
            hashes = {
                filename: sha256(run_dir / filename)
                for filename in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
            }
            method_payloads[method] = {
                "run_dir": str(run_dir),
                "input_sha256": hashes,
                "method_settings_sha256": _method_hash(
                    incar,
                    hashes["POSCAR"],
                    hashes["KPOINTS"],
                    hashes["POTCAR"],
                ),
            }
        atoms = read(pair_dir / "pbe" / "POSCAR")
        geometry_hash = periodic_geometry_sha256(
            atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
        )
        settings_hash = _settings_hash(
            canonical_common_incar(pbe_incar),
            kpoints,
            method_payloads["pbe"]["input_sha256"]["POTCAR"],
        )
        reuse, reason = _reuse_eligible(
            source_result,
            mesh=mesh,
            expected_name=name,
            expected_geometry_hash=geometry_hash,
            expected_settings_hash=settings_hash,
            expected_input_sha256=method_payloads["pbe"]["input_sha256"],
        )
        record = {
            "schema": "mace-ictc-vasp-mbd-rsscs-pair-v1",
            "pair_index": pair_index,
            "name": name,
            "kmesh": [mesh, mesh, 1],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "base_method": "PBE",
            "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
            "reference_backend": "VASP k-space MBD@rsSCS",
            "expected_vasp_version": EXPECTED_VASP_VERSION,
            "boundary_condition": "periodic-3d",
            "periodic_geometry_sha256": geometry_hash,
            "common_settings_sha256": settings_hash,
            "requested_fft_grid": list(fft_grid) if fft_grid is not None else None,
            "common_numeric_overrides": {"ediff": ediff, "lreal": lreal},
            "existing_pbe_result": str(source_result),
            "existing_pbe_result_sha256": sha256(source_result) if source_result.is_file() else None,
            "existing_pbe_reuse_eligible": reuse,
            "existing_pbe_reuse_reason": reason,
            "potcar_dataset_version_52_or_later": "must-be-confirmed-by-smoke",
            "methods": method_payloads,
        }
        for method in method_payloads:
            (Path(method_payloads[method]["run_dir"]) / "PAIR.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
        records.append(record)
        if not reuse:
            tasks.append({"task_index": len(tasks) + 1, "name": name, "mesh": mesh, "method": "pbe", "run_dir": method_payloads["pbe"]["run_dir"]})
        tasks.append({"task_index": len(tasks) + 1, "name": name, "mesh": mesh, "method": "mbd-rsscs", "run_dir": method_payloads["mbd-rsscs"]["run_dir"]})

    manifest = {
        "schema": "mace-ictc-vasp-mbd-rsscs-preparation-v1",
        "scope": scope,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "official_requirements": {
            "IVDW": 202,
            "PREC": "Accurate",
            "VDW_SR": 0.83,
            "LSCSGRAD": True,
            "ADDGRID": False,
            "kpoint_convergence_required": True,
            "dense_fft_grid_required": True,
        },
        "requested_fft_grid": list(fft_grid) if fft_grid is not None else None,
        "common_numeric_overrides": {"ediff": ediff, "lreal": lreal},
        "pairs": records,
        "tasks": tasks,
    }
    (output_root / "pair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_root / "task_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task_index", "name", "mesh", "method", "run_dir"])
        writer.writeheader()
        writer.writerows(tasks)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scope", choices=["smoke", "convergence", "full"], default="smoke")
    parser.add_argument("--smoke-name", default="src00_sep04.5")
    parser.add_argument("--smoke-mesh", type=int, default=1)
    parser.add_argument("--convergence-meshes", default="1,2,3,4")
    parser.add_argument("--production-mesh", type=int)
    parser.add_argument(
        "--fft-grid",
        type=parse_fft_grid,
        help="explicit converged fine FFT grid as NGXF,NGYF,NGZF; required for --scope full",
    )
    parser.add_argument("--ediff", type=float)
    parser.add_argument("--lreal", choices=("auto", "false"))
    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    meshes = tuple(int(value) for value in args.convergence_meshes.split(","))
    manifest = prepare_pairs(
        args.source_root.resolve(),
        args.output_root.resolve(),
        scope=args.scope,
        smoke_name=args.smoke_name,
        smoke_mesh=args.smoke_mesh,
        convergence_meshes=meshes,
        production_mesh=args.production_mesh,
        fft_grid=args.fft_grid,
        ediff=args.ediff,
        lreal=args.lreal,
    )
    print(json.dumps({
        "output_root": manifest["output_root"],
        "scope": manifest["scope"],
        "pairs": len(manifest["pairs"]),
        "tasks": len(manifest["tasks"]),
        "reused_pbe_results": sum(
            pair["existing_pbe_reuse_eligible"] for pair in manifest["pairs"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
