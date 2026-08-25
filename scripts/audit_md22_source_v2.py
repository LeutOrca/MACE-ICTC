#!/usr/bin/env python3
"""Build the authoritative v2 source and neutral-charge audit for MD22 MBD labels."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from zipfile import ZipFile


def _load_data_helpers():
    helper_path = Path(__file__).with_name("md22_mbd_data.py")
    spec = importlib.util.spec_from_file_location("md22_mbd_data", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load MD22 helpers from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DATA = _load_data_helpers()
audit_extended_xyz = _DATA.audit_extended_xyz
sha256_file = _DATA.sha256_file
validate_charge_contract = _DATA.validate_charge_contract


SOURCE_CONTRACTS = {
    "AT-AT": {
        "xyz_name": "md22_AT-AT.xyz",
        "zip_name": "md22_AT-AT.zip",
        "num_atoms": 60,
        "num_frames": 20_001,
        "xyz_sha256": "8f2fceb5e35480af4d140216d7be1f4ebfdb6b7620969b6444ac3bc443a4b4fb",
        "zip_sha256": "3b5fa28f2d22cd909811757ec9d2002f3b24d77c8a33da5dff24564cecd52ee6",
    },
    "AT-AT-CG-CG": {
        "xyz_name": "md22_AT-AT-CG-CG.xyz",
        "zip_name": "md22_AT-AT-CG-CG.zip",
        "num_atoms": 118,
        "num_frames": 10_153,
        "xyz_sha256": "73881ca8f1f597f0f728bc2ec9dc59041fa7a7e81c4deb1c5eca950a9eb00d82",
        "zip_sha256": "557bfbd8ca4b74215d777ca9d7011159b68e9667f924ee31007b2a4a99ff487b",
    },
}


def semantic_sha256(payload: dict) -> str:
    """Hash an audit document while excluding its self-referential digest."""

    semantic_payload = dict(payload)
    semantic_payload.pop("semantic_sha256", None)
    encoded = json.dumps(
        semantic_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_semantic_sha256(payload: dict) -> str:
    expected = payload.get("semantic_sha256")
    if not isinstance(expected, str):
        raise ValueError("source audit is missing semantic_sha256")
    actual = semantic_sha256(payload)
    if actual != expected:
        raise ValueError(f"semantic SHA256 mismatch: {actual} != {expected}")
    return actual


def _stream_sha256(handle, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    while chunk := handle.read(chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


def audit_zip_archive(
    archive_path: str | Path,
    data_member_name: str,
    extracted_path: str | Path,
) -> dict:
    """Verify every member CRC and bind an extracted XYZ to its ZIP member."""

    archive = Path(archive_path)
    extracted = Path(extracted_path)
    with ZipFile(archive) as handle:
        bad_member = handle.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC failed for member {bad_member!r}")
        members = [
            {
                "filename": info.filename,
                "uncompressed_size_bytes": info.file_size,
                "compressed_size_bytes": info.compress_size,
                "crc32": f"{info.CRC:08x}",
            }
            for info in handle.infolist()
        ]
        try:
            data_info = handle.getinfo(data_member_name)
        except KeyError as exc:
            raise ValueError(
                f"ZIP does not contain expected data member {data_member_name!r}"
            ) from exc
        with handle.open(data_info, "r") as data_handle:
            member_sha256 = _stream_sha256(data_handle)

    extracted_sha256 = sha256_file(extracted)
    if data_info.file_size != extracted.stat().st_size or member_sha256 != extracted_sha256:
        raise ValueError(
            f"ZIP member {data_member_name!r} does not match extracted file {extracted}"
        )
    return {
        "path": str(archive.resolve()),
        "archive_sha256": sha256_file(archive),
        "archive_size_bytes": archive.stat().st_size,
        "crc_all_members_pass": True,
        "members": members,
        "data_member": {
            "filename": data_info.filename,
            "uncompressed_size_bytes": data_info.file_size,
            "compressed_size_bytes": data_info.compress_size,
            "crc32": f"{data_info.CRC:08x}",
            "sha256": member_sha256,
        },
        "data_member_matches_extracted": True,
    }


def _require_equal(system: str, field: str, actual, expected) -> None:
    if actual != expected:
        raise ValueError(f"{system}: {field} {actual!r} != frozen value {expected!r}")


def build_source_audit(data_dir: str | Path) -> dict:
    """Audit the two approved first-batch MD22 trajectories end to end."""

    source_dir = Path(data_dir).resolve()
    systems: dict[str, dict] = {}
    global_molecular_hashes: dict[str, list[dict]] = {}
    for system, contract in SOURCE_CONTRACTS.items():
        xyz_path = source_dir / contract["xyz_name"]
        archive_path = source_dir / contract["zip_name"]
        if not xyz_path.is_file() or not archive_path.is_file():
            raise FileNotFoundError(
                f"{system}: missing source file(s): {xyz_path}, {archive_path}"
            )

        xyz = audit_extended_xyz(xyz_path, expected_natoms=contract["num_atoms"])
        archive = audit_zip_archive(archive_path, contract["xyz_name"], xyz_path)
        charge = validate_charge_contract(system, xyz["element_counts"])
        _require_equal(system, "num_frames", xyz["num_frames"], contract["num_frames"])
        _require_equal(system, "xyz_sha256", xyz["xyz_sha256"], contract["xyz_sha256"])
        _require_equal(
            system, "zip_sha256", archive["archive_sha256"], contract["zip_sha256"]
        )

        for record in xyz["frame_records"]:
            global_molecular_hashes.setdefault(
                record["molecular_geometry_sha256"], []
            ).append({"system": system, "frame_index": record["frame_index"]})
        systems[system] = {
            "source_contract": contract,
            "xyz_audit": xyz,
            "zip_audit": archive,
            "charge_contract": charge,
        }

    cross_system_duplicates = sorted(
        (
            records
            for records in global_molecular_hashes.values()
            if len({record["system"] for record in records}) > 1
        ),
        key=lambda records: (records[0]["system"], records[0]["frame_index"]),
    )
    result = {
        "schema": "mace-ictc-md22-source-audit-v2",
        "dataset": "MD22",
        "scope": ["AT-AT", "AT-AT-CG-CG"],
        "source_directory": str(source_dir),
        "provenance": {
            "official_dataset_page": "https://www.sgdml.org/#datasets",
            "paper_doi": "10.1126/sciadv.adf0873",
            "download_date": "2026-07-22",
            "electronic_structure_method": "FHI-aims tight tiers 1&2",
            "units": {
                "positions": "angstrom",
                "energy": "kcal/mol",
                "forces": "kcal/mol/angstrom",
            },
            "license_identifier": "NOASSERTION",
            "raw_or_derived_geometry_public_redistribution_allowed": False,
            "internal_computation_allowed": True,
        },
        "historical_manifest_authoritative": False,
        "systems": systems,
        "cross_system_molecular_duplicate_groups": cross_system_duplicates,
    }
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def write_json_exclusive(path: str | Path, payload: dict) -> None:
    """Atomically create *path* and refuse to overwrite an existing audit."""

    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing audit: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + f".part.{os.getpid()}")
    try:
        with part.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(part, destination)
    finally:
        if part.exists():
            part.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = build_source_audit(args.data_dir)
    write_json_exclusive(args.output, audit)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "schema": audit["schema"],
                "semantic_sha256": audit["semantic_sha256"],
                "systems": {
                    name: {
                        "num_frames": value["xyz_audit"]["num_frames"],
                        "num_atoms": value["xyz_audit"]["num_atoms"],
                        "expected_valence_electrons": value["charge_contract"][
                            "expected_valence_electrons"
                        ],
                    }
                    for name, value in audit["systems"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
