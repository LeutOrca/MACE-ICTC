from __future__ import annotations

import importlib.util
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


def _module():
    path = Path(__file__).parents[2] / "scripts" / "audit_md22_source_v2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_archive(tmp_path: Path) -> tuple[Path, Path]:
    xyz = tmp_path / "tiny.xyz"
    xyz.write_text(
        "1\nEnergy=-1 Properties=species:S:1:pos:R:3:forces:R:3\n"
        "H 0 0 0 0 0 0\n"
    )
    archive = tmp_path / "tiny.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        handle.write(xyz, arcname=xyz.name)
        handle.writestr("metadata.txt", "source fixture")
    return archive, xyz


def test_zip_audit_checks_crc_size_and_extracted_digest(tmp_path):
    module = _module()
    archive, xyz = _make_archive(tmp_path)

    result = module.audit_zip_archive(archive, xyz.name, xyz)

    assert result["crc_all_members_pass"] is True
    assert result["data_member"]["filename"] == "tiny.xyz"
    assert result["data_member"]["uncompressed_size_bytes"] == xyz.stat().st_size
    assert result["data_member"]["sha256"] == module.sha256_file(xyz)
    assert result["data_member_matches_extracted"] is True
    assert len(result["members"]) == 2


def test_zip_audit_rejects_archive_extracted_mismatch(tmp_path):
    module = _module()
    archive, xyz = _make_archive(tmp_path)
    xyz.write_text(xyz.read_text() + "\n")

    with pytest.raises(ValueError, match="does not match extracted"):
        module.audit_zip_archive(archive, xyz.name, xyz)


def test_semantic_digest_verification_detects_tampering():
    module = _module()
    payload = {
        "schema": "mace-ictc-md22-source-audit-v2",
        "systems": {"AT-AT": {"num_frames": 20_001}},
    }
    payload["semantic_sha256"] = module.semantic_sha256(payload)

    assert module.verify_semantic_sha256(payload) == payload["semantic_sha256"]

    payload["systems"]["AT-AT"]["num_frames"] = 20_000
    with pytest.raises(ValueError, match="semantic SHA256 mismatch"):
        module.verify_semantic_sha256(payload)
