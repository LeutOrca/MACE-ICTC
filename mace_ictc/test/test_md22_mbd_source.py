from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _module():
    path = Path(__file__).parents[2] / "scripts" / "md22_mbd_data.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_xyz(path: Path, frames: list[tuple[float, list[tuple]]]) -> None:
    lines: list[str] = []
    for energy, atoms in frames:
        lines.extend(
            [
                str(len(atoms)),
                f"Energy={energy} Properties=species:S:1:pos:R:3:forces:R:3",
            ]
        )
        lines.extend(" ".join(map(str, atom)) for atom in atoms)
    path.write_text("\n".join(lines) + "\n")


def test_stream_parser_and_audit_detect_duplicate_geometry(tmp_path):
    module = _module()
    xyz = tmp_path / "tiny.xyz"
    frame = [
        ("H", 0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
        ("C", 1.0, 0.0, 0.0, 0.0, 0.1, 0.0),
    ]
    _write_xyz(xyz, [(-1.0, frame), (-2.0, frame)])

    audit = module.audit_extended_xyz(xyz, expected_natoms=2)

    assert audit["num_frames"] == 2
    assert audit["num_atoms"] == 2
    assert audit["element_counts"] == {"C": 1, "H": 1}
    assert audit["duplicate_frame_groups"] == [[0, 1]]
    assert audit["all_finite"] is True


@pytest.mark.parametrize(
    "body, error",
    [
        (
            "2\nEnergy=0 Properties=species:S:1:pos:R:3:forces:R:3\n"
            "H 0 0 0 0 0 0\n",
            "truncated",
        ),
        (
            "1\nEnergy=0 Properties=species:S:1:pos:R:3:forces:R:3\n"
            "H nan 0 0 0 0 0\n",
            "non-finite",
        ),
    ],
)
def test_stream_parser_rejects_malformed_frames(tmp_path, body, error):
    module = _module()
    xyz = tmp_path / "bad.xyz"
    xyz.write_text(body)

    with pytest.raises(ValueError, match=error):
        list(module.iter_extended_xyz(xyz))


def test_stream_parser_rejects_wrong_atom_count(tmp_path):
    module = _module()
    xyz = tmp_path / "wrong.xyz"
    _write_xyz(
        xyz,
        [
            (-1.0, [("H", 0, 0, 0, 0, 0, 0)]),
            (-2.0, [("H", 0, 0, 0, 0, 0, 0), ("H", 1, 0, 0, 0, 0, 0)]),
        ],
    )

    with pytest.raises(ValueError, match="atom count"):
        module.audit_extended_xyz(xyz, expected_natoms=1)


def test_molecular_hash_is_translation_invariant():
    module = _module()
    symbols = ("H", "C", "N")
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])

    original = module.molecular_geometry_sha256(symbols, positions)
    shifted = module.molecular_geometry_sha256(symbols, positions + [13.0, -7.0, 2.5])

    assert original == shifted


@pytest.mark.parametrize(
    "system, counts, expected_electrons",
    [
        ("AT-AT", {"C": 20, "H": 22, "N": 14, "O": 4}, 196),
        ("AT-AT-CG-CG", {"C": 38, "H": 42, "N": 30, "O": 8}, 392),
    ],
)
def test_charge_contract_matches_frozen_neutral_systems(system, counts, expected_electrons):
    module = _module()

    contract = module.validate_charge_contract(system, counts)

    assert contract["formal_charge"] == 0
    assert contract["expected_valence_electrons"] == expected_electrons
    assert contract["incar_nelect_override"] is False


def test_charge_contract_rejects_wrong_formula():
    module = _module()

    with pytest.raises(ValueError, match="element counts"):
        module.validate_charge_contract("AT-AT", {"C": 20, "H": 21, "N": 14, "O": 4})
