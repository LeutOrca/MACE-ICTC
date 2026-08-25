from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from ase.io import read


def _module():
    path = Path(__file__).parents[2] / "scripts" / "prepare_md22_vasp_mbd.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_source(path: Path) -> list[str]:
    symbols = list("NHC") + ["H"] * 21 + ["C"] * 19 + ["N"] * 13 + ["O"] * 4
    assert len(symbols) == 60
    lines: list[str] = []
    for frame_index in range(2):
        lines.extend(
            [
                "60",
                f"Energy={-100.0 - frame_index} "
                "Properties=species:S:1:pos:R:3:forces:R:3",
            ]
        )
        for atom_index, symbol in enumerate(symbols):
            x = atom_index * 0.2 + frame_index * 0.01
            y = (atom_index % 7) * 0.3
            z = (atom_index % 5) * 0.4
            lines.append(f"{symbol} {x} {y} {z} 0 0 0")
    path.write_text("\n".join(lines) + "\n")
    return symbols


def _write_potcars(root: Path) -> None:
    metadata = {
        "H": (1.0, 250.0, "15Jun2001"),
        "C": (4.0, 400.0, "08Apr2002"),
        "N": (5.0, 400.0, "08Apr2002"),
        "O": (6.0, 400.0, "08Apr2002"),
    }
    for symbol, (zval, enmax, date) in metadata.items():
        directory = root / symbol
        directory.mkdir(parents=True)
        (directory / "POTCAR").write_text(
            f"PAW_PBE {symbol}\n"
            f"   TITEL  = PAW_PBE {symbol} {date}\n"
            f"   POMASS = 1.0; ZVAL = {zval:.3f}\n"
            f"   ENMAX = {enmax:.3f}; ENMIN = 200.000 eV\n"
            "End of Dataset\n"
        )


def test_prepare_run_groups_species_and_freezes_v2_energy_only_contract(tmp_path):
    module = _module()
    source = tmp_path / "md22_AT-AT.xyz"
    original_symbols = _write_source(source)
    potcar_root = tmp_path / "potpaw_PBE"
    _write_potcars(potcar_root)
    output = tmp_path / "prepared"

    metadata = module.prepare_md22_run(
        source,
        output,
        system="AT-AT",
        frame_index=1,
        potcar_root=potcar_root,
        net_gap_A=20.0,
        cell_shape="orthorhombic",
        role="numerical_gate_only",
        source_commit="a" * 40,
        source_audit_semantic_sha256="b" * 64,
    )

    run = output / "run"
    staged = read(run / "POSCAR")
    assert metadata["schema"] == "mace-ictc-vasp-mbd-energy-input-v2"
    assert metadata["source_system"] == "AT-AT"
    assert metadata["source_frame_index"] == 1
    assert metadata["formal_charge"] == 0
    assert metadata["expected_valence_electrons"] == 196
    assert metadata["role"] == "numerical_gate_only"
    assert metadata["primary_split"] is None
    assert metadata["species_order"] == ["H", "C", "N", "O"]
    assert staged.get_chemical_symbols() == sorted(
        original_symbols, key=lambda symbol: ["H", "C", "N", "O"].index(symbol)
    )
    assert metadata["poscar_to_original_index"] == sorted(
        range(60), key=lambda index: ["H", "C", "N", "O"].index(original_symbols[index])
    )
    for poscar_index, original_index in enumerate(metadata["poscar_to_original_index"]):
        assert metadata["original_to_poscar_index"][original_index] == poscar_index
    spans = np.ptp(staged.positions, axis=0)
    assert np.allclose(staged.cell.lengths() - spans, 20.0, atol=1.0e-8)
    assert staged.pbc.all()
    assert metadata["kmesh"] == [1, 1, 1]
    assert metadata["kpoint_shift"] == [0, 0, 0]
    assert metadata["force_label_available"] is False
    assert metadata["stress_label_available"] is False
    assert "force" not in metadata and "stress" not in metadata
    incar = (run / "INCAR").read_text()
    assert "IVDW = 202" in incar
    assert "LSCSGRAD = .FALSE." in incar
    assert "LVDWEXPANSION = .TRUE." in incar
    assert "NELECT" not in incar
    assert "ADDGRID" not in incar
    assert module.potcar_metadata(run / "POTCAR")["symbols"] == ["H", "C", "N", "O"]
    assert json.loads((run / "RUN.json").read_text()) == metadata


def test_prepare_run_refuses_overwrite_and_missing_frame(tmp_path):
    module = _module()
    source = tmp_path / "md22_AT-AT.xyz"
    _write_source(source)
    potcar_root = tmp_path / "potpaw_PBE"
    _write_potcars(potcar_root)
    output = tmp_path / "prepared"
    output.mkdir()

    kwargs = dict(
        system="AT-AT",
        frame_index=9,
        potcar_root=potcar_root,
        net_gap_A=20.0,
        cell_shape="orthorhombic",
        role="numerical_gate_only",
        source_commit="a" * 40,
        source_audit_semantic_sha256="b" * 64,
    )
    with pytest.raises(FileExistsError, match="overwrite"):
        module.prepare_md22_run(source, output, **kwargs)

    with pytest.raises(ValueError, match="frame 9"):
        module.prepare_md22_run(source, tmp_path / "new", **kwargs)


def test_potcar_metadata_rejects_wrong_species_order(tmp_path):
    module = _module()
    root = tmp_path / "potpaw_PBE"
    _write_potcars(root)
    combined = tmp_path / "POTCAR"
    combined.write_bytes((root / "C" / "POTCAR").read_bytes() + (root / "H" / "POTCAR").read_bytes())

    with pytest.raises(ValueError, match="species order"):
        module.potcar_metadata(combined, expected_symbols=["H", "C"])
