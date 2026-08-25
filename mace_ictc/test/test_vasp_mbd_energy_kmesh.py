from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _script_module(filename: str):
    path = Path(__file__).parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_run(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "INCAR").write_text("""PREC = Accurate
ENCUT = 500
EDIFF = 1e-7
IVDW = 202
NSW = 0
IBRION = -1
LREAL = .FALSE.
VDW_SR = 0.83
LSCSGRAD = .FALSE.
LVDWEXPANSION = .TRUE.
ITIM = -1
""")
    (source / "KPOINTS").write_text(
        "Graphene Gamma-centered 1x1x1\n0\nGamma\n1 1 1\n0 0 0\n"
    )
    (source / "POTCAR").write_text("synthetic POTCAR fixture\n")
    (source / "POSCAR").write_text("""graphene
1.0
2.0 0.0 0.0
0.0 2.0 0.0
0.0 0.0 20.0
C
2
Cartesian
0.0 0.0 8.0
1.0 1.0 12.0
""")
    from ase.io import read
    from mace_ictc.dispersion_delta import periodic_geometry_sha256

    atoms = read(source / "POSCAR")
    metadata = {
        "schema": "mace-ictc-vasp-mbd-energy-input-v1",
        "name": "tiny-graphene",
        "scope": "energy-only-smoke",
        "label_kind": "mbd_energy_component",
        "reference_method": "PBE+MBD@rsSCS (IVDW=202, VDW_SR=0.83)",
        "reference_backend": "VASP k-space MBD@rsSCS",
        "boundary_condition": "periodic-3d",
        "expected_vasp_version": "6.4.1",
        "periodic_geometry_sha256": periodic_geometry_sha256(
            atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc
        ),
        "kmesh": [1, 1, 1],
        "num_atoms": 2,
        "input_sha256": {
            name: _sha256(source / name)
            for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
        },
        "reference_mbd_energy_eV": -0.2,
    }
    (source / "RUN.json").write_text(json.dumps(metadata))
    return source


def test_prepare_kmesh_series_changes_only_kpoints_and_metadata(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_kmesh.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"

    prepared = module.prepare_kmesh_series(
        source,
        output,
        meshes=[2, 3, 4, 5],
        source_commit="a" * 40,
    )

    assert [task["mesh"] for task in prepared["tasks"]] == [2, 3, 4, 5]
    assert (output / "task_manifest.csv").is_file()
    for mesh in (2, 3, 4, 5):
        run = output / "runs" / f"k{mesh:02d}"
        assert (run / "INCAR").read_bytes() == (source / "INCAR").read_bytes()
        assert (run / "POSCAR").read_bytes() == (source / "POSCAR").read_bytes()
        assert (run / "POTCAR").read_bytes() == (source / "POTCAR").read_bytes()
        assert f"{mesh} {mesh} 1" in (run / "KPOINTS").read_text()
        metadata = json.loads((run / "RUN.json").read_text())
        assert metadata["scope"] == "energy-only-kmesh-convergence"
        assert metadata["kmesh"] == [mesh, mesh, 1]
        assert "reference_mbd_energy_eV" not in metadata
        assert metadata["input_sha256"]["KPOINTS"] == _sha256(run / "KPOINTS")


def test_prepare_kmesh_series_refuses_existing_output(tmp_path):
    module = _script_module("prepare_vasp_mbd_energy_kmesh.py")
    source = _source_run(tmp_path)
    output = tmp_path / "prepared"
    output.mkdir()

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        module.prepare_kmesh_series(
            source,
            output,
            meshes=[2, 3, 4, 5],
            source_commit="a" * 40,
        )


def test_energy_convergence_selects_smallest_stable_mesh_tail():
    module = _script_module("evaluate_vasp_mbd_energy_kmesh.py")
    records = [
        {"valid": True, "kmesh": [2, 2, 1], "num_atoms": 64,
         "mbd_energy_eV": -6.4200, "periodic_geometry_sha256": "a" * 64,
         "force_label_available": False, "stress_label_available": False},
        {"valid": True, "kmesh": [3, 3, 1], "num_atoms": 64,
         "mbd_energy_eV": -6.4064, "periodic_geometry_sha256": "a" * 64,
         "force_label_available": False, "stress_label_available": False},
        {"valid": True, "kmesh": [4, 4, 1], "num_atoms": 64,
         "mbd_energy_eV": -6.4032, "periodic_geometry_sha256": "a" * 64,
         "force_label_available": False, "stress_label_available": False},
        {"valid": True, "kmesh": [5, 5, 1], "num_atoms": 64,
         "mbd_energy_eV": -6.4000, "periodic_geometry_sha256": "a" * 64,
         "force_label_available": False, "stress_label_available": False},
    ]

    result = module.select_converged_kmesh(records, expected_meshes=[2, 3, 4, 5])

    assert result["artifact_valid"] is True
    assert result["pass"] is True
    assert result["selected_kmesh"] == [3, 3, 1]
    assert result["effective_tolerance_eV_per_atom"] == pytest.approx(2.0e-4)


def test_energy_convergence_fails_closed_on_missing_or_force_bearing_record():
    module = _script_module("evaluate_vasp_mbd_energy_kmesh.py")
    records = [
        {"valid": True, "kmesh": [2, 2, 1], "num_atoms": 64,
         "mbd_energy_eV": -6.4, "periodic_geometry_sha256": "a" * 64,
         "force_label_available": True, "stress_label_available": False},
    ]

    result = module.select_converged_kmesh(records, expected_meshes=[2, 3, 4, 5])

    assert result["artifact_valid"] is False
    assert result["pass"] is False
    assert result["selected_kmesh"] is None
