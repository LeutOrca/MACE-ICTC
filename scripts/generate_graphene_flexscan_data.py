#!/usr/bin/env python3
"""Generate a flexible interlayer-distance scan dataset of multilayer graphene.

Method
------
1. Build a 2-layer AB-stacked graphene slab (4x4 in-plane supercell, 32 atoms)
   in a periodic cell (a, b in-plane, c = 20 A vacuum + layer spacing d).
   The 20 A vacuum keeps all z images outside the 8 A dispersion cutoff.
2. For each interlayer spacing d run a short CP2K PBE-D3(BJ) NVT (Langevin,
   300 K) trajectory; every ``--snapshot-every`` MD steps a snapshot is kept
   with its DFT total energy and atomic forces (flexible frames: the NVT
   naturally carries ripples/tilts of the layers).
3. The SAME snapshots are re-evaluated with GFN2-xTB (tblite) to produce the
   second reference curve.
4. Snapshots are written as extxyz (positions in Angstrom, energy in
   kcal/mol, forces in kcal/mol/Angstrom) together with a per-frame
   interlayer-distance annotation, then converted to the repo H5 schema via
   the standard preprocessing pipeline.

Spacing windows (the scientific gate of the dispersion study)
-------------------------------------------------------------
- train   : small d (inside the 5 A local cutoff)   -> local backbone learns
- val     : boundary d = 4.5 A (still inside local cutoff)
- test    : large d, still below the 8 A dispersion cutoff -> dispersion-only
- control : d >= cutoff (zero reference response)

Example (smoke test, 2 MD steps):
    python scripts/generate_graphene_flexscan_data.py --smoke-test
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

HARTREE_TO_KCAL = 627.5095
BOHR_TO_ANGSTROM = 0.529177210903

DEFAULT_CP2K_HOME = "/opt/cp2k/cp2k-2024.2"
DEFAULT_CP2K_BIN = f"{DEFAULT_CP2K_HOME}/exe/local/cp2k.psmp"
DEFAULT_DFTD3_DAT = f"{DEFAULT_CP2K_HOME}/data/dftd3.dat"

TRAIN_D = (3.3, 3.6, 3.9, 4.2)   # small spacing: inside the 5 A local cutoff
VAL_D = (4.5,)                    # boundary point: still inside the local cutoff
TEST_D = (5.5, 6.5, 7.5)          # large spacing: dispersion-only window (5, 8) A
CONTROL_D = (8.5,)               # beyond the dispersion cutoff

# in-plane graphite lattice (A)
A_GRAPHITE = 2.461
VACUUM = 20.0


# ---------------------------------------------------------------- structure
def _graphene_layer_xy(n_side: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Graphene layer (both sublattices) in-plane positions and cell vectors.

    Primitive hexagonal lattice a=2.461 A; returns (pos [2*n^2, 2], cell2x2).
    """
    a = A_GRAPHITE
    a1 = np.array([a, 0.0])
    a2 = np.array([a * 0.5, a * np.sqrt(3.0) / 2.0])
    frac = np.array([[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]])
    pos_frac = []
    for i in range(n_side):
        for j in range(n_side):
            for f in frac:
                pos_frac.append(f + np.array([i, j]))
    pos = np.array([f[0] * a1 + f[1] * a2 for f in pos_frac])
    cell2 = np.array([n_side * a1, n_side * a2])
    return pos, cell2


def build_bilayer_graphene(d: float, n_side: int = 4) -> "object":
    """AB-stacked bilayer graphene, 2 * 2*n_side^2 atoms, layer spacing ``d``.

    Layer 1 sits at z = VACUUM/2, layer 2 at z = VACUUM/2 + d (AB stacking
    offset (a1+a2)/3).  The cell is periodic in all three directions with a
    20 A vacuum gap along z so every z image is outside the 8 A cutoff.
    """
    from ase import Atoms

    pos_xy, cell2 = _graphene_layer_xy(n_side)
    offset = cell2[0] / 3.0 + cell2[1] / 3.0  # AB stacking shift
    n_layer = pos_xy.shape[0]
    z1 = VACUUM / 2.0
    pos = np.zeros((2 * n_layer, 3))
    pos[:n_layer, 0:2] = pos_xy
    pos[:n_layer, 2] = z1
    pos[n_layer:, 0:2] = pos_xy + offset
    pos[n_layer:, 2] = z1 + d
    cell = np.array(
        [
            [cell2[0, 0], cell2[0, 1], 0.0],
            [cell2[1, 0], cell2[1, 1], 0.0],
            [0.0, 0.0, VACUUM + d],
        ]
    )
    return Atoms(symbols=["C"] * len(pos), positions=pos, cell=cell, pbc=True)


def build_monolayer_graphene(n_side: int = 4) -> "object":
    from ase import Atoms

    pos_xy, cell2 = _graphene_layer_xy(n_side)
    pos = np.zeros((pos_xy.shape[0], 3))
    pos[:, 0:2] = pos_xy
    pos[:, 2] = VACUUM / 2.0
    cell = np.array(
        [
            [cell2[0, 0], cell2[0, 1], 0.0],
            [cell2[1, 0], cell2[1, 1], 0.0],
            [0.0, 0.0, VACUUM],
        ]
    )
    return Atoms(symbols=["C"] * len(pos), positions=pos, cell=cell, pbc=True)


# ------------------------------------------------------------------ CP2K
def write_cp2k_input(
    atoms,
    out_path: str,
    project: str,
    md_steps: int,
    timestep_fs: float,
    temperature_K: float,
    snapshot_every: int,
    cp2k_home: str,
    dftd3_dat: str,
    run_type: str = "MD",
    smearing_k: float = 0.0,
) -> None:
    basis = f"{cp2k_home}/data/BASIS_MOLOPT"
    potential = f"{cp2k_home}/data/GTH_POTENTIALS"
    coord = "\n".join(
        f"C  {x:.6f}  {y:.6f}  {z:.6f}" for x, y, z in atoms.positions
    )
    cell = atoms.cell
    av, bv, cv = cell[0], cell[1], cell[2]
    smear_text = (
        f"      &SMEAR\n"
        f"        METHOD FERMI_DIRAC\n"
        f"        ELECTRONIC_TEMPERATURE [K] {smearing_k:.1f}\n"
        f"      &END SMEAR\n"
        if smearing_k > 0.0
        else ""
    )
    added_mos_text = (
        f"      ADDED_MOS 200\n"
        if smearing_k > 0.0
        else ""
    )
    text = f"""&GLOBAL
  PROJECT {project}
  RUN_TYPE {run_type}
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  STRESS_TENSOR ANALYTICAL
    &DFT
    BASIS_SET_FILE_NAME {basis}
    POTENTIAL_FILE_NAME {potential}
    &MGRID
      CUTOFF 400
      REL_CUTOFF 60
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-10
    &END QS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 60
{added_mos_text}      &OUTER_SCF
        EPS_SCF 1.0E-6
        MAX_SCF 20
      &END OUTER_SCF
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.4
        NBROYDEN 8
      &END MIXING
{smear_text}    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        POTENTIAL_TYPE PAIR_POTENTIAL
        &PAIR_POTENTIAL
          TYPE DFTD3
          PARAMETER_FILE_NAME {dftd3_dat}
          REFERENCE_FUNCTIONAL PBE
          R_CUTOFF 16.0
        &END PAIR_POTENTIAL
      &END VDW_POTENTIAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      PERIODIC XYZ
      A [angstrom] {av[0]:.6f} {av[1]:.6f} {av[2]:.6f}
      B [angstrom] {bv[0]:.6f} {bv[1]:.6f} {bv[2]:.6f}
      C [angstrom] {cv[0]:.6f} {cv[1]:.6f} {cv[2]:.6f}
    &END CELL
    &COORD
{coord}
    &END COORD
    &KIND C
      BASIS_SET DZVP-MOLOPT-SR-GTH
      POTENTIAL GTH-PBE-q4
    &END KIND
  &END SUBSYS
  &PRINT
    &FORCES ON
    &END FORCES
  &END PRINT
&END FORCE_EVAL
"""
    if run_type == "MD":
        text += f"""
&MOTION
  &MD
    ENSEMBLE LANGEVIN
    STEPS {md_steps}
    TIMESTEP [fs] {timestep_fs}
    TEMPERATURE {temperature_K}
    &LANGEVIN
      GAMMA 0.5
    &END LANGEVIN
  &END MD
  &PRINT
    &TRAJECTORY
      FORMAT XYZ
      &EACH
        MD {snapshot_every}
      &END EACH
    &END TRAJECTORY
    &FORCES
      &EACH
        MD {snapshot_every}
      &END EACH
    &END FORCES
    &RESTART
      &EACH
        MD {md_steps}
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION
"""
    with open(out_path, "w") as f:
        f.write(text)


def run_cp2k(inp_path: str, workdir: str, cp2k_bin: str, n_proc: int = 1) -> subprocess.CompletedProcess:
    """Launch CP2K with ``n_proc`` MPI ranks (psmp binary, one OMP thread per rank).

    The cluster's OpenMP build crashes inside libiomp5 microtasks, so the
    production path is pure-MPI (cp2k.psmp + intel mpiexec, OMP_NUM_THREADS=1).
    """
    mpiexec_candidates = (
        "/opt/intel/mpi/2021.8.0/bin/mpiexec",           # Intel/6150 nodes
        "/opt/intel/oneapi/mpi/latest/bin/mpiexec",      # AMD/7B13 nodes (oneapi layout)
        "mpiexec",
    )
    mpiexec = next((p for p in mpiexec_candidates if os.path.exists(p) or p == "mpiexec"), "mpiexec")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    intel_lib_dirs = (
        "/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin",
        "/opt/intel/oneapi/compiler/2023.0.0/linux/compiler/lib/intel64_lin",
        "/opt/intel/mkl/2023.0.0/lib/intel64",
        "/opt/intel/oneapi/mkl/2023.0.0/lib/intel64",
        "/opt/intel/mpi/2021.8.0/lib/release",
        "/opt/intel/mpi/2021.8.0/lib",
        "/opt/intel/oneapi/mpi/latest/lib/release",
        "/opt/intel/oneapi/mpi/latest/lib",
    )
    intel_libs = ":".join(d for d in intel_lib_dirs if os.path.isdir(d))
    env["LD_LIBRARY_PATH"] = intel_libs + ":" + env.get("LD_LIBRARY_PATH", "")
    if n_proc > 1:
        cmd = [mpiexec, "-np", str(int(n_proc)), cp2k_bin, "-i", inp_path]
    else:
        cmd = [cp2k_bin, "-i", inp_path]
    return subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)


def parse_cp2k_trajectory(traj_path: str) -> list[np.ndarray]:
    """Parse CP2K XYZ trajectory into a list of [N,3] positions (Angstrom)."""
    frames = []
    with open(traj_path) as f:
        while True:
            head = f.readline()
            if not head:
                break
            n = int(head.split()[0])
            f.readline()
            pos = np.zeros((n, 3))
            for i in range(n):
                toks = f.readline().split()
                if len(toks) < 4:
                    raise RuntimeError(f"Bad trajectory line: {toks}")
                pos[i] = [float(toks[1]), float(toks[2]), float(toks[3])]
            frames.append(pos)
    return frames


def parse_cp2k_snapshots(out_text: str) -> tuple[list[float], list[np.ndarray]]:
    """Parse (energies [Ha], forces [Ha/bohr]) for every printed FORCES block.

    Each block belongs to one snapshot step; the block's total energy is the
    last ``ENERGY| Total FORCE_EVAL`` line immediately before it.
    """
    energies: list[float] = []
    forces: list[np.ndarray] = []
    last_energy: float | None = None
    lines = out_text.splitlines()
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if "ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]" in line:
            try:
                last_energy = float(line.split()[-1])
            except ValueError:
                pass
        elif "ATOMIC FORCES in [a.u.]" in line:
            block = []
            i += 1
            while i < n_lines and lines[i].strip():
                toks = lines[i].split()
                if len(toks) >= 7 and toks[0].isdigit():
                    try:
                        block.append([float(toks[4]), float(toks[5]), float(toks[6])])
                    except ValueError:
                        pass
                i += 1
            if block and last_energy is not None:
                energies.append(last_energy)
                forces.append(np.array(block))
            continue
        i += 1
    return energies, forces


def cp2k_single_point(
    atoms,
    workdir: str,
    cp2k_bin: str,
    cp2k_home: str,
    dftd3_dat: str,
    n_proc: int = 1,
) -> tuple[float, np.ndarray]:
    """One CP2K energy/force single point; returns (E_Ha, F_Ha_bohr)."""
    inp = os.path.join(workdir, "sp.inp")
    write_cp2k_input(
        atoms, inp, "sp", md_steps=0, timestep_fs=0.5, temperature_K=300,
        snapshot_every=1, cp2k_home=cp2k_home, dftd3_dat=dftd3_dat,
        run_type="ENERGY",
    )
    res = run_cp2k(inp, workdir, cp2k_bin, n_proc=n_proc)
    out = res.stdout
    e_list, f_blocks = parse_cp2k_snapshots(out)
    if not e_list or not f_blocks:
        raise RuntimeError(
            f"CP2K single point failed to parse.\nstdout tail:\n{out[-2000:]}\n"
            f"stderr tail:\n{res.stderr[-2000:]}"
        )
    return e_list[-1], f_blocks[-1]


# ---------------------------------------------------------------- GFN2-xTB
def gfxtb_reference(atoms) -> tuple[float, np.ndarray]:
    """GFN2-xTB energy [kcal/mol] and forces [kcal/mol/A] via tblite."""
    import tblite
    import tblite.interface as tbi

    numbers = np.array(atoms.get_atomic_numbers())
    positions = atoms.positions / BOHR_TO_ANGSTROM  # tblite wants bohr
    calc = tbi.Calculator(tblite.param.GFN2_XTB, numbers, positions)
    lattice = np.asarray(atoms.cell.array) / BOHR_TO_ANGSTROM
    calc.set("periodic", True, lattice=lattice)
    calc.set("temperature", 300.0)
    res = calc.singlepoint()
    energy_ev = float(res.get("energy"))          # eV
    grad_ha_bohr = np.asarray(res.get("gradient"))  # hartree/bohr per atom
    forces_ha_bohr = -grad_ha_bohr
    ev_to_kcal = 23.060549
    return (
        energy_ev * ev_to_kcal,
        forces_ha_bohr * (HARTREE_TO_KCAL / BOHR_TO_ANGSTROM),
    )


# ---------------------------------------------------------------- output
def frame_to_extxyz_line(atoms, energy_kcal, forces_kcal_a) -> str:
    cell = atoms.cell
    lines = [str(len(atoms))]
    lines.append(
        f'Lattice="{cell[0,0]:.8f} {cell[0,1]:.8f} {cell[0,2]:.8f} '
        f'{cell[1,0]:.8f} {cell[1,1]:.8f} {cell[1,2]:.8f} '
        f'{cell[2,0]:.8f} {cell[2,1]:.8f} {cell[2,2]:.8f}" '
        f'pbc="T T T" Energy={energy_kcal:.8f} '
        f'Properties=species:S:1:pos:R:3:forces:R:3'
    )
    for i, (sym, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        fx, fy, fz = forces_kcal_a[i]
        lines.append(f"{sym}  {p[0]:.8f}  {p[1]:.8f}  {p[2]:.8f}  {fx:.8f}  {fy:.8f}  {fz:.8f}")
    return "\n".join(lines) + "\n"


def measure_interlayer_distance(pos: np.ndarray) -> float:
    """Mean z-gap between the two layers (by median z split)."""
    z = pos[:, 2]
    lo = z <= np.median(z)
    z1, z2 = z[lo], z[~lo]
    return float(z2.mean() - z1.mean())


# ------------------------------------------------------------------ main
def _split_of_d(d: float) -> str:
    if d in TRAIN_D:
        return "train"
    if d in VAL_D:
        return "val"
    if d in TEST_D:
        return "test"
    return "control"


def run_d_point(d: float, data_dir: Path, args) -> None:
    """CP2K NVT for one spacing; write frames_d{d}.xyz + annotation row."""
    split = _split_of_d(d)
    print(f"== d = {d:.2f} A  -> split {split}", flush=True)
    atoms = build_bilayer_graphene(d)
    wd = data_dir / f"cp2k_d{d:.2f}"
    os.makedirs(wd, exist_ok=True)
    traj_path = wd / "gr-pos-1.xyz"

    if args.skip_cp2k and traj_path.exists() and (wd / "gr.out").exists():
        print("   reusing existing CP2K output", flush=True)
    else:
        inp = wd / "gr.inp"
        write_cp2k_input(
            atoms, str(inp), "gr", md_steps=args.nvt_steps,
            timestep_fs=args.timestep_fs, temperature_K=args.temperature_K,
            snapshot_every=args.snapshot_every, cp2k_home=args.cp2k_home,
            dftd3_dat=args.dftd3_dat, smearing_k=args.smearing_k,
        )
        print(f"   running CP2K ({args.cp2k_bin})", flush=True)
        res = run_cp2k(str(inp), str(wd), args.cp2k_bin, n_proc=args.n_proc)
        with open(wd / "gr.out", "w") as f:
            f.write(res.stdout)
        if res.returncode != 0 or not traj_path.exists():
            raise RuntimeError(
                f"CP2K failed for d={d}.\nstderr tail:\n{res.stderr[-1500:]}"
            )

    positions = parse_cp2k_trajectory(str(traj_path))
    energies_ha, forces_ha_bohr = parse_cp2k_snapshots((wd / "gr.out").read_text())
    if not (len(positions) == len(energies_ha) == len(forces_ha_bohr)):
        raise RuntimeError(
            f"Parse mismatch d={d}: {len(positions)} traj vs {len(energies_ha)} E "
            f"vs {len(forces_ha_bohr)} F"
        )
    print(f"   parsed {len(positions)} snapshots", flush=True)

    out_path = data_dir / f"frames_d{d:.2f}.xyz"
    ann_path = data_dir / f"ann_d{d:.2f}.csv"
    with open(out_path, "w") as fx, open(ann_path, "w") as fc:
        fc.write("target_d,measured_d,max_z\n")
        for p, e_ha, f_ha in zip(positions, energies_ha, forces_ha_bohr):
            frame = atoms.copy()
            frame.positions = p
            e_kcal = e_ha * HARTREE_TO_KCAL
            f_kcal = f_ha * (HARTREE_TO_KCAL / BOHR_TO_ANGSTROM)
            fx.write(frame_to_extxyz_line(frame, e_kcal, f_kcal))
            fc.write(
                f"{d:.3f},{measure_interlayer_distance(p):.4f},{float(np.abs(p[:, 2]).max()):.4f}\n"
            )
    print(f"   wrote {out_path.name}", flush=True)


def run_monolayer(data_dir: Path, args) -> None:
    """CP2K NVT for one flexible monolayer; write frames_mono.xyz."""
    print("== monolayer flexible frames", flush=True)
    mono_atoms = build_monolayer_graphene()
    wd = data_dir / "cp2k_mono"
    os.makedirs(wd, exist_ok=True)
    traj_path = wd / "gr-pos-1.xyz"
    if not (args.skip_cp2k and traj_path.exists() and (wd / "gr.out").exists()):
        inp = wd / "gr.inp"
        write_cp2k_input(
            mono_atoms, str(inp), "gr", md_steps=args.nvt_steps,
            timestep_fs=args.timestep_fs, temperature_K=args.temperature_K,
            snapshot_every=args.snapshot_every, cp2k_home=args.cp2k_home,
            dftd3_dat=args.dftd3_dat, smearing_k=args.smearing_k,
        )
        print(f"   running CP2K ({args.cp2k_bin})", flush=True)
        res = run_cp2k(str(inp), str(wd), args.cp2k_bin, n_proc=args.n_proc)
        with open(wd / "gr.out", "w") as f:
            f.write(res.stdout)
        if res.returncode != 0 or not traj_path.exists():
            raise RuntimeError(f"CP2K failed for monolayer.\n{res.stderr[-1500:]}")
    positions = parse_cp2k_trajectory(str(traj_path))
    energies_ha, forces_ha_bohr = parse_cp2k_snapshots((wd / "gr.out").read_text())
    out_path = data_dir / "frames_mono.xyz"
    with open(out_path, "w") as fx:
        for p, e_ha, f_ha in zip(positions, energies_ha, forces_ha_bohr):
            frame = mono_atoms.copy()
            frame.positions = p
            fx.write(
                frame_to_extxyz_line(
                    frame,
                    e_ha * HARTREE_TO_KCAL,
                    f_ha * (HARTREE_TO_KCAL / BOHR_TO_ANGSTROM),
                )
            )
    print(f"   monolayer: {len(positions)} frames -> {out_path.name}", flush=True)


def merge_and_preprocess(data_dir: Path, args) -> None:
    """Concatenate per-d frames, GFN2-xTB second reference, H5 preprocessing."""
    from mace_ictc.data.preprocessing import (
        extract_data_blocks,
        save_set,
        save_to_h5_parallel,
    )

    split_d = {
        "train": sorted(TRAIN_D),
        "val": sorted(VAL_D),
        "test": sorted(TEST_D),
        "control": sorted(CONTROL_D),
    }
    for split, ds in split_d.items():
        xyz_path = data_dir / f"frames_{split}.xyz"
        ann_path = data_dir / f"d_{split}.csv"
        with open(xyz_path, "w") as fx, open(ann_path, "w") as fc:
            fc.write("target_d,measured_d,max_z\n")
            n = 0
            for d in ds:
                src = data_dir / f"frames_d{d:.2f}.xyz"
                ann_src = data_dir / f"ann_d{d:.2f}.csv"
                if not src.exists():
                    raise FileNotFoundError(f"missing {src}")
                with open(src) as f:
                    fx.write(f.read())
                with open(ann_src) as f:
                    header = f.readline()
                    for line in f:
                        fc.write(line)
                        n += 1
            print(f"   {split}: {n} frames -> {xyz_path.name}", flush=True)

    # GFN2-xTB second reference (kcal/mol, kcal/mol/A)
    print("== GFN2-xTB second reference", flush=True)
    for split in ("train", "val", "test", "control", "mono"):
        src = data_dir / f"frames_{split}.xyz"
        ref_path = data_dir / f"xtb_ref_{split}.npz"
        if not src.exists():
            continue
        from ase.io import iread

        energies, forces = [], []
        for frame in iread(src, format="extxyz"):
            e2, f2 = gfxtb_reference(frame)
            energies.append(e2)
            forces.append(f2)
        np.savez(ref_path, energy=np.array(energies), forces=np.array(forces))
        print(f"   {split}: xtb_ref written (n={len(energies)})", flush=True)

    # H5 preprocessing (train = small-d, val = boundary 4.5 A; test/control
    # frames stay as extxyz for the evaluation script)
    print("== H5 preprocessing", flush=True)
    for prefix, split in (("train", "train"), ("val", "val")):
        merged = data_dir / f"{prefix}.xyz"
        shutil.copy(data_dir / f"frames_{split}.xyz", merged)
        blocks, raw_E, correction_E, cell_list, pbc_list, stress_list = extract_data_blocks(
            str(merged)
        )
        save_set(
            prefix=prefix,
            indices=list(range(len(blocks))),
            blocks=blocks,
            raw_E=raw_E,
            correction_E=correction_E,
            cell_list=cell_list,
            pbc_list=pbc_list,
            stress_list=stress_list,
            output_dir=str(data_dir),
        )
        save_to_h5_parallel(prefix=prefix, max_radius=5.0, num_workers=1, data_dir=str(data_dir))
        print(f"   {prefix}: processed_{prefix}.h5 written", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="../data/mace-ictc/real/graphene-flexscan")
    ap.add_argument("--cp2k-bin", default=DEFAULT_CP2K_BIN)
    ap.add_argument("--cp2k-home", default=DEFAULT_CP2K_HOME)
    ap.add_argument("--dftd3-dat", default=DEFAULT_DFTD3_DAT)
    ap.add_argument("--nvt-steps", type=int, default=400, help="NVT steps per d point")
    ap.add_argument("--snapshot-every", type=int, default=4)
    ap.add_argument("--timestep-fs", type=float, default=0.5)
    ap.add_argument("--temperature-K", type=float, default=300.0)
    ap.add_argument("--n-proc", type=int, default=8, help="OMP threads for cp2k.popt")
    ap.add_argument(
        "--smearing-k", type=float, default=0.0,
        help="Fermi smearing electronic temperature in K (0 = off); "
        "use ~300 K for short-spacing points where SCF fails to converge",
    )
    ap.add_argument("--skip-cp2k", action="store_true", help="reuse existing CP2K outputs")
    ap.add_argument("--smoke-test", action="store_true", help="2 MD steps, single d point")
    ap.add_argument("--d-point", type=float, default=None, help="run only this spacing (array job)")
    ap.add_argument("--mono-only", action="store_true", help="run only the monolayer job")
    ap.add_argument("--merge", action="store_true", help="merge per-d frames + H5 preprocessing")
    args = ap.parse_args(argv)

    try:
        import resource

        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass

    data_dir = Path(args.data_dir).resolve()
    os.makedirs(data_dir, exist_ok=True)

    if args.merge:
        merge_and_preprocess(data_dir, args)
        return
    if args.mono_only:
        run_monolayer(data_dir, args)
        return
    if args.d_point is not None:
        run_d_point(args.d_point, data_dir, args)
        return

    if args.smoke_test:
        args.nvt_steps = 2
        run_d_point(TRAIN_D[0], data_dir, args)
        print("SMOKE TEST OK", flush=True)
        return

    # default: run everything serially (small-scale local runs)
    for d in sorted(TRAIN_D + VAL_D + TEST_D + CONTROL_D):
        run_d_point(d, data_dir, args)
    run_monolayer(data_dir, args)
    merge_and_preprocess(data_dir, args)


if __name__ == "__main__":
    main()
