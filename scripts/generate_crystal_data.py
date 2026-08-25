#!/usr/bin/env python3
"""Generate molecular crystal MD data for MBD stability study.

Uses ASE to build crystal structures, then GFN2-xTB (via tblite) for energy/force evaluation
on short NVE MD trajectories. 5 systems, ~65 frames each, ~325 total.

Systems: CO2, benzene, naphthalene, anthracene, ice Ih
Output: ../data/mace-ictc-test/mol-crystals/{xyz, processed_*.h5}

Usage:
    conda activate ictc
    python scripts/generate_crystal_data.py
"""
from __future__ import annotations

import os, sys, argparse, numpy as np

_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ============================================================
# Crystal structure builders (literature parameters)
# ============================================================

def build_co2_crystal(supercell=(2, 2, 2)):
    """CO2 (dry ice): Pa3 (205), a=5.624 Å, 4 mol/cell.
    C at 4a (0,0,0), O at 8c (±u,±u,±u) with u≈0.115."""
    from ase import Atoms
    a = 5.624
    u = 0.115
    # CO2: 4 molecules, each has 1 C + 2 O
    # C at face-centered: (0,0,0), (0,1/2,1/2), (1/2,0,1/2), (1/2,1/2,0)
    # O at ±(u,u,u) from each C
    c_frac = np.array([[0,0,0], [0,0.5,0.5], [0.5,0,0.5], [0.5,0.5,0]])
    o_offsets = np.array([[u,u,u], [-u,-u,-u]])
    positions = []
    symbols = []
    for ci in range(4):
        c_cart = c_frac[ci] * a
        positions.append(c_cart)
        symbols.append('C')
        for oi in range(2):
            positions.append(c_cart + o_offsets[oi] * a)
            symbols.append('O')
    positions = np.array(positions)
    atoms = Atoms(symbols=symbols, positions=positions, cell=[a]*3+[90]*3, pbc=True)
    if supercell != (1,1,1):
        atoms = atoms.repeat(supercell)
    return atoms


def build_benzene_crystal(supercell=(2, 2, 2)):
    """Benzene crystal: Pbca (61), a=7.39, b=9.55, c=6.92 Å, 4 mol/cell."""
    from ase import Atoms
    from ase.build import molecule
    a, b, c = 7.39, 9.55, 6.92
    mol = molecule('C6H6')
    mol.center()
    # 4 molecules at: (0,0,0), (0.5,0,0.5), (0,0.5,0.5), (0.5,0.5,0)
    frac_positions = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.0],
    ])
    cell_vec = np.array([a, b, c])
    all_symbols = []
    all_positions = []
    for f in frac_positions:
        mol_copy = mol.copy()
        mol_copy.positions += f * cell_vec
        all_symbols.extend(mol_copy.get_chemical_symbols())
        all_positions.append(mol_copy.positions)
    atoms = Atoms(symbols=all_symbols, positions=np.vstack(all_positions),
                  cell=[a, b, c, 90, 90, 90], pbc=True)
    if supercell != (1,1,1):
        atoms = atoms.repeat(supercell)
    return atoms


def build_naphthalene_crystal(supercell=(2, 2, 2)):
    """Naphthalene: P2_1/a, a=8.235, b=6.003, c=8.658, beta=122.92, 2 mol/cell."""
    from ase import Atoms
    import math
    a, b_val, c = 8.235, 6.003, 8.658
    beta = math.radians(122.92)
    # Naphthalene: C10H8, approximate planar positions
    mol = Atoms('C10H8', positions=[
        [ 0.000, 1.400, 0], [ 1.210, 0.700, 0], [ 2.420, 1.400, 0],
        [ 1.210, 2.800, 0], [ 2.420, 0.000, 0], [ 0.000, 0.000, 0],
        [ 2.420, 3.500, 0], [ 0.000, 3.500, 0], [ 3.630, 0.700, 0],
        [ 3.630, 2.800, 0],
        [-0.930, 1.870, 0], [-0.500, -0.900, 0], [ 3.350, 1.870, 0],
        [ 1.210, 3.830, 0], [-0.930, -0.500, 0], [ 3.390, 3.270, 0],
        [-0.930, 4.000, 0], [ 4.200, -0.500, 0],
    ])
    mol.center()
    centers = np.array([[0.085, 0.025, 0.225], [-0.085, -0.025, -0.225]])
    cart_centers = np.zeros((2, 3))
    for i, (x, y, z) in enumerate(centers):
        cart_centers[i] = np.array([x*a + z*c*math.cos(beta), y*b_val, z*c*math.sin(beta)])
    all_sym = []; all_pos = []
    for cc in cart_centers:
        m = mol.copy(); m.positions += cc
        all_sym.extend(m.get_chemical_symbols()); all_pos.append(m.positions)
    cell = [[a,0,0],[0,b_val,0],[c*math.cos(beta),0,c*math.sin(beta)]]
    atoms = Atoms(symbols=all_sym, positions=np.vstack(all_pos), cell=cell, pbc=True)
    if supercell != (1,1,1):
        atoms = atoms.repeat(supercell)
    return atoms


def build_anthracene_crystal(supercell=(2, 1, 1)):
    """Anthracene: P2_1/a, a=8.561, b=6.036, c=11.163, beta=124.70, 2 mol/cell."""
    from ase import Atoms
    import math
    a, b_val, c = 8.561, 6.036, 11.163
    beta = math.radians(124.70)
    mol = Atoms('C14H10', positions=[
        [0.000, 1.400, 0], [1.210, 0.700, 0], [2.420, 1.400, 0],
        [3.630, 0.700, 0], [1.210, 2.800, 0], [2.420, 0.000, 0],
        [0.000, 0.000, 0], [3.630, 2.800, 0], [4.840, 1.400, 0],
        [0.000, 4.200, 0], [2.420, 4.200, 0], [4.840, 0.000, 0],
        [1.210, 4.200, 0], [3.630, 4.200, 0],
        [-0.930, 1.870, 0], [1.210, -0.930, 0], [3.350, 1.870, 0],
        [5.520, 1.870, 0], [-0.930, -0.500, 0], [-0.930, 3.730, 0],
        [4.840, -0.930, 0], [-0.930, 4.670, 0], [5.520, 3.730, 0],
        [4.840, 4.670, 0],
    ])
    mol.center()
    centers = np.array([[0.085, 0.025, 0.225], [-0.085, -0.025, -0.225]])
    cart_centers = np.zeros((2, 3))
    for i, (x, y, z) in enumerate(centers):
        cart_centers[i] = np.array([x*a + z*c*math.cos(beta), y*b_val, z*c*math.sin(beta)])
    all_sym = []; all_pos = []
    for cc in cart_centers:
        m = mol.copy(); m.positions += cc
        all_sym.extend(m.get_chemical_symbols()); all_pos.append(m.positions)
    cell = [[a,0,0],[0,b_val,0],[c*math.cos(beta),0,c*math.sin(beta)]]
    atoms = Atoms(symbols=all_sym, positions=np.vstack(all_pos), cell=cell, pbc=True)
    if supercell != (1,1,1):
        atoms = atoms.repeat(supercell)
    return atoms


def build_ice_ih(supercell=(2, 2, 2)):
    """Ice Ih: P6_3/mmc, a=4.518, c=7.356 Å. Simplified O lattice with H.
    Uses approximate proton-disordered structure."""
    from ase import Atoms
    from ase.spacegroup import crystal
    import math
    # Hexagonal ice Ih, ~12 water per conventional cell (4 per primitive)
    # Simplified: build O sublattice then add H
    a, c_val = 4.518, 7.356
    # O at hexagonal positions
    o_frac = np.array([
        [1./3, 2./3, 0.0625], [2./3, 1./3, 0.4375],
        [1./3, 2./3, 0.5625], [2./3, 1./3, 0.9375],
    ])
    # Convert fractional to Cartesian
    o_cart = np.zeros((len(o_frac), 3))
    for i, (x, y, z) in enumerate(o_frac):
        o_cart[i] = np.array([(x - y/2)*a, y*math.sqrt(3)/2*a, z*c_val])
    # Approx H positions (proton-disordered, simplified)
    h_cart = []
    for o in o_cart:
        # Add 2 H per O at tetrahedral angles (simplified)
        for angle in [0, 109.5]:
            rad = math.radians(angle)
            h_cart.append(o + 0.957 * np.array([math.sin(rad), 0, math.cos(rad)]))
    h_cart = np.array(h_cart)
    symbols = ['O']*len(o_cart) + ['H']*len(h_cart)
    pos = np.vstack([o_cart, h_cart])
    # Hexagonal cell
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c_val]]
    atoms = Atoms(symbols=symbols, positions=pos, cell=cell, pbc=True)
    # Center in cell
    atoms.wrap()
    if supercell != (1,1,1):
        atoms = atoms.repeat(supercell)
    return atoms


SYSTEMS = {
    "co2":       (build_co2_crystal,       (1,1,2), {"C","O"}, 20),
    "benzene":   (build_benzene_crystal,   (1,1,1), {"C","H"}, 20),
    "naphthalene": (build_naphthalene_crystal, (1,1,1), {"C","H"}, 20),
    "anthracene":  (build_anthracene_crystal,  (1,1,1), {"C","H"}, 20),
    "ice":        (build_ice_ih,            (2,2,2), {"H","O"}, 20),
}


# ============================================================
# GFN2-xTB calculator wrapper
# ============================================================

class TBLiteCalc:
    """Minimal ASE-compatible calculator using tblite GFN2-xTB."""
    def __init__(self):
        from tblite.interface import Calculator
        self._calc_class = Calculator
        self._impl = None

    def _build(self, atoms):
        from tblite.interface import Calculator
        pos = atoms.positions.copy()
        num = atoms.get_atomic_numbers().astype(np.int32)
        self._impl = Calculator('GFN2-xTB', num, pos)

    def get_potential_energy(self, atoms, force_consistent=False, **kwargs):
        self._build(atoms)
        res = self._impl.singlepoint()
        return res.dict()['energy']

    def get_forces(self, atoms, **kwargs):
        self._build(atoms)
        res = self._impl.singlepoint()
        grad = res.dict()['gradient']
        return -np.array(grad)


# ============================================================
# MD generation
# ============================================================

def run_md_molecular_crystal(atoms, n_steps, timestep_fs=0.2, temperature_K=150, sample_every=25):
    """Run NVE MD on a periodic molecular crystal and return sampled frames.
    Uses conservative settings (small timestep, low T) to avoid SCF crashes."""
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase import units

    calc = TBLiteCalc()
    atoms.calc = calc

    # Initial single-point to warm calculator
    try:
        e0 = atoms.get_potential_energy()
        print(f"  Initial E = {e0:.2f} eV")
    except Exception as e:
        print(f"  Initial SCF failed: {e}, trying to fix structure...")
        # Add small random displacements to break symmetry
        atoms.positions += 0.01 * np.random.randn(*atoms.positions.shape)
        e0 = atoms.get_potential_energy()
        print(f"  After perturbation: E = {e0:.2f} eV")

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    dyn = VelocityVerlet(atoms, timestep_fs * units.fs)

    frames = []
    n_errors = 0
    for step in range(n_steps):
        try:
            dyn.run(1)
        except Exception:
            n_errors += 1
            if n_errors > max(20, n_steps // 10):
                print(f"  Too many SCF errors ({n_errors}), stopping MD")
                break
            continue
        if step % sample_every == 0:
            copy = atoms.copy()
            copy.calc = None
            try:
                copy.info['energy'] = atoms.get_potential_energy()
                copy.arrays['forces'] = atoms.get_forces().copy()
                frames.append(copy)
            except Exception:
                n_errors += 1
                if n_errors > max(20, n_steps // 10):
                    break
    atoms.calc = None
    print(f"  MD done: {len(frames)} frames ({n_errors} SCF errors)")
    return frames


def frames_to_xyz(frames, path):
    from ase.io import write
    write(path, frames, format='extxyz')
    return path


def preprocess_merged(data_dir, max_radius=5.0):
    """Merge per-system XYZ files and preprocess to H5."""
    from mace_ictc.data.preprocessing import extract_data_blocks, save_set, save_to_h5_parallel

    for prefix in ['train', 'val']:
        # Merge all system XYZ files
        all_frames = []
        for sys_name in SYSTEMS:
            xyz_path = os.path.join(data_dir, f"{sys_name}_{prefix}.xyz")
            if os.path.exists(xyz_path):
                from ase.io import iread
                frames = list(iread(xyz_path))
                all_frames.extend(frames)
                print(f"  {sys_name}: {len(frames)} frames")

        merged_path = os.path.join(data_dir, f"{prefix}.xyz")
        from ase.io import write
        write(merged_path, all_frames, format='extxyz')
        print(f"Merged {len(all_frames)} frames -> {merged_path}")

        # Preprocess
        blocks, raw_E, correction_E, cell_list, pbc_list, stress_list = \
            extract_data_blocks(merged_path)
        save_set(prefix=prefix, indices=list(range(len(blocks))), blocks=blocks,
                 raw_E=raw_E, correction_E=correction_E, cell_list=cell_list,
                 pbc_list=pbc_list, stress_list=stress_list, output_dir=data_dir)
        save_to_h5_parallel(prefix=prefix, max_radius=max_radius, num_workers=1, data_dir=data_dir)


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="../data/mace-ictc-test/mol-crystals")
    ap.add_argument("--n-steps", type=int, default=500, help="MD steps per system")
    ap.add_argument("--n-train-per", type=int, default=50, help="train frames per system")
    ap.add_argument("--n-val-per", type=int, default=15, help="val frames per system")
    ap.add_argument("--sample-every", type=int, default=10, help="sample every N MD steps")
    ap.add_argument("--max-radius", type=float, default=5.0)
    ap.add_argument("--skip-md", action="store_true", help="skip MD, just preprocess existing XYZ")
    ap.add_argument("--system", default=None, help="run only this system (debug)")
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    np.random.seed(12345)

    if not args.skip_md:
        systems_to_run = [args.system] if args.system else list(SYSTEMS.keys())
        for sys_name in systems_to_run:
            builder, sc, elements, _ = SYSTEMS[sys_name]
            print(f"\n{'='*60}")
            print(f"System: {sys_name} (elements: {elements})")
            print(f"{'='*60}")

            print(f"  Building crystal structure...")
            atoms = builder(sc)
            print(f"  Unit cell: {atoms.cell.array.diagonal()} Å, {len(atoms)} atoms")

            print(f"  Running GFN2-xTB NVE MD ({args.n_steps} steps)...")
            frames = run_md_molecular_crystal(
                atoms, args.n_steps, timestep_fs=0.2, temperature_K=150,
                sample_every=args.sample_every)

            n_total = len(frames)
            n_train = min(args.n_train_per, int(n_total * 0.8))
            n_val = min(args.n_val_per, n_total - n_train)

            train_frames = frames[:n_train]
            val_frames = frames[n_train:n_train + n_val]

            energy_vals = [f.info['energy'] for f in frames]
            force_norms = [np.sqrt((f.arrays['forces']**2).sum()) for f in frames]
            print(f"  Energy range: {min(energy_vals):.2f} - {max(energy_vals):.2f} eV")
            print(f"  Force norm range: {min(force_norms):.2f} - {max(force_norms):.2f} eV/Å")
            print(f"  Train: {n_train}, Val: {n_val}")

            frames_to_xyz(train_frames, os.path.join(args.data_dir, f"{sys_name}_train.xyz"))
            frames_to_xyz(val_frames, os.path.join(args.data_dir, f"{sys_name}_val.xyz"))

    # Merge and preprocess
    print(f"\n{'='*60}")
    print("Merging & preprocessing to H5...")
    print(f"{'='*60}")
    preprocess_merged(args.data_dir, max_radius=args.max_radius)

    print(f"\nDone! Data at {args.data_dir}/")


if __name__ == "__main__":
    main()
