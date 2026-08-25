#!/usr/bin/env python3
"""Prepare VASP POSCAR inputs for interlayer residual training.

From ColabFit 64-atom bilayer frames, stretch the interlayer spacing to
7 targets (5.0-8.0 A), shift so min z = 0.05 A, write plain 4-column XYZ,
then convert to POSCAR with the per-system hexagonal cell via
XYZ2vasp_Triclinic_autoall.py.

Per-system cells (a, b, c in Angstrom, gamma in degrees):
    bilayer (4x4, 64 atoms): a=b=9.86, c=30.0, gamma=60
    (twisted / graphite / monolayer use their own cells when added)
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
SRC_XYZ = _REPO.parent / "data" / "mace-ictc" / "public" / "graphene-colabfit-PRB2019" / "frames_all.xyz"

# per-system cell: (a, b, c) + gamma (deg). Only bilayer used here.
SYSTEM_CELLS = {
    "bilayer": dict(a=9.86, b=9.86, c=30.0, gamma=60.0),
    "monolayer": dict(a=9.86, b=9.86, c=30.0, gamma=60.0),
    "twisted_bilayer": dict(a=8.88768389401873, b=8.88768389401873, c=30.0, gamma=60.0),
    "graphite": dict(a=9.86, b=9.86, c=6.2, gamma=60.0),
}

SEP_TARGETS = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
N_SOURCE = 10
MIN_Z = 0.05


def classify(comment: str) -> str:
    if "monolayer" in comment:
        return "monolayer"
    if "graphite" in comment:
        return "graphite"
    if "twist" in comment:
        return "twisted_bilayer"
    return "bilayer"


def collect_sources(out_dir: str, n_source: int, sep_min: float = 3.0, sep_max: float = 4.5):
    """Collect n_source distinct pristine 64-atom bilayer frames with sep in window.

    Only pristine (defect/dopant-free) registry/AB/AA bilayer frames qualify:
    64 atoms exactly, no 'defect'/'vacancy'/'dop' in the source name.
    """
    lines = open(SRC_XYZ).read().split("\n")
    i, n = 0, len(lines)
    sources = []
    seen_sep = set()
    while i < n - 2 and len(sources) < n_source:
        try:
            nat = int(lines[i].strip())
        except ValueError:
            i += 1
            continue
        if not lines[i + 1].startswith("Lattice"):
            i += 1
            continue
        comment = lines[i + 1]
        if classify(comment) != "bilayer" or nat != 64:
            i += nat + 2
            continue
        m = re.search(r"sep([\d.]+)", comment)
        sep = float(m.group(1)) if m else -1.0
        if not (sep_min <= sep <= sep_max) or round(sep, 2) in seen_sep:
            i += nat + 2
            continue
        src_name = re.search(r"src_name=([^ ]+)", comment)
        src = src_name.group(1) if src_name else ""
        if any(k in src for k in ("defect", "vacancy", "dop")):
            i += nat + 2
            continue
        block = lines[i : i + 2 + nat]
        pos = np.array([[float(t) for t in l.split()[1:4]] for l in block[2 : 2 + nat]])
        cell_m = re.search(r'Lattice="([^"]+)"', comment)
        lat = [float(x) for x in cell_m.group(1).split()]
        # verify cell matches the bilayer hexagonal cell
        a = np.linalg.norm(lat[:3]); b = np.linalg.norm(lat[3:6]); c = np.linalg.norm(lat[6:9])
        if abs(a - SYSTEM_CELLS["bilayer"]["a"]) > 1e-3 or abs(b - SYSTEM_CELLS["bilayer"]["b"]) > 1e-3:
            i += nat + 2
            continue
        seen_sep.add(round(sep, 2))
        sources.append((sep, pos, comment[:120]))
        i += nat + 2
    if len(sources) < n_source:
        raise RuntimeError(f"only found {len(sources)} distinct pristine source frames, need {n_source}")
    print(f"[sources] collected {len(sources)} pristine frames, seps: "
          f"{sorted(round(s,2) for s,_,_ in sources)}")
    return sources


def stretch_and_shift(pos: np.ndarray, sep_cur: float, sep_target: float) -> np.ndarray:
    z = pos[:, 2]
    upper = z > np.median(z)
    pos = pos.copy()
    pos[upper, 2] += (sep_target - sep_cur)
    pos[:, 2] += (MIN_Z - pos[:, 2].min())
    return pos, upper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-source", type=int, default=N_SOURCE)
    ap.add_argument("--seps", nargs="+", type=float, default=SEP_TARGETS)
    ap.add_argument("--only-xyz", action="store_true", help="only write plain xyz, skip POSCAR conversion")
    ap.add_argument("--converter", default=None,
                    help="path to XYZ2vasp_Triclinic_autoall.py (required unless --only-xyz)")
    args = ap.parse_args()

    if not args.only_xyz and not args.converter:
        raise SystemExit("--converter <path-to-XYZ2vasp_Triclinic_autoall.py> is required for POSCAR conversion")

    os.makedirs(args.out_dir, exist_ok=True)
    xyz_dir = os.path.join(args.out_dir, "xyzs")
    pos_dir = os.path.join(args.out_dir, "poscars")
    os.makedirs(xyz_dir, exist_ok=True)
    os.makedirs(pos_dir, exist_ok=True)

    sources = collect_sources(args.out_dir, args.n_source)
    cell = SYSTEM_CELLS["bilayer"]

    # converter script with this system's cell (one script per dir; all xyz in cwd converted)
    conv_path = os.path.join(xyz_dir, "XYZ2vasp_Triclinic_autoall.py")
    shutil.copy(args.converter, conv_path)
    text = open(conv_path).read()
    text = re.sub(
        r"Cellabc=np\.array\(\[[^\]]*\]\)",
        f"Cellabc=np.array([{cell['a']},{cell['b']},{cell['c']}])",
        text,
    )
    text = re.sub(r"^gamma=.*$", f"gamma={cell['gamma']}", text, flags=re.M)
    open(conv_path, "w").write(text)

    n_written = 0
    for si, (sep_cur, pos, name) in enumerate(sources):
        for sep_t in args.seps:
            p2, upper = stretch_and_shift(pos, sep_cur, sep_t)
            z2 = p2[:, 2]
            gap = float(z2[upper].mean() - z2[~upper].mean())
            base = f"src{si:02d}_sep{sep_t:04.1f}"
            xyz_path = os.path.join(xyz_dir, f"{base}.xyz")
            with open(xyz_path, "w") as f:
                f.write(f"{len(p2)}\n{name}\n")
                for i in range(len(p2)):
                    f.write(f"C {p2[i,0]:.10f} {p2[i,1]:.10f} {p2[i,2]:.10f}\n")
            n_written += 1
            print(f"  {base}: gap={gap:.4f} A (target {sep_t}) min_z={p2[:,2].min():.4f}")

    print(f"[xyz] wrote {n_written} plain xyz -> {xyz_dir}")

    if args.only_xyz:
        return

    # convert all xyz in xyz_dir to POSCAR in poscars/
    old = os.getcwd()
    os.chdir(xyz_dir)
    try:
        subprocess.run([sys.executable, "XYZ2vasp_Triclinic_autoall.py"], check=True,
                       capture_output=True, text=True)
    finally:
        os.chdir(old)
    for xyz in glob.glob(os.path.join(xyz_dir, "src*.xyz")):
        base = os.path.splitext(os.path.basename(xyz))[0]
        src_vasp = os.path.join(xyz_dir, f"{base}.vasp")
        if os.path.exists(src_vasp):
            shutil.move(src_vasp, os.path.join(pos_dir, f"{base}.vasp"))
    n_pos = len(glob.glob(os.path.join(pos_dir, "*.vasp")))
    print(f"[poscar] wrote {n_pos} POSCAR -> {pos_dir}")


if __name__ == "__main__":
    main()
