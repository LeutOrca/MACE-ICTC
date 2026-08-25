#!/usr/bin/env python3
"""Parse VASP OUTCAR/OSZICAR into per-config JSON with convergence + provenance.

Convergence: OSZICAR 'F= ... d E = X' with |X| < ediff (VASP 6.4.1 wording,
the 'reached required accuracy' phrase is not emitted by this build).
Provenance: VASP version, INCAR, source frame, sep, timestamps, job id.
"""
import glob
import json
import os
import re
import sys
import time

EDIF = 1e-5
VASP_BIN = "/opt/vasp/vasp.6.4.1-intel/bin/vasp_std_intel"


def parse_oszicar_converged(oszicar_path: str) -> tuple[bool, float | None, int]:
    if not os.path.exists(oszicar_path):
        return False, None, 0
    lines = open(oszicar_path).read().splitlines()
    last_dE = None
    n_iter = 0
    for ln in lines:
        m = re.search(r"F=\s*([-.\dE+]+).*d E\s*=\s*([-.\dE+]+)", ln)
        if m:
            last_dE = float(m.group(2))
        if re.match(r"\s*(DAV|RMM):", ln):
            n_iter += 1
    conv = last_dE is not None and abs(last_dE) < EDIF
    return conv, last_dE, n_iter


def main(run_dir: str, out_dir: str, sep_meta: dict, src_meta: dict, job_id: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(os.path.normpath(run_dir))
    out_path = os.path.join(out_dir, f"{name}.json")
    if os.path.exists(out_path):
        print(f"  skip (exists): {name}")
        return None

    incar_path = os.path.join(run_dir, "INCAR")
    incar = open(incar_path).read() if os.path.exists(incar_path) else ""
    outcar_path = os.path.join(run_dir, "OUTCAR")
    oszicar_path = os.path.join(run_dir, "OSZICAR")

    energy = None
    forces = []
    pos = []
    if os.path.exists(outcar_path):
        out = open(outcar_path, errors="replace").read()
        m = re.search(r"free  energy\s+TOTEN\s*=\s*([-.\d]+)", out)
        energy = float(m.group(1)) if m else None
        fm = re.search(r"TOTAL-FORCE \(eV/Angst\)\s*\n\s*-+\s*\n(.*?)\n\s*--+", out, re.S)
        if fm:
            for ln in fm.group(1).strip().split("\n"):
                p = ln.split()
                if len(p) == 6:
                    pos.append([float(x) for x in p[0:3]])
                    forces.append([float(x) for x in p[3:6]])

    conv, last_dE, n_iter = parse_oszicar_converged(oszicar_path)
    finite = energy is not None and all(
        all(abs(v) < 1e6 for v in f) for f in forces
    ) and len(forces) == 64
    status = "valid" if (conv and finite) else ("invalid" if conv else "error")

    res = {
        "name": name,
        "sep": sep_meta.get(name),
        "source": src_meta.get(name),
        "energy_eV": energy,
        "converged": conv,
        "last_dE": last_dE,
        "n_scf_iter": n_iter,
        "status": status,
        "forces": forces,
        "pos": pos,
        "provenance": {
            "vasp": VASP_BIN,
            "vasp_version": "6.4.1",
            "incar": incar,
            "job_id": job_id,
            "parse_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"  {name}: E={energy} conv={conv} dE={last_dE} status={status} nF={len(forces)}")
    return res


if __name__ == "__main__":
    run_dir = sys.argv[1]
    out_dir = sys.argv[2]
    main(run_dir, out_dir, {}, {}, os.environ.get("SLURM_JOB_ID", ""))
