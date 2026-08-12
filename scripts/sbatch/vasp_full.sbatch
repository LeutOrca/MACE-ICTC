#!/bin/bash
#SBATCH --job-name=vasp-full
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=24:00:00
#SBATCH --array=1-4
#SBATCH --exclusive
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_full_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_full_%A_%a.err

set -euo pipefail
ulimit -s unlimited

export LD_LIBRARY_PATH=/opt/vasp/hdf5-1.13.3-intel/lib:/opt/vasp/libaec-1.0.6-intel/lib:/opt/vasp/zlib-1.2.13/lib:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64
export PATH=/opt/vasp/vasp.6.4.1-intel/bin:/opt/intel/mpi/2021.8.0/bin:$PATH

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
D=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
mkdir -p "$D/logs" "$D/results"
cd "$D/runs"

TASK=$SLURM_ARRAY_TASK_ID
ALL=( $(ls -d src*_sep*.0 | sort) )
N=${#ALL[@]}
echo "total dirs: $N, task $TASK"
for (( i = TASK - 1; i < N; i += 4 )); do
    wd="${ALL[$i]}"
    echo "=== $wd at $(date) on $(hostname)"
    cd "$D/runs/$wd"
    # reuse a converged OUTCAR if present (avoids recompute on rerun)
    if ! grep -q "reached required accuracy" OUTCAR 2>/dev/null; then
        rm -f OUTCAR OSZICAR stdout vaspout.h5 CHG CHGCAR WAVECAR CONTCAR DOSCAR EIGENVAL IBZKPT PCDAT REPORT XDATCAR vasprun.xml
        mpiexec.hydra -np 4 vasp_std_intel > stdout 2>&1 || { echo "VASP FAILED: $wd"; continue; }
    else
        echo "  reuse existing converged OUTCAR"
    fi
    python3 - "$wd" << 'PYEOF'
import re, sys, json, os
wd = sys.argv[1]
res_dir = os.path.join(os.getcwd(), "..", "..", "results")
os.makedirs(res_dir, exist_ok=True)
out = open("OUTCAR").read()
m = re.search(r"free  energy\s+TOTEN\s*=\s*([-.\d]+)", out)
energy = float(m.group(1)) if m else None
fm = re.search(r"TOTAL-FORCE \(eV/Angst\)\s*\n\s*-+\s*\n(.*?)\n\s*--+", out, re.S)
forces = []
if fm:
    for ln in fm.group(1).strip().split("\n"):
        p = ln.split()
        if len(p) == 6:
            forces.append([float(x) for x in p[3:6]])
conv = bool(re.search(r"reached required accuracy", out))
res = {"name": wd, "energy_eV": energy, "converged": conv, "forces": forces,
       "pos": [[float(x) for x in ln.split()[0:3]] for ln in fm.group(1).strip().split("\n") if len(ln.split())==6] if fm else []}
json.dump(res, open(os.path.join(res_dir, f"{wd}.json"), "w"), indent=1)
print(f"  {wd}: E={energy} conv={conv} nF={len(forces)}")
PYEOF
done
echo "task $TASK done at $(date)"
