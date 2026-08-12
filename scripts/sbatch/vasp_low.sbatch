#!/bin/bash
#SBATCH --job-name=vasp-low
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=24:00:00
#SBATCH --array=1-5
#SBATCH --exclusive
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_low_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_low_%A_%a.err

# Low-separation batch (3.2/3.6/4.0/4.5 A x 10 sources = 40 configs), 4 nodes.
set -euo pipefail
ulimit -s unlimited

export LD_LIBRARY_PATH=/opt/vasp/hdf5-1.13.3-intel/lib:/opt/vasp/libaec-1.0.6-intel/lib:/opt/vasp/zlib-1.2.13/lib:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64
export PATH=/opt/vasp/vasp.6.4.1-intel/bin:/opt/intel/mpi/2021.8.0/bin:$PATH

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
D=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
mkdir -p "$D/logs" "$D/results"
cd "$D/runs"

TASK=$SLURM_ARRAY_TASK_ID
# all dirs (any sep); only dirs WITHOUT a converged result get computed (see loop)
ALL=( $(ls -d src*_sep* 2>/dev/null | sort) )
N=${#ALL[@]}
echo "low-sep dirs: $N, task $TASK"
for (( i = TASK - 1; i < N; i += 4 )); do
    wd="${ALL[$i]}"
    # skip if a valid result already exists
    if [ -f "$D/results/$wd.json" ]; then
        echo "  skip (done): $wd"
        continue
    fi
    echo "=== $wd at $(date) on $(hostname)"
    cd "$D/runs/$wd"
    if ! grep -q "F=" OSZICAR 2>/dev/null; then
        rm -f OUTCAR OSZICAR stdout vaspout.h5 CHG CHGCAR WAVECAR CONTCAR DOSCAR EIGENVAL IBZKPT PCDAT REPORT XDATCAR vasprun.xml
        mpiexec.hydra -np 4 vasp_std_intel > stdout 2>&1 || { echo "VASP FAILED: $wd"; continue; }
    fi
    python3 "$PROJ/scripts/parse_vasp_result.py" "$D/runs/$wd" "$D/results" || true
done
echo "task $TASK done at $(date)"
