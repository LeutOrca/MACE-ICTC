#!/bin/bash
#SBATCH --job-name=pbe-pair-audit
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=24:00:00
#SBATCH --array=1-9%3
#SBATCH --exclusive
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_audit_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_audit_%A_%a.err

set -euo pipefail
ulimit -s unlimited

export LD_LIBRARY_PATH=/opt/vasp/hdf5-1.13.3-intel/lib:/opt/vasp/libaec-1.0.6-intel/lib:/opt/vasp/zlib-1.2.13/lib:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64
export PATH=/opt/vasp/vasp.6.4.1-intel/bin:/opt/intel/mpi/2021.8.0/bin:$PATH

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
NAME=$(awk -F, -v task="$SLURM_ARRAY_TASK_ID" 'NR > 1 && $1 == task {print $2}' "$PAIR/audit_manifest.csv")
if [[ -z "$NAME" ]]; then
    echo "No manifest row for task $SLURM_ARRAY_TASK_ID" >&2
    exit 2
fi

RUN=$PAIR/pbe-only/runs/$NAME
PBE_RESULT=$PAIR/pbe-only/results
DELTA_RESULT=$PAIR/delta/results
echo "[$(date --iso-8601=seconds)] task=$SLURM_ARRAY_TASK_ID name=$NAME host=$(hostname)"
cd "$RUN"

if [[ -e OUTCAR || -e OSZICAR ]]; then
    echo "Existing VASP outputs found; refusing to overwrite. Parse or archive them explicitly." >&2
    exit 3
fi
mpiexec.hydra -np 4 vasp_std_intel > stdout 2>&1
/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python \
    "$PROJ/scripts/parse_pbe_pair.py" \
    --run-dir "$RUN" --pbe-result-dir "$PBE_RESULT" --delta-result-dir "$DELTA_RESULT"
echo "[$(date --iso-8601=seconds)] completed name=$NAME"
