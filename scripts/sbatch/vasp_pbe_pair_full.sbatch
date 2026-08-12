#!/bin/bash
#SBATCH --job-name=pbe-pair-full
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB
#SBATCH --time=24:00:00
#SBATCH --array=1-110%4
#SBATCH --exclusive
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_full_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_full_%A_%a.err

# This file is staged in advance. Do not submit until audit_report.json has
# gate_pass=true. Completed nine-point audit entries are reused.
set -euo pipefail
ulimit -s unlimited

export LD_LIBRARY_PATH=/opt/vasp/hdf5-1.13.3-intel/lib:/opt/vasp/libaec-1.0.6-intel/lib:/opt/vasp/zlib-1.2.13/lib:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64
export PATH=/opt/vasp/vasp.6.4.1-intel/bin:/opt/intel/mpi/2021.8.0/bin:$PATH

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
python - "$PAIR/audit_report.json" <<'PY'
import json, sys
if not json.load(open(sys.argv[1])).get("gate_pass"):
    raise SystemExit("nine-point audit gate has not passed")
PY

NAME=$(awk -F, -v task="$SLURM_ARRAY_TASK_ID" 'NR > 1 && $1 == task {print $2}' "$PAIR/full_manifest.csv")
RUN=$PAIR/pbe-only/runs/$NAME
PBE_RESULT=$PAIR/pbe-only/results
DELTA_RESULT=$PAIR/delta/results
if [[ -f "$DELTA_RESULT/$NAME.json" ]]; then
    echo "Already complete: $NAME"
    exit 0
fi
cd "$RUN"
if [[ -e OUTCAR || -e OSZICAR ]]; then
    echo "Partial output exists for $NAME; refusing to overwrite." >&2
    exit 3
fi
mpiexec.hydra -np 4 vasp_std_intel > stdout 2>&1
/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python \
    "$PROJ/scripts/parse_pbe_pair.py" \
    --run-dir "$RUN" --pbe-result-dir "$PBE_RESULT" --delta-result-dir "$DELTA_RESULT"
echo "Completed $NAME at $(date --iso-8601=seconds)"
