#!/bin/bash
#SBATCH --job-name=gr-gen
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30GB
#SBATCH --time=10:00:00
#SBATCH --array=1-10%3
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/gen_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/gen_%A_%a.err

# Array task -> d point (or monolayer):
#  1..9 : d = 3.3 3.6 3.9 4.2 | 4.5 | 5.5 6.5 7.5 | 8.5
#  10   : monolayer flexible frames
# AMD nodes use the oneapi layout: mpiexec + libiomp5 live under
# /opt/intel/oneapi/... The generator auto-detects the mpiexec path and
# LD_LIBRARY_PATH (see run_cp2k in generate_graphene_flexscan_data.py).

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
mkdir -p "$DATA/logs"
cd "$PROJ"

TASK="$SLURM_ARRAY_TASK_ID"
DS="3.3 3.6 3.9 4.2 4.5 5.5 6.5 7.5 8.5"

if [ "$TASK" -le 9 ]; then
    D=$(echo $DS | cut -d' ' -f$TASK)
    echo "=== d = $D A (task $TASK) at $(date) on $(hostname)"
    python3 -u scripts/generate_graphene_flexscan_data.py \
        --data-dir "$DATA" --d-point "$D" --n-proc 4
else
    echo "=== monolayer (task $TASK) at $(date) on $(hostname)"
    python3 -u scripts/generate_graphene_flexscan_data.py \
        --data-dir "$DATA" --mono-only --n-proc 4
fi
echo "Task $TASK done at $(date)"
