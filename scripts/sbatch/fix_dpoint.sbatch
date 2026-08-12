#!/bin/bash
#SBATCH --job-name=gr-fix
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30GB
#SBATCH --time=10:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix_%A_%a.err

# Usage: sbatch --array=... --export=ALL,SMK=300 fix_dpoint.sbatch
# Array task -> d point:
#  1=3.3 2=3.6 3=3.9 (short-spacing points needing Fermi smearing)
# SMK: smearing electronic temperature (K), default 300

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

TASK="$SLURM_ARRAY_TASK_ID"
SMK="${SMK:-300}"
D=$(echo "3.3 3.6 3.9" | cut -d' ' -f$TASK)

echo "=== d = $D A rerun with smearing ${SMK} K (task $TASK) at $(date) on $(hostname)"
python3 -u scripts/generate_graphene_flexscan_data.py \
    --data-dir "$DATA" --d-point "$D" --n-proc 4 --smearing-k "$SMK"
echo "d=$D done at $(date)"
