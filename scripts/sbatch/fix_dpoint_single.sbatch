#!/bin/bash
#SBATCH --job-name=gr-fix
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30GB
#SBATCH --time=10:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix_%A.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix_%A.err

# Usage: sbatch --export=ALL,D_POINT=3.3 fix_dpoint_single.sbatch
# Single-job variant (SLURM array dependencies are unreliable on this cluster).

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

D="${D_POINT:?D_POINT not set}"
SMK="${SMK:-300}"

echo "=== d = $D A rerun with smearing ${SMK} K at $(date) on $(hostname)"
python3 -u scripts/generate_graphene_flexscan_data.py \
    --data-dir "$DATA" --d-point "$D" --n-proc 4 --smearing-k "$SMK"
echo "d=$D done at $(date)"
