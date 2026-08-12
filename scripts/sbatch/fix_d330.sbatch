#!/bin/bash
#SBATCH --job-name=gr-fix-d330
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30GB
#SBATCH --time=10:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix330_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/fix330_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

echo "=== d = 3.3 A rerun at $(date) on $(hostname)"
python3 -u scripts/generate_graphene_flexscan_data.py \
    --data-dir "$DATA" --d-point 3.3 --n-proc 4
echo "d=3.3 done at $(date)"
