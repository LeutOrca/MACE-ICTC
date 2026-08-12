#!/bin/bash
#SBATCH --job-name=gr-smear-smoke
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30GB
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/smoke_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/smoke_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

echo "=== smoke test d=3.3 smearing at $(date) on $(hostname)"
python3 -u scripts/generate_graphene_flexscan_data.py \
    --data-dir "$DATA" --d-point 3.3 --n-proc 4 --smearing-k 300 --smoke-test
echo "SMOKE OK at $(date)"
