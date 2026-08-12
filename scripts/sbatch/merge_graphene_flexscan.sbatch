#!/bin/bash
#SBATCH --job-name=gr-merge
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30GB
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/merge_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/merge_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

# Explicit success check: all 10 generation outputs must exist before merging.
# (Submit with --dependency=afterany:<gen> so a failed gen shows a visible
# failure here instead of a silently-never-satisfied afterok dependency.)
echo "=== pre-check generation outputs at $(date)"
MISSING=""
for f in frames_d3.30.xyz frames_d3.60.xyz frames_d3.90.xyz frames_d4.20.xyz \
         frames_d4.50.xyz frames_d5.50.xyz frames_d6.50.xyz frames_d7.50.xyz \
         frames_d8.50.xyz frames_mono.xyz; do
    if [ ! -f "$DATA/$f" ]; then MISSING="$MISSING $f"; fi
done
if [ -n "$MISSING" ]; then
    echo "FATAL: missing generation outputs:$MISSING"
    exit 1
fi
echo "pre-check OK"

echo "=== merge + GFN2-xTB + H5 preprocessing at $(date)"
python3 -u scripts/generate_graphene_flexscan_data.py --data-dir "$DATA" --merge
echo "MERGED at $(date)"
