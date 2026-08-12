#!/bin/bash
# SBATCH resource header derived from ~/scripts/jdftx-gpu-A100.sh
#SBATCH --job-name=md22-lr-cal
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-head-calibration-20260731/logs/cal_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-head-calibration-20260731/logs/cal_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/md22-processed/AT-AT-CG-CG
REMOTE=$PROJ/2-analysis/long-range-force
OUT=$PROJ/2-analysis/long-range-head-calibration-20260731
mkdir -p "$OUT/logs"
cd "$PROJ"

python scripts/calibrate_long_range_heads.py \
    --checkpoint "pairwise_c6=$DATA/model_pairwise_c6.pth" \
    --checkpoint "isotropic_mbd=$DATA/model_iso_mbd.pth" \
    --cases "$REMOTE/remote_force_cases.extxyz" \
    --manifest "$REMOTE/manifest.json" \
    --reference-forces "$REMOTE/reference_forces.csv" \
    --output-dir "$OUT" \
    --device cuda
