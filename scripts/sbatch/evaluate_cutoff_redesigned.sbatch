#!/bin/bash
#SBATCH --job-name=md22-c6-inner
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/cutoff-convergence-redesigned-20260801-rerun/logs/cutoff_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/cutoff-convergence-redesigned-20260801-rerun/logs/cutoff_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA="$PROJ/0-data/real/md22-processed/AT-AT-CG-CG"
PILOT="$PROJ/2-analysis/fixed-c6-damped-pilot-20260731"
REMOTE="$PROJ/2-analysis/long-range-force-redesigned-20260801"
OUT="$PROJ/2-analysis/cutoff-convergence-redesigned-20260801-rerun"
mkdir -p "$OUT/logs"
cd "$PROJ"
python scripts/evaluate_cutoff_convergence.py \
  --checkpoint "$PILOT/model_fixed_c6.pth" \
  --data-dir "$DATA" \
  --cases "$REMOTE/remote_force_cases.extxyz" \
  --manifest "$REMOTE/manifest.json" \
  --reference-forces "$REMOTE/reference_forces.csv" \
  --output-dir "$OUT" \
  --device cuda \
  --batch-size 8
