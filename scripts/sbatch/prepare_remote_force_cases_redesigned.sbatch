#!/bin/bash
#SBATCH --job-name=md22-remote-inner
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-force-redesigned-20260801/logs/reference_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-force-redesigned-20260801/logs/reference_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
OUT="$PROJ/2-analysis/long-range-force-redesigned-20260801"
mkdir -p "$OUT/logs"
cd "$PROJ"
python scripts/prepare_remote_force_cases.py \
  --system AT-AT-CG-CG="$PROJ/0-data/real/md22-processed/AT-AT-CG-CG/test.xyz" \
  --system AT-AT="$PROJ/0-data/real/md22/md22_AT-AT.xyz" \
  --frames-per-system 3 \
  --near-gap 6.5 \
  --far-gap 7.5 \
  --short-cutoff 6.0 \
  --rotation-degrees 90 \
  --run-reference \
  --output-dir "$OUT"
