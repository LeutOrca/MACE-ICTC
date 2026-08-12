#!/bin/bash
# Resource header derived from ~/scripts/jdftx-gpu-A100.sh (reviewed 2026-07-31).
#SBATCH --job-name=md22-remote-fix
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-force/logs/model_eval_fixed_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/long-range-force/logs/model_eval_fixed_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA="$PROJ/0-data/real/md22-processed/AT-AT-CG-CG"
INPUT="$PROJ/2-analysis/long-range-force"
OUT="$INPUT/rerun-20260731-fixed-edges"

cd "$PROJ"
python scripts/evaluate_remote_force_models.py \
    --cases "$INPUT/remote_force_cases.extxyz" \
    --manifest "$INPUT/manifest.json" \
    --reference-forces "$INPUT/reference_forces.csv" \
    --reference-energies "$INPUT/reference_energies.csv" \
    --checkpoint short_range="$DATA/model_sr_only.pth" \
    --checkpoint pairwise_c6="$DATA/model_pairwise_c6.pth" \
    --checkpoint isotropic_mbd="$DATA/model_iso_mbd.pth" \
    --checkpoint anisotropic_mbd="$DATA/model_aniso_mbd.pth" \
    --output-dir "$OUT" \
    --device cuda
