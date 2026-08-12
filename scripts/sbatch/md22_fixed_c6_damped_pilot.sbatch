#!/bin/bash
# SBATCH resource header derived from ~/scripts/jdftx-gpu-A100.sh
#SBATCH --job-name=md22-c6-damped
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/fixed-c6-damped-pilot-20260731/logs/train_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/fixed-c6-damped-pilot-20260731/logs/train_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/md22-processed/AT-AT-CG-CG
OUT=$PROJ/2-analysis/fixed-c6-damped-pilot-20260731
mkdir -p "$OUT/logs"
cd "$PROJ"

python scripts/train_fixed_dispersion_pilot.py \
    --pairwise-c6-init 10000.0 \
    --pairwise-r0-init 4.0 \
    --data-dir "$DATA" --val-prefix valid \
    --channels 128 --lmax 2 --max-ell 2 \
    --num-interaction 2 --correlation 3 \
    --function-type bessel --product-backend ictd-bridge-u \
    --epochs 5 --batch-size 8 \
    --lr 1e-4 --min-lr 1e-6 --lr-scheduler plateau \
    --energy-weight 1.0 --force-weight 10.0 --stress-weight 0.0 \
    --ema-decay 0.999 \
    --dtype float64 --device cuda \
    --scaling rms_forces_scaling \
    --log-interval 50 --num-workers 1 \
    --long-range-dispersion-mode pairwise-c6 \
    --dispersion-cutoff 8.0 \
    --resume-checkpoint "$DATA/model_sr_only.pth" \
    --finetune \
    --checkpoint "$OUT/model_fixed_c6.pth"
