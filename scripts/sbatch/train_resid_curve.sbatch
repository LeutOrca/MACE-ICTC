#!/bin/bash
#SBATCH --job-name=resid-train
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=1-5%2
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/resid_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/resid_%A_%a.err

# Residual-curve dispersion training on VASP PBE+D3 data (train77 = src00-06).
#  1-3 : learned C6 head, seeds 0/1/2
#  4   : shuffle-label control (labels permuted -> must NOT learn)
#  5   : fixed-C6-prior control (head frozen at C6=20 prior, only s6 trained)

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
D=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
CKPT=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints
cd "$PROJ"

TASK=$SLURM_ARRAY_TASK_ID

COMMON=(--data-dir "$D" --mode c6 --train-prefix train77 --val-prefix heldout33
        --backbone-checkpoint "$CKPT/model_sr.pth"
        --num-interaction 2 --correlation 3 --max-radius 3.0
        --dispersion-cutoff 12.0 --dispersion-switch-start 2.0
        --epochs 100 --batch-size 11 --lr 1e-3 --grad-clip 1.0
        --energy-weight 1.0 --force-weight 0.0 --c6-prior 20.0
        --device cuda --log-interval 5 --num-workers 1)

case "$TASK" in
  1) python scripts/train_dispersion_residual.py "${COMMON[@]}" --seed 0 \
       --checkpoint "$CKPT/model_c6_resid2_s0.pth" ;;
  2) python scripts/train_dispersion_residual.py "${COMMON[@]}" --seed 1 \
       --checkpoint "$CKPT/model_c6_resid2_s1.pth" ;;
  3) python scripts/train_dispersion_residual.py "${COMMON[@]}" --seed 2 \
       --checkpoint "$CKPT/model_c6_resid2_s2.pth" ;;
  4) python scripts/train_dispersion_residual.py "${COMMON[@]}" --seed 0 --shuffle-label \
       --checkpoint "$CKPT/model_c6_resid_shuffle.pth" ;;
  5) python scripts/train_dispersion_residual.py "${COMMON[@]}" --seed 0 --freeze-head \
       --checkpoint "$CKPT/model_c6_resid_fixed.pth" ;;
esac
echo "Task $TASK done at $(date)"
