#!/bin/bash
#SBATCH --job-name=pub-disp-c4
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=1-2%1
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/resid_c4_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/resid_c4_%A_%a.err

# C4-only residual-label dispersion training (pure interlayer-force signal):
#  1 = c6 residual (C4 static scan points)
#  2 = mbd residual
# Force-only residual loss (energy constant offset carries no dispersion info).

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/public/graphene-colabfit-PRB2019/splits
CKPT_DIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints
cd "$PROJ"

TASK="$SLURM_ARRAY_TASK_ID"

echo "=== pre-check at $(date)"
if [ ! -f "$DATA/processed_train_c4.h5" ] || [ ! -f "$CKPT_DIR/model_sr.pth" ]; then
    echo "FATAL: missing C4 data or backbone checkpoint"
    exit 1
fi
echo "pre-check OK"

case "$TASK" in
  1)
    echo "=== [1/2] c6 residual (C4 only) ==="
    python scripts/train_dispersion_residual.py \
        --data-dir "$DATA" --mode c6 \
        --train-prefix train_c4_nz --val-prefix val_c4 \
        --backbone-checkpoint "$CKPT_DIR/model_sr.pth" \
        --num-interaction 2 --correlation 3 --max-radius 3.0 \
        --epochs 20 --batch-size 16 --lr 3e-3 \
        --energy-weight 1.0 --force-weight 0.0 \
        --device cuda --log-interval 10 --num-workers 1 \
        --checkpoint "$CKPT_DIR/model_c6_residual_c4.pth"
    ;;
  2)
    echo "=== [2/2] mbd residual (C4 only) ==="
    python scripts/train_dispersion_residual.py \
        --data-dir "$DATA" --mode mbd \
        --train-prefix train_c4_nz --val-prefix val_c4 \
        --backbone-checkpoint "$CKPT_DIR/model_sr.pth" \
        --num-interaction 2 --correlation 3 --max-radius 3.0 \
        --epochs 20 --batch-size 16 --lr 3e-3 \
        --energy-weight 1.0 --force-weight 0.0 \
        --device cuda --log-interval 10 --num-workers 1 \
        --checkpoint "$CKPT_DIR/model_mbd_residual_c4.pth"
    ;;
esac
echo "Task $TASK done at $(date)"
