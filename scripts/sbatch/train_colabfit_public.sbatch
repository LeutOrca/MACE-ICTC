#!/bin/bash
#SBATCH --job-name=pub-train
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=1-5%1
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/train_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/train_%A_%a.err

# Public ColabFit PRB2019 training (array 1-5, serialized %1, one GPU):
#  1 = sr backbone (joint baseline)
#  2 = c6  module-level (frozen backbone residual)
#  3 = c6  whole-model   (joint + dispersion-lr)
#  4 = mbd module-level
#  5 = mbd whole-model

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/public/graphene-colabfit-PRB2019/splits
CKPT_DIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints
mkdir -p "$CKPT_DIR" "$PROJ/0-data/public/graphene-colabfit-PRB2019/logs"
cd "$PROJ"

TASK="$SLURM_ARRAY_TASK_ID"
SR_CKPT="$CKPT_DIR/model_sr.pth"
EPOCHS=10

# Explicit success check: merged H5 datasets must exist before training.
echo "=== pre-check data at $(date)"
if [ ! -f "$DATA/processed_train.h5" ] || [ ! -f "$DATA/processed_val.h5" ]; then
    echo "FATAL: missing processed_train.h5 / processed_val.h5"
    exit 1
fi
echo "pre-check OK"

COMMON=(
    --data-dir "$DATA"
    --channels 128 --lmax 2 --max-ell 2
    --num-interaction 2 --correlation 3
    --function-type bessel
    --product-backend ictd-bridge-u
    --max-radius 3.0
    --epochs $EPOCHS --batch-size 8
    --lr 1e-3 --min-lr 1e-6 --lr-scheduler plateau
    --energy-weight 1.0 --force-weight 10.0 --stress-weight 0.0
    --dtype float64 --device cuda
    --scaling rms_forces_scaling
    --log-interval 20 --num-workers 1
    --seed 0
)

case "$TASK" in
  1)
    echo "=== [1/5] short-range backbone (joint) ==="
    python scripts/train_graphene_dispersion.py \
        "${COMMON[@]}" --mode sr --protocol joint \
        --checkpoint "$SR_CKPT"
    ;;
  2)
    echo "=== [2/5] c6 module-level (frozen backbone) ==="
    python scripts/train_graphene_dispersion.py \
        "${COMMON[@]}" --mode c6 --protocol module \
        --backbone-checkpoint "$SR_CKPT" \
        --lr 3e-3 --epochs 10 \
        --checkpoint "$CKPT_DIR/model_c6_module.pth"
    ;;
  3)
    echo "=== [3/5] c6 whole-model (joint + dispersion-lr) ==="
    python scripts/train_graphene_dispersion.py \
        "${COMMON[@]}" --mode c6 --protocol joint \
        --backbone-checkpoint "$SR_CKPT" \
        --dispersion-lr 3e-3 \
        --checkpoint "$CKPT_DIR/model_c6_joint.pth"
    ;;
  4)
    echo "=== [4/5] mbd module-level (frozen backbone) ==="
    python scripts/train_graphene_dispersion.py \
        "${COMMON[@]}" --mode mbd --protocol module \
        --backbone-checkpoint "$SR_CKPT" \
        --lr 3e-3 --epochs 10 \
        --checkpoint "$CKPT_DIR/model_mbd_module.pth"
    ;;
  5)
    echo "=== [5/5] mbd whole-model (joint + dispersion-lr) ==="
    python scripts/train_graphene_dispersion.py \
        "${COMMON[@]}" --mode mbd --protocol joint \
        --backbone-checkpoint "$SR_CKPT" \
        --dispersion-lr 3e-3 \
        --checkpoint "$CKPT_DIR/model_mbd_joint.pth"
    ;;
esac
echo "Task $TASK done at $(date)"
