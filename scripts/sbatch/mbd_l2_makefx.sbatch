#!/bin/bash
#SBATCH --job-name=mbd-l2-mkfx
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/mbd_l2_makefx_%j.out
#SBATCH --error=logs/mbd_l2_makefx_%j.err

# ============================================================
# MBD l=2 Stability Study: make_fx mode
# Single-interaction, lmax=2, anisotropic MBD
# ============================================================

set -e

echo "Job started at $(date)"
echo "Node: $SLURM_NODELIST"
echo "Job ID: $SLURM_JOB_ID"

# Environment
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

# GPU info
nvidia-smi

# Project paths
PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/0-data/real/md17-benzene
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/md17-benzene/makefx

mkdir -p $OUT_DIR/diagnostics
mkdir -p $PROJ_ROOT/logs

cd $PROJ_ROOT

echo "=== Training: make_fx mode, single interaction, anisotropic MBD ==="

python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR \
    --num-interaction 1 \
    --lmax 2 \
    --channels 32 \
    --correlation 1 \
    --long-range-dispersion-mode mbd-slq \
    --mbd-anisotropic \
    --mbd-operator-backend edge_sparse \
    --dispersion-slq-num-probes 4 \
    --dispersion-slq-lanczos-steps 16 \
    --function-type bessel \
    --num-basis 8 \
    --polynomial-cutoff-p 6 \
    --max-radius 5.0 \
    --atomic-energy-keys "1,6" \
    --atomic-energy-values "0.0,0.0" \
    --scaling no_scaling \
    --epochs 20 \
    --batch-size 4 \
    --lr 1e-3 \
    --min-lr 1e-6 \
    --lr-scheduler cosine \
    --dtype float64 \
    --device cuda \
    --loss smooth_l1 \
    --loss-beta 0.5 \
    --energy-weight 1.0 \
    --force-weight 10.0 \
    --train-makefx-compile \
    --makefx-buckets 4 \
    --log-interval 5 \
    --num-workers 2 \
    --checkpoint $OUT_DIR/model.pth \
    --diagnostics-dir $OUT_DIR/diagnostics

echo "=== Training complete at $(date) ==="
