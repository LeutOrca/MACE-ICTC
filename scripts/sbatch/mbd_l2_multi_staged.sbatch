#!/bin/bash
#SBATCH --job-name=mbd-multi-s
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/mbd_l2_multi_staged_%j.out
#SBATCH --error=logs/mbd_l2_multi_staged_%j.err

# ============================================================
# MBD l=2 Stability Study: Multi-system STAGED training
# Phase 1: pre-train backbone (no MBD) 10 epochs
# Phase 2: resume with MBD enabled (finetune mode)
# EXPECTED: stable
# ============================================================

set -e
echo "Job started at $(date)"
echo "Node: $SLURM_NODELIST"

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc
nvidia-smi

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/0-data/real/md17-multi
STAGE1_DIR=$PROJ_ROOT/2-analysis/1-train/real/md17-multi/staged_stage1
STAGE2_DIR=$PROJ_ROOT/2-analysis/1-train/real/md17-multi/staged_stage2

mkdir -p $STAGE1_DIR $STAGE2_DIR/diagnostics $PROJ_ROOT/logs
cd $PROJ_ROOT

# ============================================================
# Stage 1: Pre-train backbone WITHOUT MBD (10 epochs)
# ============================================================
echo "=== Stage 1: Pre-training backbone (no MBD) ==="

python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 5.0 \
    --atomic-energy-keys "1,6,7,8" --atomic-energy-values "0.0,0.0,0.0,0.0" \
    --scaling no_scaling \
    --epochs 10 --batch-size 4 --lr 1e-3 --min-lr 1e-6 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 5 --num-workers 2 \
    --checkpoint $STAGE1_DIR/backbone.pth

echo "=== Stage 1 complete ==="

# ============================================================
# Stage 2: Resume with MBD enabled (20 epochs, finetune)
# ============================================================
echo "=== Stage 2: Fine-tuning with anisotropic MBD ==="

python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
    --mbd-operator-backend edge_sparse \
    --dispersion-slq-num-probes 4 --dispersion-slq-lanczos-steps 16 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 5.0 \
    --atomic-energy-keys "1,6,7,8" --atomic-energy-values "0.0,0.0,0.0,0.0" \
    --scaling no_scaling \
    --resume-checkpoint $STAGE1_DIR/backbone.pth --finetune \
    --epochs 20 --batch-size 4 --lr 1e-3 --min-lr 1e-6 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 5 --num-workers 2 \
    --checkpoint $STAGE2_DIR/model.pth \
    --diagnostics-dir $STAGE2_DIR/diagnostics

echo "=== Stage 2 complete at $(date) ==="
