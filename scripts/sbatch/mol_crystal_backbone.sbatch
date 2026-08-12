#!/bin/bash
#SBATCH --job-name=mol-xtl-bb
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/mol_crystal_backbone_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/mol_crystal_backbone_%j.err

# ============================================================
# Molecular Crystal MBD Study: Stage 1 - Backbone (no MBD)
# 5 crystal systems, GFN2-xTB data, ~300 frames
# ============================================================

echo "Job started at $(date)"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/00-test-data/mol-crystals
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/mol-crystals/backbone

mkdir -p $OUT_DIR $PROJ_ROOT/logs
cd $PROJ_ROOT

echo "=== Molecular Crystal Backbone (no MBD) ==="

python -m mace_ictc.cli.train \
    --data-dir $DATA_DIR --val-prefix valid \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 5.0 \
    --atomic-energy-keys "1,6,8" \
    --atomic-energy-values "0.0,0.0,0.0" \
    --scaling no_scaling \
    --epochs 10 --batch-size 2 --lr 1e-3 --min-lr 1e-6 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 5 --num-workers 1 \
    --checkpoint $OUT_DIR/backbone.pth

echo "=== Done at $(date) ==="
