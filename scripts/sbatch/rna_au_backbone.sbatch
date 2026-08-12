#!/bin/bash
#SBATCH --job-name=rna-au-bb
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/rna_au_backbone_%j.out
#SBATCH --error=logs/rna_au_backbone_%j.err

# ============================================================
# RNA-Au: Stage 1 - Pre-train backbone WITHOUT MBD
# Real CP2K DFT data, 778 atoms/frame, 1167 train frames
# ============================================================

set -e
echo "Job started at $(date)"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/00-test-data/rna-au
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/rna-au/backbone

mkdir -p $OUT_DIR $PROJ_ROOT/logs
cd $PROJ_ROOT

echo "=== RNA-Au Backbone (no MBD) ==="

python -m mace_ictc.cli.train \
    --data-dir $DATA_DIR \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 6.0 \
    --atomic-energy-keys "1,6,7,8,11,15,16,79" \
    --atomic-energy-values "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0" \
    --scaling no_scaling \
    --epochs 10 --batch-size 1 --lr 1e-3 --min-lr 1e-6 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 5 --num-workers 1 \
    --checkpoint $OUT_DIR/backbone.pth

echo "=== Done at $(date) ==="
