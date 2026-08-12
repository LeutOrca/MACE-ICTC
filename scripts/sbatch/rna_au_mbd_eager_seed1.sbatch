#!/bin/bash
#SBATCH --job-name=rna-mbd-e-s1
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/rna_au_mbd_eager_seed1_%j.out
#SBATCH --error=logs/rna_au_mbd_eager_seed1_%j.err

# ============================================================
# RNA-Au: Joint MBD 100-epoch (EAGER mode, seed=1)
# Alternate seed to test initialization sensitivity
# ============================================================

set -e
echo "Job started at $(date)"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/00-test-data/rna-au
BACKBONE=$PROJ_ROOT/2-analysis/1-train/real/rna-au/backbone/backbone.pth
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/rna-au/mbd_eager_seed1

mkdir -p $OUT_DIR/diagnostics $PROJ_ROOT/logs
cd $PROJ_ROOT

echo "=== RNA-Au MBD 100-epoch Eager (seed=1) ==="

python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR --val-prefix valid \
    --seed 1 \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
    --mbd-operator-backend edge_sparse \
    --dispersion-slq-num-probes 4 --dispersion-slq-lanczos-steps 8 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 6.0 \
    --atomic-energy-keys "1,6,7,8,11,15,16,79" \
    --atomic-energy-values "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0" \
    --scaling no_scaling \
    --resume-checkpoint $BACKBONE --finetune \
    --epochs 100 --batch-size 1 --lr 1e-4 --min-lr 1e-7 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 50 --num-workers 1 \
    --checkpoint $OUT_DIR/model.pth \
    --diagnostics-dir $OUT_DIR/diagnostics

echo "=== Done at $(date) ==="
