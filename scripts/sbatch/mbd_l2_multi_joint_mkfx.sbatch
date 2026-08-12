#!/bin/bash
#SBATCH --job-name=mbd-multi-m
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/mbd_l2_multi_joint_mkfx_%j.out
#SBATCH --error=logs/mbd_l2_multi_joint_mkfx_%j.err

# ============================================================
# MBD l=2 Stability Study: Multi-system JOINT training (make_fx)
# Same as joint but with make_fx compile acceleration
# ============================================================

set -e
echo "Job started at $(date)"
echo "Node: $SLURM_NODELIST"

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc
nvidia-smi

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/0-data/real/md17-multi
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/md17-multi/joint_makefx

mkdir -p $OUT_DIR/diagnostics $PROJ_ROOT/logs
cd $PROJ_ROOT

echo "=== Multi-system JOINT training (make_fx + MBD) ==="

python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
    --mbd-operator-backend edge_sparse \
    --dispersion-slq-num-probes 4 --dispersion-slq-lanczos-steps 16 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 5.0 \
    --atomic-energy-keys "1,6,7,8" --atomic-energy-values "0.0,0.0,0.0,0.0" \
    --scaling no_scaling \
    --train-makefx-compile --makefx-buckets 4 \
    --epochs 30 --batch-size 4 --lr 1e-3 --min-lr 1e-6 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 5 --num-workers 2 \
    --checkpoint $OUT_DIR/model.pth \
    --diagnostics-dir $OUT_DIR/diagnostics

echo "=== Done at $(date) ==="
