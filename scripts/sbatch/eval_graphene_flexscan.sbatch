#!/bin/bash
#SBATCH --job-name=gr-eval
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/eval_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/eval_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/real/graphene-flexscan
cd "$PROJ"

# Explicit success check: all five training checkpoints must exist.
echo "=== pre-check checkpoints at $(date)"
MISSING=""
for ck in model_sr.pth model_c6_module.pth model_c6_joint.pth \
          model_mbd_module.pth model_mbd_joint.pth; do
    if [ ! -f "$DATA/checkpoints/$ck" ]; then MISSING="$MISSING $ck"; fi
done
if [ -n "$MISSING" ]; then
    echo "FATAL: missing checkpoints:$MISSING"
    exit 1
fi
echo "pre-check OK"

echo "=== interlayer flexible-scan evaluation at $(date)"
python -u scripts/evaluate_graphene_interlayer.py \
    --data-dir "$DATA" \
    --ckpt sr=$DATA/checkpoints/model_sr.pth \
    --ckpt c6_module=$DATA/checkpoints/model_c6_module.pth \
    --ckpt c6_joint=$DATA/checkpoints/model_c6_joint.pth \
    --ckpt mbd_module=$DATA/checkpoints/model_mbd_module.pth \
    --ckpt mbd_joint=$DATA/checkpoints/model_mbd_joint.pth \
    --out-json $DATA/graphene_interlayer_summary.json
echo "EVAL DONE at $(date)"
