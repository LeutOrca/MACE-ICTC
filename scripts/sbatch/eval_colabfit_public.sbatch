#!/bin/bash
#SBATCH --job-name=pub-eval
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/eval_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/logs/eval_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/public/graphene-colabfit-PRB2019/splits
CKPT_DIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints
cd "$PROJ"

# Explicit success check: all five training checkpoints must exist.
echo "=== pre-check checkpoints at $(date)"
MISSING=""
for ck in model_sr.pth model_c6_module.pth model_c6_joint.pth \
          model_mbd_module.pth model_mbd_joint.pth; do
    if [ ! -f "$CKPT_DIR/$ck" ]; then MISSING="$MISSING $ck"; fi
done
if [ -n "$MISSING" ]; then
    echo "FATAL: missing checkpoints:$MISSING"
    exit 1
fi
echo "pre-check OK"

echo "=== ColabFit public-data evaluation at $(date)"
python -u scripts/evaluate_graphene_interlayer.py \
    --data-dir "$DATA" \
    --channels 128 --num-interaction 2 --correlation 3 \
    --ckpt sr=$CKPT_DIR/model_sr.pth \
    --ckpt c6_module=$CKPT_DIR/model_c6_module.pth \
    --ckpt c6_joint=$CKPT_DIR/model_c6_joint.pth \
    --ckpt mbd_module=$CKPT_DIR/model_mbd_module.pth \
    --ckpt mbd_joint=$CKPT_DIR/model_mbd_joint.pth \
    --out-json $PROJ/0-data/public/graphene-colabfit-PRB2019/graphene_interlayer_summary.json
echo "EVAL DONE at $(date)"
