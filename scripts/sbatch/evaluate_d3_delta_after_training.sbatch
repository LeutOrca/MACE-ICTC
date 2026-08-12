#!/bin/bash
#SBATCH --job-name=eval-d3delta
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/d3delta-v1/logs/eval_d3delta_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/d3delta-v1/logs/eval_d3delta_%j.err

set -euo pipefail
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
DATA=$PROJ/0-data/public/graphene-colabfit-PRB2019/d3delta-v1
CKPT=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints/d3delta-v1
TRAIN_JOB=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["c6_training_job_id"])' "$PAIR/post_full_submission.json")
cd "$PROJ"
python scripts/evaluate_d3_delta_models.py \
    --data-dir "$DATA" --checkpoint-dir "$CKPT" --training-job "$TRAIN_JOB" \
    --backbone-checkpoint "$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints/model_sr.pth" \
    --output "$DATA/acceptance_report.json"
sha256sum "$DATA/acceptance_report.json" > "$DATA/acceptance_report.json.sha256"
