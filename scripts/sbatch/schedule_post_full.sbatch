#!/bin/bash
#SBATCH --job-name=schedule-d3delta
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1GB
#SBATCH --time=00:10:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/schedule_d3delta_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/schedule_d3delta_%j.err

# Runs after the nine-point gate job. The gate job has already submitted the
# full 110-point array and written full_submission.json.
set -euo pipefail

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
PY=/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python
cd "$PROJ"

FULL_JOB=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["full_job_id"])' "$PAIR/full_submission.json")
BUILD_JOB=$(sbatch --parsable --dependency=afterany:"$FULL_JOB" scripts/sbatch/build_d3_delta_after_full.sbatch)
TRAIN_JOB=$(sbatch --parsable --dependency=afterok:"$BUILD_JOB" scripts/sbatch/train_d3_delta_c6.sbatch)
EVAL_JOB=$(sbatch --parsable --dependency=afterany:"$TRAIN_JOB" scripts/sbatch/evaluate_d3_delta_after_training.sbatch)

$PY - "$PAIR/post_full_submission.json" "$FULL_JOB" "$BUILD_JOB" "$TRAIN_JOB" "$EVAL_JOB" "$SLURM_JOB_ID" <<'PY'
import json, sys
from datetime import datetime, timezone
json.dump({
    "schema": "mace-ictc-d3delta-chain-v1",
    "full_pbe_job_id": sys.argv[2],
    "dataset_build_job_id": sys.argv[3],
    "c6_training_job_id": sys.argv[4],
    "evaluation_job_id": sys.argv[5],
    "scheduler_job_id": sys.argv[6],
    "submitted_utc": datetime.now(timezone.utc).isoformat(),
}, open(sys.argv[1], "w"), indent=2)
open(sys.argv[1], "a").write("\n")
PY
echo "CHAIN full=$FULL_JOB build=$BUILD_JOB train=$TRAIN_JOB eval=$EVAL_JOB"
