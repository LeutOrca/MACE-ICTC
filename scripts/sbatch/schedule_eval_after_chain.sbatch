#!/bin/bash
#SBATCH --job-name=schedule-d3eval
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1GB
#SBATCH --time=00:10:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/schedule_d3eval_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/schedule_d3eval_%j.err

# Compatibility scheduler for an already-submitted post-gate scheduler. It
# starts only after post_full_submission.json exists.
set -euo pipefail
PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
PY=/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python
cd "$PROJ"
TRAIN_JOB=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["c6_training_job_id"])' "$PAIR/post_full_submission.json")
EVAL_JOB=$(sbatch --parsable --dependency=afterany:"$TRAIN_JOB" scripts/sbatch/evaluate_d3_delta_after_training.sbatch)
$PY - "$PAIR/evaluation_submission.json" "$TRAIN_JOB" "$EVAL_JOB" "$SLURM_JOB_ID" <<'PY'
import json, sys
from datetime import datetime, timezone
json.dump({
    "schema": "mace-ictc-d3delta-evaluation-submission-v1",
    "training_job_id": sys.argv[2],
    "evaluation_job_id": sys.argv[3],
    "scheduler_job_id": sys.argv[4],
    "submitted_utc": datetime.now(timezone.utc).isoformat(),
}, open(sys.argv[1], "w"), indent=2)
open(sys.argv[1], "a").write("\n")
PY
echo "EVALUATION_SCHEDULED train=$TRAIN_JOB eval=$EVAL_JOB"
