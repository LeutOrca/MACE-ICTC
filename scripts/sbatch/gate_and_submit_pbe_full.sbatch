#!/bin/bash
#SBATCH --job-name=pbe-pair-gate
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2GB
#SBATCH --time=00:20:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_gate_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/pbe_gate_%j.err

# Submit this job with --dependency=afterany:<nine-point-array-job>.
# evaluate_pbe_pair_audit.py exits nonzero on any failed gate, so set -e blocks
# both full input preparation and full production submission.
set -euo pipefail

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
REF=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
PY=/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python
cd "$PROJ"

$PY scripts/evaluate_pbe_pair_audit.py \
    --delta-dir "$PAIR/delta/results" \
    --output "$PAIR/audit_report.json"

$PY scripts/prepare_pbe_pair_audit.py \
    --scope full --reference "$REF" --output "$PAIR"
sha256sum "$PAIR/full_manifest.csv" "$PAIR/full_manifest.json" > "$PAIR/full_manifest.sha256"

FULL_JOB=$(sbatch --parsable scripts/sbatch/vasp_pbe_pair_full.sbatch)
$PY - "$PAIR/full_submission.json" "$FULL_JOB" "$SLURM_JOB_ID" <<'PY'
import json, sys
from datetime import datetime, timezone
json.dump({
    "schema": "mace-ictc-pbe-full-submission-v1",
    "full_job_id": sys.argv[2],
    "gate_job_id": sys.argv[3],
    "submitted_utc": datetime.now(timezone.utc).isoformat(),
}, open(sys.argv[1], "w"), indent=2)
open(sys.argv[1], "a").write("\n")
PY
echo "AUDIT_GATE_PASS full_job_id=$FULL_JOB"
