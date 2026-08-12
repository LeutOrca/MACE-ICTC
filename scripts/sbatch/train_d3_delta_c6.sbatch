#!/bin/bash
#SBATCH --job-name=c6-d3delta
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=1-7%2
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/d3delta-v1/logs/c6_d3delta_%A_%a.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/d3delta-v1/logs/c6_d3delta_%A_%a.err

# Submit only after the full 110-point paired audit has passed and
# d3delta-v1/dataset_summary.json reports explicit 12 A dispersion edges.
set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA=$PROJ/0-data/public/graphene-colabfit-PRB2019/d3delta-v1
CKPT=$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints/d3delta-v1
mkdir -p "$DATA/logs" "$CKPT"
cd "$PROJ"

if [[ ! -f "$DATA/dataset_summary.json" ]]; then
    echo "Missing full D3-delta dataset summary; refusing to train." >&2
    exit 2
fi

TASK=$SLURM_ARRAY_TASK_ID
BASE="c6_d3delta_job${SLURM_ARRAY_JOB_ID}_task${TASK}"
COMMON=(--data-dir "$DATA" --train-prefix train77 --val-prefix heldout33
        --backbone-checkpoint "$PROJ/0-data/public/graphene-colabfit-PRB2019/checkpoints/model_sr.pth"
        --mode c6 --num-interaction 2 --correlation 3 --max-radius 3.0
        --dispersion-cutoff 12.0 --dispersion-switch-start 2.0
        --epochs 100 --batch-size 11 --lr 1e-3 --grad-clip 1.0
        --energy-weight 1.0 --force-weight 1.0 --c6-prior 20.0
        --device cuda --log-interval 5 --num-workers 1)

case "$TASK" in
  1) EXTRA=(--seed 0); LABEL=seed0 ;;
  2) EXTRA=(--seed 1); LABEL=seed1 ;;
  3) EXTRA=(--seed 2); LABEL=seed2 ;;
  4) EXTRA=(--seed 0 --shuffle-label); LABEL=shuffle ;;
  5) EXTRA=(--seed 0 --freeze-head); LABEL=fixed-prior ;;
  6) EXTRA=(--seed 0 --force-weight 0.0); LABEL=energy-only ;;
  7) EXTRA=(--seed 0 --disable-explicit-dispersion-edges); LABEL=no-long-edge ;;
  *) echo "Unknown task $TASK" >&2; exit 2 ;;
esac

OUT=$CKPT/${BASE}_${LABEL}.pth
python scripts/train_dispersion_d3_delta.py "${COMMON[@]}" "${EXTRA[@]}" --checkpoint "$OUT"
sha256sum "$OUT" > "$OUT.sha256"
echo "Task $TASK label=$LABEL completed at $(date --iso-8601=seconds): $OUT"
