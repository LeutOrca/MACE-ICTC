#!/bin/bash
#SBATCH --job-name=build-d3delta
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/build_d3delta_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired/logs/build_d3delta_%j.err

set -euo pipefail

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
REF=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
PAIR=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired
OUT=$PROJ/0-data/public/graphene-colabfit-PRB2019/d3delta-v1
PY=/public/home/sps-xia/bjxiao/miniconda3/envs/ictc/bin/python
cd "$PROJ"

$PY scripts/build_d3_delta_dataset.py \
    --paired-dir "$PAIR" --reference-dir "$REF" --output "$OUT" \
    --regular-cutoff 3.0 --dispersion-cutoff 12.0 --expect-count 110

(
    cd "$OUT"
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)
echo "D3DELTA_DATASET_READY=$OUT"
