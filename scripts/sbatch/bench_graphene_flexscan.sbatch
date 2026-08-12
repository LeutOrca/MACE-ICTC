#!/bin/bash
#SBATCH --job-name=gr-bench
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=30GB
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/gen_graphene_bench_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/gen_graphene_bench_%j.err

set -euo pipefail
ulimit -s unlimited

source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc
export LD_LIBRARY_PATH=/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64:${LD_LIBRARY_PATH:-}

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
cd "$PROJ"

echo "Benchmark: 20 NVT steps at d=3.3 A, 16 OMP threads"
date
python3 -u scripts/generate_graphene_flexscan_data.py \
    --data-dir 0-data/real/graphene-flexscan \
    --d-point 3.3 \
    --nvt-steps 20 \
    --snapshot-every 4 \
    --n-proc 16
date
echo "BENCH DONE"
