#!/bin/bash
#SBATCH --job-name=ictc-switch-test
#SBATCH --partition=CPU-Cheng
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/cutoff-convergence-20260801/logs/switch_test_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/2-analysis/cutoff-convergence-20260801/logs/switch_test_%j.err

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc
PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
mkdir -p "$PROJ/2-analysis/cutoff-convergence-20260801/logs"
cd "$PROJ"
python scripts/check_dispersion_switching.py
