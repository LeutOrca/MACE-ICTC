#!/bin/bash
#SBATCH --job-name=gen-crystals
#SBATCH --partition=CPU-AMD
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30GB
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/gen_crystals_%j.out
#SBATCH --error=logs/gen_crystals_%j.err

echo "Job started at $(date)"
echo "Node: $SLURM_NODELIST"

CONDA_BASE=/public/home/sps-xia/bjxiao/miniconda3
source $CONDA_BASE/etc/profile.d/conda.sh
conda activate ictc

PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
mkdir -p $PROJ_ROOT/logs
cd $PROJ_ROOT

echo "Generating molecular crystal data..."
python3 -u scripts/generate_crystal_data.py \
    --data-dir 00-test-data/mol-crystals \
    --n-steps 600 --n-train-per 48 --n-val-per 12 \
    --sample-every 10 --max-radius 5.0

RET=$?
echo "Exit code: $RET"
echo "Done at $(date)"
exit $RET