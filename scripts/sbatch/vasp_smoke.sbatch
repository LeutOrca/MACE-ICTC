#!/bin/bash
#SBATCH --job-name=vasp-smoke
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_smoke_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/public/graphene-colabfit-PRB2019/vasp-residual/logs/vasp_smoke_%j.err

set -euo pipefail
ulimit -s unlimited

export LD_LIBRARY_PATH=/opt/vasp/hdf5-1.13.3-intel/lib:/opt/vasp/libaec-1.0.6-intel/lib:/opt/vasp/zlib-1.2.13/lib:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64
export PATH=/opt/vasp/vasp.6.4.1-intel/bin:/opt/intel/mpi/2021.8.0/bin:$PATH

PROJ=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
D=$PROJ/0-data/public/graphene-colabfit-PRB2019/vasp-residual
mkdir -p "$D/logs"
cd "$D/runs/src00_sep05.0"

echo "=== VASP smoke: src00_sep05.0 at $(date) on $(hostname) ($SLURM_JOB_CPUS_PER_NODE cores)"
mpiexec.hydra -np 4 vasp_std_intel > stdout 2>&1 || true
echo "=== done at $(date)"
