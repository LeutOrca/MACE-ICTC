#!/bin/bash
#SBATCH --partition=CPU-INT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60GB
#SBATCH --time=00:25:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/thr_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/logs/thr_%j.err
ulimit -s unlimited
export LD_LIBRARY_PATH=/opt/intel/compiler/2023.0.0/linux/compiler/lib/intel64_lin:/opt/intel/mkl/2023.0.0/lib/intel64:/opt/intel/mpi/2021.8.0/lib/release:/opt/intel/mpi/2021.8.0/lib:${LD_LIBRARY_PATH:-}
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
D=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/0-data/real/graphene-flexscan/threadtest
cd $D
echo "host=$(hostname) nproc=$(nproc) OMP=$OMP_NUM_THREADS"
/opt/intel/mpi/2021.8.0/bin/mpiexec -np 4 /opt/cp2k/cp2k-2024.2/exe/local/cp2k.psmp -i gr.inp > $D/out.log 2>&1 &
PID=$!
sleep 100
echo "--- ps during run:"
ps -o pcpu,nlwp,comm -p $PID | head -2
ps -o pcpu,nlwp,comm -C cp2k.psmp | head -5
wait $PID
echo "exit=$?"
grep -c "ENERGY|" $D/out.log
grep "OMP:\|MPI: Number" $D/out.log | head -4
