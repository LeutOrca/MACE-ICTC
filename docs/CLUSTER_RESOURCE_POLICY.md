# Cluster resource policy

All Slurm submission scripts in this project must be derived from the administrator-maintained templates under `~/scripts` (a symlink to `/app/scripts`). Do not infer partition resources from older project scripts.

## GPU-A100 single-GPU Python training

For PyTorch/MACE training and exact-spectrum analysis, derive the scheduler header from `~/scripts/jdftx-gpu-A100.sh` or the equivalent generic single-GPU A100 template:

```bash
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
```

The administrator template states that memory per A100 GPU must not exceed 90GB. Set the wall time and log paths for the specific workload. Do not pin a node unless the administrator template or cluster operator requires it.

Runtime setup inherited from the template where applicable:

```bash
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited
```

Application modules from VASP/JDFTx/LAMMPS templates must not be copied into Python jobs. Python jobs should retain the administrator scheduler resources but activate the project Conda environment.

## DFT and VASP: GPU-A100 only

All DFT and electronic-structure solver calculations in this project run only on `GPU-A100`. This rule covers smoke tests, numerical-convergence sweeps, static calculations, relaxations, AIMD, NEB, and production arrays. CPU partitions are not a fallback for a DFT executable.

VASP jobs must derive from the current `~/scripts/vasp-A100-GPU.sh` execution contract:

```bash
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

module load vasp-nvidia
vaspexe=vasp_std_nvidia
```

The default is one node, one GPU, one task, and eight CPUs per VASP calculation. Arrays must use at most `%3`, and all running or dependency-released A100 work for the user must remain within the global three-node cap.

Reuse the administrator template's resource, module, MPI, and launcher logic only. Do not reuse its working-directory copy, archive, transfer, symlink, or deletion tail. Before production, run one representative A100 smoke and freeze the VASP, MPI, VASPKIT, module/template, POTCAR, and input hashes. If the GPU build or smoke is incompatible, stop and report instead of changing to a CPU partition.

Older project files using `vasp_std_intel`, `vasp-intel-CPU.sh`, `CPU-INT`, or `CPU-AMD` for VASP are historical records and must not be copied into a new submission.

## CPU-only utility jobs

Use `CPU-AMD` by default for preprocessing, graph construction, statistics, packaging, release gates, and post-processing. These jobs must not launch DFT or another electronic-structure solver. `CPU-INT` is permitted only for a lightweight Python/HDF5/hash task that the user explicitly authorizes after a partition-specific compatibility smoke; it is not a general fallback.

## LAMMPS exception

Native LAMMPS A100 runs must derive from `~/scripts/lammps-GPU-A100.sh`, whose current memory request is 30GB:

```bash
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30GB
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
```

## Required review for future scripts

Before creating or changing any Slurm script:

1. re-read the relevant file under `~/scripts`;
2. record the source template in a comment near the top of the script;
3. copy the scheduler resource directives from that template;
4. change only job-specific fields such as job name, wall time, logs, environment and command;
5. run `bash -n` before submission.
