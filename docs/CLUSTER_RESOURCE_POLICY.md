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
