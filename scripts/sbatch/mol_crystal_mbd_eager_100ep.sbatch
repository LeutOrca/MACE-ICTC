#!/bin/bash
#SBATCH --job-name=molc-mbd-e100
#SBATCH --partition=GPU-A100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90GB
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/mol_crystal_mbd_eager_100ep_%j.out
#SBATCH --error=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC/logs/mol_crystal_mbd_eager_100ep_%j.err
echo "Job started at $(date)"
source /public/home/sps-xia/bjxiao/miniconda3/etc/profile.d/conda.sh
conda activate ictc
PROJ_ROOT=/public/home/sps-xia/bjxiao/0625-mace-ictc/MACE-ICTC
DATA_DIR=$PROJ_ROOT/00-test-data/mol-crystals
BACKBONE=$PROJ_ROOT/2-analysis/1-train/real/mol-crystals/backbone/backbone.pth
OUT_DIR=$PROJ_ROOT/2-analysis/1-train/real/mol-crystals/mbd_eager_100ep
mkdir -p $OUT_DIR/diagnostics $PROJ_ROOT/logs
cd $PROJ_ROOT
python -m mace_ictc.cli.train_mbd_monitor \
    --data-dir $DATA_DIR --val-prefix val --seed 0 \
    --num-interaction 1 --lmax 2 --channels 32 --correlation 1 \
    --long-range-dispersion-mode mbd-slq --mbd-anisotropic \
    --mbd-operator-backend edge_sparse \
    --dispersion-slq-num-probes 4 --dispersion-slq-lanczos-steps 8 \
    --function-type bessel --num-basis 8 --polynomial-cutoff-p 6 --max-radius 5.0 \
    --atomic-energy-keys "1,6,8" --atomic-energy-values "0.0,0.0,0.0" \
    --scaling no_scaling \
    --resume-checkpoint $BACKBONE --finetune \
    --epochs 100 --batch-size 2 --lr 1e-4 --min-lr 1e-7 --lr-scheduler cosine \
    --dtype float64 --device cuda --loss smooth_l1 --loss-beta 0.5 \
    --energy-weight 1.0 --force-weight 10.0 --log-interval 20 --num-workers 1 \
    --checkpoint $OUT_DIR/model.pth --diagnostics-dir $OUT_DIR/diagnostics
echo "=== Done at $(date) ==="
