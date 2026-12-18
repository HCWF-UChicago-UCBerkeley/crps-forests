#!/bin/bash
# Profile the old and new CRPS forests. Fill in the account and partition,
# then submit from the repository root with
#
#     sbatch scripts/profile_forest.sbatch
#
#SBATCH --job-name=profile_forest
#SBATCH --account=<account>
#SBATCH --partition=<partition>
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=scripts/profile_forest_%j.out

cd "$SLURM_SUBMIT_DIR"
pixi run -e dev python scripts/profile_forest.py --n-jobs "$SLURM_CPUS_PER_TASK"
