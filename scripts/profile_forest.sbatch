#!/bin/bash
# Profile the old and new CRPS forests. Submit from the repository root with
#
#     sbatch scripts/profile_forest.sbatch
#
# Expected cost: 10-40 SUs. Cap: 80 SUs (40 cores x 2 h x 1.00).
#
# The constraint is there because savio3 mixes 32- and 40-core nodes, and
# timings are only comparable between runs on the same kind.
#
#SBATCH --job-name=profile_forest
#SBATCH --account=fc_tropical
#SBATCH --partition=savio3
#SBATCH --qos=savio_normal
#SBATCH --constraint=savio3_c40
#SBATCH --nodes=1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=profile_forest_%j.out

echo "Host $(hostname), $SLURM_CPUS_ON_NODE cores, started $(date)"
cd "$SLURM_SUBMIT_DIR" || exit 1

# Print a heading with the time, then run one sweep.
profile() {
    echo
    echo "## $1"
    echo "Started $(date)"
    echo
    shift
    pixi run -e dev python scripts/profile_forest.py "$@"
}

profile "Training size" --n-train 10000 30000 100000 --n-jobs "$SLURM_CPUS_ON_NODE"
profile "Number of bins" --n-train 30000 --n-bins 28 100 300 --n-jobs "$SLURM_CPUS_ON_NODE"
profile "Number of threads" --n-train 30000 --n-jobs 1 2 5 10 20 "$SLURM_CPUS_ON_NODE"

echo
echo "Finished $(date)"
