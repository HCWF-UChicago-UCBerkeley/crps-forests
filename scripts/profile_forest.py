"""Compare fit and prediction times of the old and new CRPS forests.

The old Numba forest is extracted from the git tag ``pre-rewrite`` (see
``shared.py``), so this script can be run at any stage of development. The
data imitate the target application: integer labels, 1 to 28 by default, and
many continuous features. Run it from the repository root on a compute node, e.g.
with ``sbatch scripts/profile_forest.sbatch``, or directly with

    pixi run -e dev python scripts/profile_forest.py --n-jobs 8

The training size, number of bins and number of threads each accept several
values. Every combination is timed, and printed as one row of a markdown table.
"""

import argparse
import os
import subprocess
import tempfile
import time
from itertools import product

import numpy as np
import sklearn
from shared import ROOT, load_old_forest

from crps_forests import CRPSRandomForest

N_INFORMATIVE = 10


def make_data(n, p, n_bins, rng):
    """Return standard normal features and integer labels in 1..n_bins."""

    X = rng.standard_normal((n, p))
    signal = 14.5 + 3 * X[:, :N_INFORMATIVE].sum(axis=1) / np.sqrt(N_INFORMATIVE)
    noise = 2 * rng.standard_normal(n)

    # The signal and noise are defined for 28 bins.
    y = np.clip(np.round(n_bins / 28 * (signal + noise)), 1, n_bins)

    return X, y


def make_models(old_forest, n_jobs, args):
    """Return the old and new forests with matching settings."""

    shared = {
        "n_estimators": args.n_estimators,
        "min_samples_leaf": args.min_samples_leaf,
        "max_depth": None,
        "max_features": "sqrt",
        "bootstrap": args.bootstrap,
        "random_state": args.seed,
        "n_jobs": n_jobs,
    }

    return old_forest(**shared), CRPSRandomForest(**shared)


def timed(function, *args):
    """Return the wall time of ``function(*args)`` in seconds."""

    start = time.perf_counter()
    function(*args)
    return time.perf_counter() - start


def header(args):
    """Return a line describing the code version and settings."""

    def git(*command):
        return subprocess.run(
            ["git", *command], check=True, cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    dirty = " (uncommitted changes)" if git("status", "--porcelain", "--untracked-files=no") else ""

    return (
        f"Commit {commit}{dirty}, scikit-learn {sklearn.__version__}, "
        f"{args.n_features} features, "
        f"{args.n_estimators} trees, min_samples_leaf={args.min_samples_leaf}, "
        f"bootstrap={args.bootstrap}, {args.n_test} test rows."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--n-train", type=int, nargs="+", default=[10000, 30000, 100000]
    )
    parser.add_argument("--n-bins", type=int, nargs="+", default=[28])
    parser.add_argument(
        "--n-jobs",
        type=int,
        nargs="+",
        default=[int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))],
    )
    parser.add_argument("--n-test", type=int, default=10000)
    parser.add_argument("--n-features", type=int, default=150)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    X_test, _ = make_data(args.n_test, args.n_features, 28, rng)

    with tempfile.TemporaryDirectory() as directory:
        old_forest = load_old_forest(directory)

        # Compile the Numba kernels before timing.
        X_warm, y_warm = make_data(200, args.n_features, 28, rng)
        old, new = make_models(old_forest, args.n_jobs[0], args)
        old.fit(X_warm, y_warm).predict(X_warm)
        new.fit(X_warm, y_warm).predict_mean(X_warm)

        print(header(args))
        print()
        print(
            "| N | bins | threads | fit old (s) | fit new (s) | Δ fit (s) | fit speedup "
            "| predict old (s) | predict new (s) | Δ predict (s) "
            "| predict speedup |"
        )
        print("|---" * 11 + "|", flush=True)

        for n, n_bins in product(args.n_train, args.n_bins):
            X, y = make_data(n, args.n_features, n_bins, rng)

            for n_jobs in args.n_jobs:
                old, new = make_models(old_forest, n_jobs, args)

                fit_old = timed(old.fit, X, y)
                fit_new = timed(new.fit, X, y)
                predict_old = timed(old.predict, X_test)
                predict_new = timed(new.predict_mean, X_test)

                print(
                    f"| {n} | {n_bins} | {n_jobs} "
                    f"| {fit_old:.2f} | {fit_new:.2f} "
                    f"| {fit_new - fit_old:+.2f} | {fit_old / fit_new:.1f}x "
                    f"| {predict_old:.2f} | {predict_new:.2f} "
                    f"| {predict_new - predict_old:+.2f} "
                    f"| {predict_old / predict_new:.1f}x |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
