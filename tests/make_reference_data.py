"""Generate reference values for the equivalence tests in ``test_forest.py``.

This script needs the git tag ``pre-xgboost``, which holds the original Numba
implementation in ``src/crps_random_forest``. It extracts that package from the
tag into a temporary directory, so the working tree is not touched. Run it from
the repository root with

    pixi run -e dev python tests/make_reference_data.py

For each dataset, the old forest (one tree, no bootstrap, all features) is fit
as a stump and as a full tree. Its splits are checked against a brute-force
search of the definition ``crps(y) = sum_{i<j} |y_i - y_j| / n``, and every
node of the full tree must have a unique best split, so that tie-breaking
cannot make another implementation choose a different partition.
"""

import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

TAG = "pre-xgboost"
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "reference_data.npz"
MARGIN = 1e-6

# The seeds were chosen as the first ones whose datasets pass the checks below.
SPECS = {
    "small": {"n": 60, "p": 3, "min_samples_leaf": 3, "seed": 0},
    "gappy": {"n": 80, "p": 3, "min_samples_leaf": 3, "seed": 0},
    "binary": {"n": 60, "p": 3, "min_samples_leaf": 2, "seed": 8},
    "larger": {"n": 200, "p": 5, "min_samples_leaf": 5, "seed": 10},
}


def make_dataset(name, n, p, seed):
    """Return integer features and targets for one dataset spec."""

    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, p))
    noise = rng.integers(-1, 2, size=n)

    if name == "small":
        y = np.clip(X[:, 0] + X[:, 1] // 2 + noise, 0, 6)
    elif name == "gappy":
        support = np.array([0, 1, 4, 10])
        y = support[np.clip((X[:, 0] + X[:, 1]) // 2 + noise, 0, 3)]
    elif name == "binary":
        y = (X[:, 0] + noise > 2).astype(int)
    elif name == "larger":
        y = np.clip(X[:, 0] + X[:, 1] * X[:, 2] // 4 + noise, 0, None)
    else:
        raise ValueError(f"Unknown dataset {name}.")

    return X.astype(float), y.astype(float)


def crps(y):
    """Return ``sum_{i<j} |y_i - y_j| / n``."""

    y = np.sort(y)
    n = len(y)
    return np.sum(y * (2 * np.arange(n) - n + 1)) / n


def split_scores(X, y, min_samples_leaf):
    """Return the scores of all distinct valid splits, sorted ascending."""

    scores = {}
    for feature in range(X.shape[1]):
        for value in np.unique(X[:, feature])[:-1]:
            left = X[:, feature] <= value
            n_left = left.sum()
            if min(n_left, len(y) - n_left) < min_samples_leaf:
                continue

            # Different features can induce the same partition, which is
            # not a tie, so candidates are keyed by the partition.
            scores[left.tobytes()] = crps(y[left]) + crps(y[~left])

    return np.sort(list(scores.values()))


def walk(node, X, rows):
    """Yield ``(node, rows)`` for every node of an old tree."""

    yield node, rows
    if not node.is_leaf:
        left = X[rows, node.feature] <= node.threshold
        yield from walk(node.left, X, rows[left])
        yield from walk(node.right, X, rows[~left])


def leaf_labels(tree, X):
    """Return leaf labels for the rows of ``X``, numbered by first appearance."""

    labels = np.empty(X.shape[0], dtype=np.int64)
    for node, rows in walk(tree.root_, X, np.arange(X.shape[0])):
        if node.is_leaf:
            labels[rows] = id(node)

    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]


def check_tree(tree, X, y, min_samples_leaf):
    """Assert that every split of an old tree is the unique optimum."""

    for node, rows in walk(tree.root_, X, np.arange(X.shape[0])):
        parent = crps(y[rows])
        scores = split_scores(X[rows], y[rows], min_samples_leaf)

        if node.is_leaf:
            assert len(scores) == 0 or parent - scores[0] <= MARGIN, (
                "a leaf has an improving split"
            )
            continue

        left = X[rows, node.feature] <= node.threshold
        score = crps(y[rows][left]) + crps(y[rows][~left])

        assert np.isclose(score, scores[0], rtol=0, atol=1e-9), (
            "the old split is not optimal"
        )
        assert len(scores) == 1 or scores[1] - scores[0] > MARGIN, (
            "the best split is tied"
        )
        assert parent - score > MARGIN, "the split gain is too small"


def make_reference(old_forest, name, n, p, min_samples_leaf, seed):
    """Return the reference values for one dataset, checking them as we go."""

    X, y = make_dataset(name, n, p, seed)
    kwargs = {
        "n_estimators": 1,
        "bootstrap": False,
        "max_features": None,
        "n_jobs": 1,
        "min_samples_leaf": min_samples_leaf,
    }

    stump = old_forest(max_depth=1, **kwargs).fit(X, y).trees_[0]
    labels = leaf_labels(stump, X)
    stump_score = sum(crps(y[labels == k]) for k in np.unique(labels))

    scores = split_scores(X, y, min_samples_leaf)
    best = scores[0] if len(scores) > 0 else crps(y)
    assert np.isclose(stump_score, min(best, crps(y)), rtol=0, atol=1e-9), (
        "the old stump is not optimal"
    )

    model = old_forest(max_depth=None, **kwargs).fit(X, y)
    check_tree(model.trees_[0], X, y, min_samples_leaf)

    edges = np.arange(y.min(), y.max() + 1)
    members = model.predict_members(X)
    tree_cdf = np.array([(m[:, None] <= edges).mean(axis=0) for m in members])

    return {
        "X": X,
        "y": y,
        "seed": seed,
        "min_samples_leaf": min_samples_leaf,
        "stump_score": stump_score,
        "tree_leaves": leaf_labels(model.trees_[0], X),
        "tree_cdf": tree_cdf,
    }


def load_old_forest(directory):
    """Extract the old package from ``TAG`` and return its forest class."""

    archive = subprocess.run(
        ["git", "archive", TAG, "src/crps_random_forest"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(directory, filter="data")

    sys.path.insert(0, str(Path(directory) / "src"))
    import crps_random_forest

    package = Path(crps_random_forest.__file__).resolve()
    assert package.is_relative_to(Path(directory).resolve()), (
        f"imported the old package from {package}"
    )

    return crps_random_forest.CRPSRandomForestRegressor


def main():
    with tempfile.TemporaryDirectory() as directory:
        old_forest = load_old_forest(directory)

        arrays = {}
        for name, spec in SPECS.items():
            reference = make_reference(old_forest, name, **spec)
            n_leaves = len(np.unique(reference["tree_leaves"]))
            print(
                f"{name}: seed {spec['seed']}, {n_leaves} leaves, "
                f"stump score {reference['stump_score']:.6f}"
            )

            for field, value in reference.items():
                arrays[f"{name}__{field}"] = np.asarray(value)

    np.savez(OUTPUT, **arrays)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
