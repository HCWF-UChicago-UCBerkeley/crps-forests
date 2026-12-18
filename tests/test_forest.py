from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb

from crps_forests import CRPSRandomForest
from crps_forests.cdf import cdf_to_mean

# Generated from the original implementation by scripts/make_reference_data.py.
REFERENCE = np.load(Path(__file__).parent / "reference_data.npz")
REFERENCE_NAMES = sorted({key.split("__")[0] for key in REFERENCE.files})


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, size=(300, 4)).astype(float)
    y = X[:, 0] + rng.integers(0, 4, size=300) * X[:, 1]

    return X, y


def _leaves(model, X):
    leaves = model.booster_.predict(xgb.DMatrix(X), pred_leaf=True)
    return leaves.astype(int).reshape(X.shape[0], -1)


def _crps_score(y, labels):
    """Return the sum over leaves of ``sum_{i<j} |y_i - y_j| / n``."""

    score = 0.0
    for label in np.unique(labels):
        members = y[labels == label]
        score += np.abs(members[:, None] - members).sum() / (2 * len(members))

    return score


def _relabel(labels):
    """Number leaf labels by order of first appearance."""

    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]


def _reference_model(name, **kwargs):
    X = REFERENCE[f"{name}__X"]
    y = REFERENCE[f"{name}__y"]
    model = CRPSRandomForest(
        n_estimators=1,
        max_features=None,
        min_samples_leaf=int(REFERENCE[f"{name}__min_samples_leaf"]),
        **kwargs,
    ).fit(X, y)

    return model, X, y


@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_stump(name):
    model, X, y = _reference_model(name, max_depth=1)
    score = _crps_score(y, _leaves(model, X)[:, 0])

    assert np.isclose(score, REFERENCE[f"{name}__stump_score"])


@pytest.mark.parametrize("equal_tree_weight", [True, False])
@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_tree(name, equal_tree_weight):
    model, X, _ = _reference_model(name, equal_tree_weight=equal_tree_weight)

    labels = _relabel(_leaves(model, X)[:, 0])
    assert np.array_equal(labels, REFERENCE[f"{name}__tree_leaves"])

    cdf = model.predict_cdf(X)
    assert np.allclose(cdf, REFERENCE[f"{name}__tree_cdf"], atol=1e-6)


@pytest.mark.parametrize("equal_tree_weight", [True, False])
def test_predict_cdf_is_valid(data, equal_tree_weight):
    X, y = data
    model = CRPSRandomForest(
        n_estimators=20,
        max_samples=0.5,
        random_state=0,
        equal_tree_weight=equal_tree_weight,
    ).fit(X, y)

    cdf = model.predict_cdf(X)

    assert cdf.shape == (X.shape[0], len(model.bin_edges_))
    assert np.all((cdf >= 0) & (cdf <= 1))
    assert np.all(np.diff(cdf, axis=1) >= 0)
    assert np.all(cdf[:, -1] == 1)


@pytest.mark.parametrize("binary", [False, True])
def test_equal_tree_weight_true(data, binary):
    X, y = data
    if binary:
        # One output column, which XGBoost saves as a scalar tree. The small
        # subsample makes some trees too small to split.
        X, y = X[:20], (y[:20] > np.median(y)).astype(float)

    model = CRPSRandomForest(
        n_estimators=10,
        max_samples=0.5 if binary else 0.7,
        random_state=0,
        equal_tree_weight=True,
    ).fit(X, y)

    # The leaf values are read here only to check native predictions.
    _, values = model._read_leaves()
    leaves = _leaves(model, X)
    expected = np.mean(
        [v[leaves[:, t]] for t, v in enumerate(values)],
        axis=0,
    )

    assert np.allclose(model.predict_cdf(X)[:, :-1], expected, atol=1e-6)


def test_equal_tree_weight_false(data):
    X, y = data
    model = CRPSRandomForest(
        n_estimators=10,
        max_features="sqrt",
        random_state=0,
    ).fit(X, y)

    rng = np.random.default_rng(1)
    X_test = rng.integers(0, 5, size=(50, 4)).astype(float)

    train_leaves = _leaves(model, X)
    test_leaves = _leaves(model, X_test)

    # Leaf counts and leaf CDFs agree with a recount of the training rows.
    for t in range(model.n_estimators):
        for leaf in np.unique(train_leaves[:, t]):
            members = y[train_leaves[:, t] == leaf]
            cdf = (members[:, None] <= model.bin_edges_[:-1]).mean(axis=0)

            assert model.leaf_counts_[t][leaf] == len(members)
            assert np.allclose(model.leaf_values_[t][leaf], cdf, atol=1e-6)

    # Predictions agree with the CDF of the pooled leaf members.
    expected = np.zeros((X_test.shape[0], len(model.bin_edges_)))
    for i in range(X_test.shape[0]):
        in_leaf = train_leaves == test_leaves[i]
        members = np.concatenate([y[in_leaf[:, t]] for t in range(10)])
        expected[i] = (members[:, None] <= model.bin_edges_).mean(axis=0)

    assert np.allclose(model.predict_cdf(X_test), expected, atol=1e-6)


@pytest.mark.parametrize("max_samples", [None, 0.5])
def test_min_samples_leaf(data, max_samples):
    X, y = data
    model = CRPSRandomForest(
        n_estimators=10,
        min_samples_leaf=7,
        max_samples=max_samples,
        random_state=0,
    ).fit(X, y)

    leaves = _leaves(model, X)
    for t, counts in enumerate(model.leaf_counts_):
        leaf_counts = counts[np.unique(leaves[:, t])]

        assert np.all(leaf_counts >= 7)
        assert np.all(leaf_counts == np.round(leaf_counts))


def test_predict_mean(data):
    X, y = data
    model = CRPSRandomForest(n_estimators=10, random_state=0).fit(X, y)

    expected = cdf_to_mean(model.predict_cdf(X), model.bin_edges_)
    assert np.allclose(model.predict_mean(X), expected)


def test_max_depth_none_is_unlimited():
    # Separating these targets needs more than XGBoost's default depth of 6.
    X = np.arange(200, dtype=float)[:, None]
    y = np.arange(200) % 2

    model = CRPSRandomForest(
        n_estimators=1,
        min_samples_leaf=1,
        max_features=None,
    ).fit(X, y)

    assert np.array_equal(model.predict_mean(X), y)


def test_max_depth(data):
    X, y = data
    model = CRPSRandomForest(
        n_estimators=5,
        max_depth=1,
        random_state=0,
    ).fit(X, y)

    assert all(len(counts) <= 3 for counts in model.leaf_counts_)


def test_constant_target(data):
    X, _ = data
    y = np.full(X.shape[0], 4.0)

    model = CRPSRandomForest(n_estimators=3).fit(X, y)
    assert np.allclose(model.predict_mean(X), 4.0)


def test_random_state(data):
    X, y = data
    kwargs = {"n_estimators": 5, "max_samples": 0.5, "random_state": 3}

    a = CRPSRandomForest(**kwargs).fit(X, y).predict_cdf(X)
    b = CRPSRandomForest(**kwargs).fit(X, y).predict_cdf(X)

    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_samples": 100},
        {"max_samples": 1.5},
        {"max_features": "log2"},
        {"bin_width": 0},
    ],
)
def test_invalid_params(data, kwargs):
    X, y = data
    with pytest.raises(ValueError):
        CRPSRandomForest(**kwargs).fit(X, y)
