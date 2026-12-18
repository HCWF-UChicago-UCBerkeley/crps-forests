from pathlib import Path

import numpy as np
import pytest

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
        bootstrap=False,
        max_features=None,
        min_samples_leaf=int(REFERENCE[f"{name}__min_samples_leaf"]),
        **kwargs,
    ).fit(X, y)

    return model, X, y


@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_stump(name):
    model, X, y = _reference_model(name, max_depth=1)
    score = _crps_score(y, model.forest_.apply(X)[:, 0])

    assert np.isclose(score, REFERENCE[f"{name}__stump_score"])


@pytest.mark.parametrize("equal_tree_weight", [True, False])
@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_tree(name, equal_tree_weight):
    model, X, _ = _reference_model(name, equal_tree_weight=equal_tree_weight)

    labels = _relabel(model.forest_.apply(X)[:, 0])
    assert np.array_equal(labels, REFERENCE[f"{name}__tree_leaves"])

    cdf = model.predict_cdf(X)
    assert np.allclose(cdf, REFERENCE[f"{name}__tree_cdf"], atol=1e-12)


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
        # Two bins, so there is only one output column.
        y = (y > np.median(y)).astype(float)

    model = CRPSRandomForest(
        n_estimators=10,
        random_state=0,
        equal_tree_weight=True,
    ).fit(X, y)

    leaves = model.forest_.apply(X)
    trees = [estimator.tree_ for estimator in model.forest_.estimators_]
    expected = np.mean(
        [tree.value[leaves[:, t], :, 0] for t, tree in enumerate(trees)],
        axis=0,
    )

    assert np.allclose(model.predict_cdf(X)[:, :-1], expected, atol=1e-12)


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("bootstrap", [False, True])
def test_equal_tree_weight_false(data, bootstrap, binary):
    X, y = data
    if binary:
        y = (y > np.median(y)).astype(float)

    model = CRPSRandomForest(
        n_estimators=10,
        bootstrap=bootstrap,
        random_state=0,
    ).fit(X, y)

    rng = np.random.default_rng(1)
    X_test = rng.integers(0, 5, size=(50, 4)).astype(float)
    test_leaves = model.forest_.apply(X_test)

    # Collect the training targets in each test row's leaves, including
    # repeated bootstrap draws.
    members = [[] for _ in X_test]
    for t, rows in enumerate(model.forest_.estimators_samples_):
        tree = model.forest_.estimators_[t].tree_
        train_leaves = model.forest_.apply(X[rows])[:, t]

        for leaf in np.unique(train_leaves):
            count = np.sum(train_leaves == leaf)
            assert tree.weighted_n_node_samples[leaf] == count

        for i, leaf in enumerate(test_leaves[:, t]):
            members[i].append(y[rows][train_leaves == leaf])

    pooled = [np.concatenate(m) for m in members]
    expected = [(m[:, None] <= model.bin_edges_).mean(axis=0) for m in pooled]

    assert np.allclose(model.predict_cdf(X_test), expected, atol=1e-12)
    assert np.allclose(model.predict_mean(X_test), [m.mean() for m in pooled])


def test_predict_mean(data):
    X, y = data
    model = CRPSRandomForest(n_estimators=10, random_state=0).fit(X, y)

    expected = cdf_to_mean(model.predict_cdf(X), model.bin_edges_)
    assert np.allclose(model.predict_mean(X), expected)


def test_parameters_are_passed_through(data):
    kwargs = {
        "n_estimators": 3,
        "min_samples_leaf": 4,
        "max_depth": 2,
        "max_features": None,
        "bootstrap": True,
        "max_samples": 0.5,
        "random_state": 7,
        "n_jobs": 2,
    }

    params = CRPSRandomForest(**kwargs).fit(*data).forest_.get_params()
    assert {key: params[key] for key in kwargs} == kwargs


def test_constant_target(data):
    X, _ = data
    y = np.full(X.shape[0], 4.0)

    model = CRPSRandomForest(n_estimators=3).fit(X, y)
    assert np.allclose(model.predict_mean(X), 4.0)


def test_random_state(data):
    X, y = data
    kwargs = {"n_estimators": 5, "random_state": 3}

    a = CRPSRandomForest(**kwargs).fit(X, y).predict_cdf(X)
    b = CRPSRandomForest(**kwargs).fit(X, y).predict_cdf(X)

    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bin_width": 0},
        {"n_estimators": 0},
        {"bootstrap": False, "max_samples": 0.5},
    ],
)
def test_invalid_params(data, kwargs):
    X, y = data
    with pytest.raises(ValueError):
        CRPSRandomForest(**kwargs).fit(X, y)


def test_invalid_data(data):
    X, y = data
    X_nan = np.where(X == 0, np.nan, X)
    model = CRPSRandomForest(n_estimators=1)

    with pytest.raises(ValueError, match="equal lengths"):
        model.fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        model.fit(X_nan, y)

    model.fit(X, y)
    with pytest.raises(ValueError, match="columns"):
        model.predict_cdf(X[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        model.predict_cdf(X_nan)
