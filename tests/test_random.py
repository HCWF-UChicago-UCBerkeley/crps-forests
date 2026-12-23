import numpy as np
import pytest
from reference import REFERENCE, REFERENCE_NAMES, crps_score, relabel

from crps_forests import CRPSRandomForest


def _reference_model(name, **kwargs):
    X = REFERENCE[f"{name}__X"]
    y = REFERENCE[f"{name}__y"]
    model = CRPSRandomForest(
        n_estimators=1,
        bootstrap=False,
        max_features=None,
        n_jobs=1,
        min_samples_leaf=int(REFERENCE[f"{name}__min_samples_leaf"]),
        **kwargs,
    ).fit(X, y)

    return model, X, y


@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_stump(name):
    model, X, y = _reference_model(name, max_depth=1)
    score = crps_score(y, model.forest_.apply(X)[:, 0])

    assert np.isclose(score, REFERENCE[f"{name}__stump_score"])


@pytest.mark.parametrize("equal_tree_weight", [True, False])
@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_tree(name, equal_tree_weight):
    model, X, _ = _reference_model(name, equal_tree_weight=equal_tree_weight)

    labels = relabel(model.forest_.apply(X)[:, 0])
    assert np.array_equal(labels, REFERENCE[f"{name}__tree_leaves"])

    cdf = model.predict_cdf(X)
    assert np.allclose(cdf, REFERENCE[f"{name}__tree_cdf"], atol=1e-12)


@pytest.mark.parametrize("binary", [False, True])
def test_equal_tree_weight_true(data, binary):
    X, y = data
    if binary:
        # Two bins, so there is only one output column.
        y = (y > np.median(y)).astype(float)

    model = CRPSRandomForest(
        n_estimators=10,
        random_state=0,
        n_jobs=1,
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
        n_jobs=1,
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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_estimators": 0},
        {"bootstrap": False, "max_samples": 0.5},
    ],
)
def test_invalid_params(data, kwargs):
    X, y = data
    with pytest.raises(ValueError):
        CRPSRandomForest(**kwargs).fit(X, y)
