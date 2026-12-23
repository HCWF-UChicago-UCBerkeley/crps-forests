import json

import numpy as np
import pytest
import xgboost as xgb
from reference import REFERENCE, REFERENCE_NAMES, crps_score, relabel

from crps_forests import CRPSBoostedForest


def _leaves(model, X):
    leaves = model.booster_.predict(xgb.DMatrix(X), pred_leaf=True)
    return leaves.astype(int).reshape(X.shape[0], -1)


def _raw_predict(model, X):
    return model.booster_.predict(xgb.DMatrix(X)).reshape(X.shape[0], -1)


def _reference_model(name, **kwargs):
    # One unshrunk round from the marginal CDF fits the leaf CDFs exactly.
    X = REFERENCE[f"{name}__X"]
    y = REFERENCE[f"{name}__y"]
    model = CRPSBoostedForest(
        n_estimators=1,
        learning_rate=1.0,
        max_features=None,
        n_jobs=1,
        min_samples_leaf=int(REFERENCE[f"{name}__min_samples_leaf"]),
        **kwargs,
    ).fit(X, y)

    return model, X, y


@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_stump(name):
    model, X, y = _reference_model(name, max_depth=1)
    score = crps_score(y, _leaves(model, X)[:, 0])

    assert np.isclose(score, REFERENCE[f"{name}__stump_score"])


@pytest.mark.parametrize("name", REFERENCE_NAMES)
def test_reference_tree(name):
    model, X, _ = _reference_model(name, max_depth=None)

    labels = relabel(_leaves(model, X)[:, 0])
    assert np.array_equal(labels, REFERENCE[f"{name}__tree_leaves"])

    cdf = model.predict_cdf(X)
    assert np.allclose(cdf, REFERENCE[f"{name}__tree_cdf"], atol=1e-6)


def test_monotone_correction(data):
    X, y = data
    model = CRPSBoostedForest(
        n_estimators=200,
        learning_rate=0.5,
        max_depth=6,
        min_samples_leaf=1,
        random_state=0,
        n_jobs=1,
    ).fit(X, y)

    # Without the correction, the summed tree outputs are not a valid CDF.
    raw = _raw_predict(model, X)
    assert np.any((raw < 0) | (raw > 1)) or np.any(np.diff(raw, axis=1) < 0)

    cdf = model.predict_cdf(X)[:, :-1]
    assert np.array_equal(cdf, np.maximum.accumulate(np.clip(raw, 0, 1), axis=1))


def test_parameters_are_passed_through(data):
    model = CRPSBoostedForest(
        n_estimators=3,
        learning_rate=0.25,
        max_depth=2,
        min_samples_leaf=4,
        max_features="sqrt",
        max_samples=0.5,
        reg_lambda=2.0,
        max_bin=32,
        n_jobs=2,
    ).fit(*data)

    config = json.loads(model.booster_.save_config())
    learner = config["learner"]
    train = learner["gradient_booster"]["tree_train_param"]

    assert model.booster_.num_boosted_rounds() == 3
    assert float(train["learning_rate"]) == 0.25
    assert int(train["max_depth"]) == 2
    assert float(train["min_child_weight"]) == 4
    # Four features, so "sqrt" keeps two of them.
    assert int(float(train["colsample_bynode"]) * 4) == 2
    assert float(train["subsample"]) == 0.5
    assert float(train["reg_lambda"]) == 2.0
    assert int(learner["generic_param"]["nthread"]) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_estimators": 0},
        {"max_features": 0.5},
        {"max_samples": 1.5},
        {"n_jobs": 0},
    ],
)
def test_invalid_params(data, kwargs):
    with pytest.raises(ValueError):
        CRPSBoostedForest(**kwargs).fit(*data)
