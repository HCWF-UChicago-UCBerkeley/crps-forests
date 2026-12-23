"""Behaviour shared by every CRPSForest subclass."""

import numpy as np
import pytest

from crps_forests import CRPSBoostedForest, CRPSRandomForest
from crps_forests.cdf import cdf_to_mean

MODELS = [CRPSRandomForest, CRPSBoostedForest]


@pytest.fixture(params=MODELS, ids=lambda cls: cls.__name__)
def model_class(request):
    return request.param


@pytest.mark.parametrize("binary", [False, True])
def test_predict_cdf_is_valid(data, model_class, binary):
    X, y = data
    if binary:
        # Two bins, so there is only one output column.
        y = (y > np.median(y)).astype(float)

    model = model_class(n_estimators=20, max_samples=0.5, random_state=0, n_jobs=1)
    cdf = model.fit(X, y).predict_cdf(X)

    assert cdf.shape == (X.shape[0], len(model.bin_edges_))
    assert len(model.bin_edges_) == (2 if binary else len(np.unique(y)))
    assert np.all((cdf >= 0) & (cdf <= 1))
    assert np.all(np.diff(cdf, axis=1) >= 0)
    assert np.all(cdf[:, -1] == 1)


def test_predict_mean(data, model_class):
    X, y = data
    model = model_class(n_estimators=10, random_state=0, n_jobs=1).fit(X, y)

    expected = cdf_to_mean(model.predict_cdf(X), model.bin_edges_)
    assert np.allclose(model.predict_mean(X), expected)


def test_constant_target(data, model_class):
    X, _ = data
    y = np.full(X.shape[0], 4.0)

    model = model_class(n_estimators=3, n_jobs=1).fit(X, y)
    assert np.allclose(model.predict_mean(X), 4.0)


def test_random_state(data, model_class):
    X, y = data
    kwargs = {"n_estimators": 5, "max_samples": 0.5, "random_state": 3, "n_jobs": 1}

    a = model_class(**kwargs).fit(X, y).predict_cdf(X)
    b = model_class(**kwargs).fit(X, y).predict_cdf(X)

    assert np.array_equal(a, b)


def test_invalid_bin_width(data, model_class):
    with pytest.raises(ValueError, match="bin_width"):
        model_class(bin_width=0).fit(*data)


def test_invalid_data(data, model_class):
    X, y = data
    X_nan = np.where(X == 0, np.nan, X)
    model = model_class(n_estimators=1, n_jobs=1)

    with pytest.raises(ValueError, match="equal lengths"):
        model.fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        model.fit(X_nan, y)

    model.fit(X, y)
    with pytest.raises(ValueError, match="columns"):
        model.predict_cdf(X[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        model.predict_cdf(X_nan)
