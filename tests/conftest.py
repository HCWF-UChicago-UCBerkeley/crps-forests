import numpy as np
import pytest


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, size=(300, 4)).astype(float)
    y = X[:, 0] + rng.integers(0, 4, size=300) * X[:, 1]

    return X, y
