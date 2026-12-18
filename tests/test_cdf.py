import numpy as np
import pytest

from crps_forests.cdf import cdf_targets, cdf_to_mean, make_bin_edges


@pytest.mark.parametrize(
    "y, bin_width, expected",
    [
        ([3, 1, 2, 5], 1.0, [1, 2, 3, 4, 5]),
        ([0, 10, 4], 1.0, np.arange(11)),
        ([0.0, 0.4, 1.0], 0.5, [0.0, 0.5, 1.0]),
        ([0.0, 1.1], 0.5, [0.0, 0.5, 1.0, 1.5]),
        ([2, 2, 2], 1.0, [2, 3]),
    ],
)
def test_make_bin_edges(y, bin_width, expected):
    edges = make_bin_edges(y, bin_width)
    assert np.allclose(edges, expected)


def test_cdf_targets_integers():
    y = np.array([3, 1, 2, 5])
    Z = cdf_targets(y, make_bin_edges(y))

    expected = [
        [0, 0, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
        [0, 0, 0, 0],
    ]

    assert Z.dtype == np.float32
    assert np.array_equal(Z, expected)


def test_cdf_targets_with_gaps():
    y = np.array([0, 3])
    Z = cdf_targets(y, make_bin_edges(y))

    assert np.array_equal(Z, [[1, 1, 1], [0, 0, 0]])


def test_cdf_targets_round_up():
    y = np.array([0.0, 0.4, 0.5, 1.1])
    edges = make_bin_edges(y, 0.5)
    Z = cdf_targets(y, edges)

    # 0.4 lands on 0.5 and 1.1 lands on 1.5.
    expected = [
        [1, 1, 1],
        [0, 1, 1],
        [0, 1, 1],
        [0, 0, 0],
    ]

    assert np.array_equal(Z, expected)


def test_cdf_to_mean():
    rng = np.random.default_rng(0)
    y = rng.integers(-3, 8, size=(4, 50))
    edges = make_bin_edges(y.ravel())

    cdf = (y[:, :, None] <= edges).mean(axis=1)
    assert np.allclose(cdf_to_mean(cdf, edges), y.mean(axis=1))
