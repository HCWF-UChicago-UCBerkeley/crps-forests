"""Conversion between scalar targets and binned CDF representations."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def make_bin_edges(y: ArrayLike, bin_width: float = 1.0) -> NDArray[np.float64]:
    """Return evenly spaced bin edges covering the range of ``y``.

    The edges are ``min(y), min(y) + h, ...`` up to the first edge that is at
    least ``max(y)``, where ``h = bin_width``. There are always at least two
    edges, so that a constant ``y`` still gives one indicator column.

    Parameters
    ----------
    y : array_like of shape (n_samples,)
        Training targets.
    bin_width : float, default=1.0
        Spacing between consecutive edges.

    Returns
    -------
    edges : ndarray of shape (n_bins,)
        Bin edges, in increasing order.

    """

    y = np.asarray(y, dtype=np.float64)
    low, high = y.min(), y.max()
    n_bins = max(2, int(np.ceil((high - low) / bin_width)) + 1)

    edges: NDArray[np.float64] = low + bin_width * np.arange(n_bins)
    return edges


def cdf_targets(y: ArrayLike, edges: NDArray[np.float64]) -> NDArray[np.float32]:
    """Return the CDF-indicator targets ``Z[i, k] = 1[y_i <= edges[k]]``.

    The last edge is omitted, because every training target lies at or below
    it, so that column would always be 1. A target that lies between two
    edges is thereby rounded up to the next edge.

    Parameters
    ----------
    y : array_like of shape (n_samples,)
        Training targets, all at most ``edges[-1]``.
    edges : ndarray of shape (n_bins,)
        Bin edges, as returned by ``make_bin_edges``.

    Returns
    -------
    Z : ndarray of shape (n_samples, n_bins - 1)
        Indicator targets, as ``float32``.

    """

    y = np.asarray(y, dtype=np.float64)
    return (y[:, None] <= edges[None, :-1]).astype(np.float32)


def cdf_to_mean(
    cdf: NDArray[np.float64], edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the mean of a distribution supported on ``edges``.

    Parameters
    ----------
    cdf : ndarray of shape (n_samples, n_bins)
        CDF evaluated at the edges, whose last column is 1.
    edges : ndarray of shape (n_bins,)
        Bin edges.

    Returns
    -------
    mean : ndarray of shape (n_samples,)
        The mean ``sum_k edges[k] * (F_k - F_{k-1})``, with ``F_0 = 0``.

    """

    pmf = np.diff(cdf, axis=1, prepend=0.0)
    return pmf @ edges
