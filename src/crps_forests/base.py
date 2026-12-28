"""Abstract base class for forests fit to CDF-indicator targets."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .cdf import cdf_targets, cdf_to_mean, make_bin_edges

if TYPE_CHECKING:
    from typing_extensions import Self


class CRPSForest(ABC):
    """Base class for forests fit to CDF-indicator targets.

    The targets are placed on a grid of evenly spaced bin edges, and each
    target is represented by the vector of indicators ``1[y <= b_k]``. Mean
    squared error splitting on these vectors is equivalent to CRPS splitting
    on the gridded targets.

    Integer targets with ``bin_width=1`` are handled exactly. Other targets
    are rounded up to the next bin edge, so each pairwise distance in the
    CRPS is off by less than ``bin_width``.

    Subclasses set ``bin_width`` and implement ``_fit_targets`` and
    ``_predict_targets``.
    """

    bin_width: float
    bin_edges_: NDArray[np.float64]
    n_features_in_: int

    def fit(self, X: ArrayLike, y: ArrayLike) -> "Self":
        """Fit the forest to features ``X`` and targets ``y``."""

        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and y 1D, with equal lengths.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must be finite.")
        if not self.bin_width > 0:
            raise ValueError("bin_width must be positive.")

        self.n_features_in_ = X.shape[1]
        self.bin_edges_ = make_bin_edges(y, self.bin_width)
        self._fit_targets(X, cdf_targets(y, self.bin_edges_))

        return self

    def predict_cdf(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the predicted CDF at ``bin_edges_``.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        cdf : ndarray of shape (n_samples, n_bins)
            Predicted CDF at each bin edge. The last column is 1.

        """

        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must be 2D with {self.n_features_in_} columns.")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite.")

        ones = np.ones((X.shape[0], 1))
        return np.hstack((self._predict_targets(X), ones))

    def predict_mean(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the mean of the predicted distribution.

        Parameters
        ----------
        X : array_like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        mean : ndarray of shape (n_samples,)
            Predicted means. Targets off the grid are rounded up to the next
            bin edge, so the mean is biased up by less than ``bin_width``.

        """

        return cdf_to_mean(self.predict_cdf(X), self.bin_edges_)

    @abstractmethod
    def _fit_targets(self, X: NDArray[Any], Z: NDArray[np.float32]) -> None:
        """Fit the library model to targets of shape (n_samples, n_bins - 1)."""

    @abstractmethod
    def _predict_targets(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Return the CDF at all but the last edge: (n_samples, n_bins - 1)."""
