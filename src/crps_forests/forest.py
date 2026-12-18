"""CRPS-splitting forests built on external tree libraries."""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]

from .cdf import cdf_targets, cdf_to_mean, make_bin_edges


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

    def fit(self, X, y):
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

    def predict_cdf(self, X):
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

    def predict_mean(self, X):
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
    def _fit_targets(self, X, Z):
        """Fit the library model to targets of shape (n_samples, n_bins - 1)."""

    @abstractmethod
    def _predict_targets(self, X):
        """Return the CDF at all but the last edge: (n_samples, n_bins - 1)."""


class CRPSRandomForest(CRPSForest):
    """Random forest whose splits minimize the CRPS of the leaf distributions.

    This wraps ``sklearn.ensemble.RandomForestRegressor``. Each leaf stores
    the empirical CDF of its training samples. See ``CRPSForest`` for how the
    targets are binned.

    Parameters
    ----------
    n_estimators, max_depth, max_features, bootstrap, max_samples, \
random_state, n_jobs
        Passed to ``RandomForestRegressor``. Note that ``max_features``
        defaults to ``"sqrt"`` here.
    min_samples_leaf : int or float, default=5
        Passed to ``RandomForestRegressor``. With ``bootstrap=True``, this
        counts distinct training rows, not repeated draws.
    bin_width : float, default=1.0
        Spacing between the bin edges. The number of edges, and so the cost
        of fitting, is inversely proportional to this.
    equal_tree_weight : bool, default=False
        If True, average the leaf CDFs of the trees with equal weights. If
        False, weight each tree's leaf CDF by the number of training samples
        in that leaf, which is the same as pooling the leaf samples. Repeated
        bootstrap draws are counted.

    Attributes
    ----------
    bin_edges_ : ndarray of shape (n_bins,)
        Points at which the predicted CDFs are evaluated.
    forest_ : RandomForestRegressor
        The fitted scikit-learn model.
    n_features_in_ : int
        Number of training features.

    """

    def __init__(
        self,
        n_estimators=100,
        min_samples_leaf=5,
        max_depth=None,
        max_features="sqrt",
        bootstrap=True,
        max_samples=None,
        random_state=None,
        n_jobs=None,
        bin_width=1.0,
        equal_tree_weight=False,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.bin_width = bin_width
        self.equal_tree_weight = equal_tree_weight

    def _fit_targets(self, X, Z):
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            # Reject splits with no gain, which scikit-learn otherwise allows.
            min_impurity_decrease=1e-12,
        )

        # scikit-learn warns if a single output is passed as a 2D column.
        self.forest_.fit(X, Z.ravel() if Z.shape[1] == 1 else Z)

    def _predict_targets(self, X):
        if self.equal_tree_weight:
            return self.forest_.predict(X).reshape(X.shape[0], -1)

        return self._predict_weighted(X)

    def _predict_weighted(self, X):
        """Average the leaf CDFs of each tree, weighted by leaf size."""

        leaves = self.forest_.apply(X)
        numerator = np.zeros((X.shape[0], len(self.bin_edges_) - 1))
        denominator = np.zeros((X.shape[0], 1))

        for t, estimator in enumerate(self.forest_.estimators_):
            tree = estimator.tree_
            ids = leaves[:, t]

            # Unlike n_node_samples, this counts repeated bootstrap draws.
            counts = tree.weighted_n_node_samples[ids][:, None]
            numerator += counts * tree.value[ids, :, 0]
            denominator += counts

        return numerator / denominator
