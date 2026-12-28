"""CRPS random forest built on scikit-learn."""

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestRegressor

from .base import CRPSForest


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
        defaults to ``"sqrt"`` and ``n_jobs`` to -1 (all cores) here.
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
        n_estimators: int = 100,
        min_samples_leaf: float = 5,
        max_depth: int | None = None,
        max_features: float | Literal["sqrt", "log2"] | None = "sqrt",
        bootstrap: bool = True,
        max_samples: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        n_jobs: int | None = -1,
        bin_width: float = 1.0,
        equal_tree_weight: bool = False,
    ) -> None:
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

    def _fit_targets(self, X: NDArray[Any], Z: NDArray[np.float32]) -> None:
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

    def _predict_targets(self, X: NDArray[Any]) -> NDArray[np.float64]:
        if self.equal_tree_weight:
            cdf: NDArray[np.float64] = self.forest_.predict(X).reshape(X.shape[0], -1)
            return cdf

        return self._predict_weighted(X)

    def _predict_weighted(self, X: NDArray[Any]) -> NDArray[np.float64]:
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
