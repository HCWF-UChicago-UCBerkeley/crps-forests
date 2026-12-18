"""CRPS-splitting random forest built on XGBoost."""

import json

import numpy as np
import xgboost as xgb

from .cdf import cdf_targets, cdf_to_mean, make_bin_edges


class CRPSRandomForest:
    """Random forest whose splits minimize the CRPS of the leaf distributions.

    The targets are placed on a grid of evenly spaced bin edges, and each
    target is represented by the vector of indicators ``1[y <= b_k]``. Mean
    squared error splitting on these vectors is equivalent to CRPS splitting
    on the gridded targets. Each leaf stores the empirical CDF of its training
    samples, and the forest predicts a CDF at the bin edges.

    Integer targets with ``bin_width=1`` are handled exactly. Other targets
    are rounded up to the next bin edge, so each pairwise distance in the
    CRPS is off by less than ``bin_width``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    min_samples_leaf : int, default=5
        Minimum number of training samples in a leaf.
    max_depth : int or None, default=None
        Maximum depth of a tree. None means unlimited.
    max_features : {"sqrt", None}, default="sqrt"
        Number of candidate features at each node. None tries all features.
    max_samples : float or None, default=None
        Fraction of training rows given to each tree, drawn without
        replacement. None uses every row.
    random_state : int, numpy.random.Generator, or None, default=None
        Seed or generator for the XGBoost seed.
    n_jobs : int or None, default=1
        Number of threads. None or -1 uses all available threads, which can
        be very slow on a shared machine where other users load the cores.
    bin_width : float, default=1.0
        Spacing between the bin edges.
    equal_tree_weight : bool, default=False
        If True, average the leaf CDFs of the trees with equal weights. If
        False, weight each tree's leaf CDF by the number of training samples
        in that leaf, which is the same as pooling the leaf samples.
    max_bin : int, default=256
        Maximum number of histogram bins per feature used to find splits.

    Attributes
    ----------
    bin_edges_ : ndarray of shape (n_bins,)
        Points at which the predicted CDFs are evaluated.
    booster_ : xgboost.Booster
        The fitted XGBoost model.
    n_features_in_ : int
        Number of training features.
    leaf_counts_ : list of ndarray
        For each tree, the number of training samples in each node. Only set
        when ``equal_tree_weight`` is False.
    leaf_values_ : list of ndarray
        For each tree, an array of shape ``(n_nodes, n_bins - 1)`` holding the
        CDF stored at each node. Only set when ``equal_tree_weight`` is False.

    """

    def __init__(
        self,
        n_estimators=100,
        min_samples_leaf=5,
        max_depth=None,
        max_features="sqrt",
        max_samples=None,
        random_state=None,
        n_jobs=1,
        bin_width=1.0,
        equal_tree_weight=False,
        max_bin=256,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.max_features = max_features
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.bin_width = bin_width
        self.equal_tree_weight = equal_tree_weight
        self.max_bin = max_bin

    def fit(self, X, y):
        """Fit the forest to features ``X`` and targets ``y``."""

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and y 1D, with equal lengths.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must be finite.")
        if not self.bin_width > 0:
            raise ValueError("bin_width must be positive.")

        self.n_features_in_ = X.shape[1]
        self.bin_edges_ = make_bin_edges(y, self.bin_width)

        Z = cdf_targets(y, self.bin_edges_)
        data = xgb.DMatrix(X, label=Z)

        self.booster_ = xgb.train(self._xgb_params(), data, num_boost_round=1)

        if not self.equal_tree_weight:
            self.leaf_counts_, self.leaf_values_ = self._read_leaves()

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

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must be 2D with {self.n_features_in_} columns.")

        data = xgb.DMatrix(X)
        if self.equal_tree_weight:
            # The float32 sum over trees can exceed 1 by a rounding error.
            cdf = np.clip(self.booster_.predict(data), 0, 1).astype(np.float64)
        else:
            cdf = self._predict_weighted(data)

        cdf = cdf.reshape(X.shape[0], -1)
        ones = np.ones((X.shape[0], 1))

        return np.hstack((cdf, ones))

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

    def _xgb_params(self):
        """Translate the constructor arguments into XGBoost parameters."""

        p = self.n_features_in_
        if self.max_features is None:
            colsample = 1.0
        elif self.max_features == "sqrt":
            # XGBoost keeps int(colsample * p) features. The extra half
            # guards against rounding down when p is a perfect square.
            colsample = min(1.0, (max(1, int(np.sqrt(p))) + 0.5) / p)
        else:
            raise ValueError('max_features must be "sqrt" or None.')

        subsample = 1.0 if self.max_samples is None else float(self.max_samples)
        if not 0 < subsample <= 1:
            raise ValueError("max_samples must be None or a float in (0, 1].")

        rng = np.random.default_rng(self.random_state)
        params = {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "num_parallel_tree": self.n_estimators,
            "learning_rate": 1.0,
            "reg_lambda": 0.0,
            "gamma": 0.0,
            "base_score": 0.0,
            "grow_policy": "depthwise",
            "max_depth": 0 if self.max_depth is None else self.max_depth,
            "min_child_weight": self.min_samples_leaf,
            "subsample": subsample,
            "colsample_bynode": colsample,
            "max_bin": self.max_bin,
            "seed": int(rng.integers(2**31 - 1)),
        }

        if self.n_jobs is not None and self.n_jobs != -1:
            params["nthread"] = self.n_jobs

        return params

    def _read_leaves(self):
        """Return the per-node sample counts and CDFs of each tree."""

        model = json.loads(self.booster_.save_raw("json"))
        trees = model["learner"]["gradient_booster"]["model"]["trees"]
        n_outputs = len(self.bin_edges_) - 1

        # With one output, XGBoost saves a scalar tree, which keeps the leaf
        # values in split_conditions. Its base_weights are not scaled as below.
        key = "split_conditions" if n_outputs == 1 else "base_weights"

        counts, values = [], []
        for tree in trees:
            # Each row contributes a hessian of 1 per output column.
            hessian = np.asarray(tree["sum_hessian"], dtype=np.float64)
            weights = np.asarray(tree[key], dtype=np.float64)

            # XGBoost stores leaf values divided by the number of trees, so
            # that summing over trees gives their average. Only the entries
            # for leaves are meaningful.
            counts.append(np.round(hessian / n_outputs))
            values.append(len(trees) * weights.reshape(-1, n_outputs))

        return counts, values

    def _predict_weighted(self, data):
        """Average the leaf CDFs of each tree, weighted by leaf size."""

        leaves = self.booster_.predict(data, pred_leaf=True).astype(np.int64)
        leaves = leaves.reshape(leaves.shape[0], -1)

        numerator = 0.0
        denominator = 0.0
        for t, (counts, values) in enumerate(zip(self.leaf_counts_, self.leaf_values_)):
            n = counts[leaves[:, t]][:, None]
            numerator = numerator + n * values[leaves[:, t]]
            denominator = denominator + n

        return numerator / denominator
