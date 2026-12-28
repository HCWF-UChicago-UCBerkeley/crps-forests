"""CRPS boosted forest built on XGBoost."""

from typing import Any, Literal

import numpy as np
import xgboost as xgb
from numpy.typing import NDArray

from .base import CRPSForest


class CRPSBoostedForest(CRPSForest):
    """Gradient-boosted forest fit to the CDF-indicator targets.

    This wraps ``xgboost.train`` with vector-valued leaves. Boosting starts
    from the marginal training CDF, which XGBoost estimates as its intercept,
    and each round fits a tree to the residual CDFs by squared error, which is
    CRPS splitting when ``reg_lambda=0``. See ``CRPSForest`` for how the
    targets are binned.

    The summed tree outputs need not form a valid CDF, so predictions are
    clipped to [0, 1] and then made non-decreasing by a running maximum.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting rounds.
    learning_rate : float, default=0.1
        Factor applied to each tree's output.
    max_depth : int or None, default=4
        Maximum depth of each tree. None means unlimited.
    min_samples_leaf : int, default=5
        Minimum number of training rows in a leaf.
    max_features : {"sqrt", None}, default=None
        Number of candidate features at each node. None tries all features.
    max_samples : float or None, default=None
        Fraction of training rows given to each tree, drawn without
        replacement. None uses every row.
    reg_lambda : float, default=0.0
        L2 penalty on the leaf values. Zero, unlike the XGBoost default, keeps
        the splits equivalent to CRPS splitting.
    max_bin : int, default=256
        Maximum number of histogram bins per feature used to find splits.
    random_state : int, numpy.random.Generator, or None, default=None
        Seed or generator for the XGBoost seed.
    n_jobs : int or None, default=-1
        Number of threads. None means 1, and -1 means all available threads.
    bin_width : float, default=1.0
        Spacing between the bin edges. The number of edges, and so the cost
        of fitting, is inversely proportional to this.

    Attributes
    ----------
    bin_edges_ : ndarray of shape (n_bins,)
        Points at which the predicted CDFs are evaluated.
    booster_ : xgboost.Booster
        The fitted XGBoost model.
    n_features_in_ : int
        Number of training features.

    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 4,
        min_samples_leaf: int = 5,
        max_features: Literal["sqrt"] | None = None,
        max_samples: float | None = None,
        reg_lambda: float = 0.0,
        max_bin: int = 256,
        random_state: int | np.random.Generator | None = None,
        n_jobs: int | None = -1,
        bin_width: float = 1.0,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.reg_lambda = reg_lambda
        self.max_bin = max_bin
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.bin_width = bin_width

    def _fit_targets(self, X: NDArray[Any], Z: NDArray[np.float32]) -> None:
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")

        params = self._xgb_params(X.shape[1])
        data = xgb.DMatrix(X, label=Z, nthread=self._nthread())
        self.booster_ = xgb.train(params, data, num_boost_round=self.n_estimators)

    def _predict_targets(self, X: NDArray[Any]) -> NDArray[np.float64]:
        data = xgb.DMatrix(X, nthread=self._nthread())
        raw = self.booster_.predict(data).reshape(X.shape[0], -1)

        cdf = np.maximum.accumulate(np.clip(raw, 0, 1), axis=1)
        return cdf.astype(np.float64)

    def _nthread(self) -> int:
        """Translate ``n_jobs`` into an XGBoost thread count."""

        if self.n_jobs is None:
            return 1
        if self.n_jobs == -1 or self.n_jobs >= 1:
            return self.n_jobs

        raise ValueError("n_jobs must be None, -1 or a positive integer.")

    def _xgb_params(self, n_features: int) -> dict[str, Any]:
        """Translate the constructor arguments into XGBoost parameters."""

        if self.max_features is None:
            colsample = 1.0
        elif self.max_features == "sqrt":
            # XGBoost keeps int(colsample * p) features. The extra half
            # guards against rounding down when p is a perfect square.
            n_sqrt = max(1, int(np.sqrt(n_features)))
            colsample = min(1.0, (n_sqrt + 0.5) / n_features)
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
            "grow_policy": "depthwise",
            "learning_rate": self.learning_rate,
            "max_depth": 0 if self.max_depth is None else self.max_depth,
            "min_child_weight": self.min_samples_leaf,
            "subsample": subsample,
            "colsample_bynode": colsample,
            "reg_lambda": self.reg_lambda,
            "gamma": 0.0,
            "max_bin": self.max_bin,
            "seed": int(rng.integers(2**31 - 1)),
        }

        # XGBoost uses every available thread when nthread is not set.
        nthread = self._nthread()
        if nthread != -1:
            params["nthread"] = nthread

        return params
