# CRPS Random Forest

A Python package providing `CRPSRandomForest`, a random forest that selects
tree splits using a **CRPS-based criterion** and predicts a full distribution
for each input.

The forest is built on scikit-learn. Each target `y` is represented by the
vector of indicators `1[y <= b_k]` over a grid of bin edges `b_k`, and
scikit-learn's mean squared error splitting on these vectors is equivalent to
CRPS splitting on `y`. Each leaf then stores the empirical CDF of its training
targets.

## Requirements

- Python 3.10 or newer
- NumPy and scikit-learn (installed automatically by pip)

## Install from GitHub

```bash
python -m pip install "crps-random-forest @ git+https://github.com/rrross/crps-random-forest.git"
```

## Local development

From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/basic_usage.py
```

Or, with [pixi](https://pixi.sh), run `pixi run test`, or `pixi run check` to
also lint, format and type-check.

## Quick start

```python
import numpy as np
from crps_forests import CRPSRandomForest

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 4))
y = np.round(10 + 3 * X[:, 0] - X[:, 1] + rng.normal(size=200))  # integers

model = CRPSRandomForest(
    n_estimators=100,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X[:150], y[:150])

X_test = X[150:]
cdf = model.predict_cdf(X_test)     # shape (50, n_bins), CDF at model.bin_edges_
mean = model.predict_mean(X_test)   # shape (50,)
```

## Targets and bins

The bin edges are `min(y), min(y) + h, ...` up to the first edge at or above
`max(y)`, where `h` is `bin_width` (default 1).

- **Integer targets** with `bin_width=1` are handled exactly.
- **Other targets** are rounded up to the next edge. This is exactly CRPS on
  the rounded targets, so each pairwise distance is off by less than
  `bin_width`, and `predict_mean` is biased up by less than `bin_width`.

The model fits one output per bin, so the cost of fitting grows with the
number of bins, `(max(y) - min(y)) / bin_width`. A smaller `bin_width` is more
accurate but slower.

## API

| Method or attribute | Meaning |
| --- | --- |
| `fit(X, y)` | Fit the forest. `X` is `(n_samples, n_features)` and `y` is `(n_samples,)`. |
| `predict_cdf(X)` | Predicted CDF at each bin edge, `(n_samples, n_bins)`. The last column is 1. |
| `predict_mean(X)` | Mean of the predicted distribution, `(n_samples,)`. |
| `bin_edges_` | Bin edges at which the CDF is predicted, `(n_bins,)`. |
| `forest_` | The fitted `sklearn.ensemble.RandomForestRegressor`. |

### Parameters

These are passed to scikit-learn's `RandomForestRegressor`:

- `n_estimators=100`: number of trees.
- `min_samples_leaf=5`: smallest allowed leaf size. With `bootstrap=True`,
  this counts distinct training rows, not repeated draws.
- `max_depth=None`: unlimited depth, or a positive integer.
- `max_features="sqrt"`: number of candidate features at each split. Set to
  `None` to consider all features.
- `bootstrap=True`: sample rows with replacement for each tree.
- `max_samples=None`: bootstrap size. `None` means the full training size, an
  integer a count, and a float in `(0, 1]` a fraction.
- `random_state=None`: random seed (set this for reproducibility).
- `n_jobs=None`: number of parallel jobs. `-1` uses all cores.

These are specific to this package:

- `bin_width=1.0`: spacing between bin edges (see "Targets and bins").
- `equal_tree_weight=False`: how tree predictions are combined (see below).

### Combining trees

By default, each tree's leaf CDF is weighted by the number of training samples
in that leaf, counting repeated bootstrap draws. This is the same as pooling
the training targets from every tree's leaf, so larger leaves contribute more.
With `equal_tree_weight=True`, the leaf CDFs are averaged with equal weights
instead.

`X` and `y` must be finite (no NaN or infinity).
