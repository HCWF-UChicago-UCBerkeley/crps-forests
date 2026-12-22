"""Run this after installing the package: python examples/basic_usage.py"""

import numpy as np

from crps_forests import CRPSRandomForest

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 3))
y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.4, size=100)

# The targets are continuous, so they are rounded up to a grid of bin edges.
# A width of 0.1 gives 74 bins here.
model = CRPSRandomForest(
    n_estimators=50,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
    bin_width=0.1,
)
model.fit(X[:80], y[:80])

X_new = X[80:85]
cdf = model.predict_cdf(X_new)
print("Number of bins:", len(model.bin_edges_))
print("Predicted means:", model.predict_mean(X_new))

# Each quantile is the first bin edge at which the CDF reaches that level.
for q in (0.1, 0.5, 0.9):
    quantiles = model.bin_edges_[np.argmax(cdf >= q, axis=1)]
    print(f"{q:.0%} quantiles:", quantiles)
