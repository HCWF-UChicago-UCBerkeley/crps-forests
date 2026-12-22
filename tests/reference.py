"""Reference values and helpers shared by the equivalence tests."""

from pathlib import Path

import numpy as np

# Generated from the original implementation by scripts/make_reference_data.py.
REFERENCE = np.load(Path(__file__).parent / "reference_data.npz")
REFERENCE_NAMES = sorted({key.split("__")[0] for key in REFERENCE.files})


def crps_score(y, labels):
    """Return the sum over leaves of ``sum_{i<j} |y_i - y_j| / n``."""

    score = 0.0
    for label in np.unique(labels):
        members = y[labels == label]
        score += np.abs(members[:, None] - members).sum() / (2 * len(members))

    return score


def relabel(labels):
    """Number leaf labels by order of first appearance."""

    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]
