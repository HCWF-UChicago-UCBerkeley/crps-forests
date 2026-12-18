"""Helpers shared by the scripts in this directory."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

# The tag holding the original Numba implementation.
TAG = "pre-xgboost"
ROOT = Path(__file__).resolve().parents[1]


def load_old_forest(directory):
    """Extract the old package from ``TAG`` and return its forest class."""

    archive = subprocess.run(
        ["git", "archive", TAG, "src/crps_random_forest"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(directory, filter="data")

    sys.path.insert(0, str(Path(directory) / "src"))
    import crps_random_forest

    package = Path(crps_random_forest.__file__).resolve()
    assert package.is_relative_to(Path(directory).resolve()), (
        f"imported the old package from {package}"
    )

    return crps_random_forest.CRPSRandomForestRegressor
