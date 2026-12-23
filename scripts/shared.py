"""Helpers shared by the scripts in this directory."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

# The last upstream commit with the original Numba implementation.
OLD_COMMIT = "6d8f6cdefad655337f2b9831b45291e18037976c"
ROOT = Path(__file__).resolve().parents[1]


def load_old_forest(directory):
    """Extract the old package from ``OLD_COMMIT`` and return its forest class."""

    archive = subprocess.run(
        ["git", "archive", OLD_COMMIT, "src/crps_random_forest"],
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
