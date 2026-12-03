import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

needs_artifacts = pytest.mark.skipif(
    not (ROOT / "artifacts" / "autoencoder.pt").exists()
    or not (ROOT / "data" / "nsl-kdd" / "KDDTest+.txt").exists(),
    reason="run scripts/download_data.py and python -m detector.train first",
)


@pytest.fixture(scope="session")
def test_df():
    from detector.features import load
    return load("KDDTest+.txt")
