import numpy as np
import pytest

from tests.conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def det():
    from detector.detector import Detector
    return Detector.load()


def test_every_label_has_a_category(test_df):
    assert test_df["category"].notna().all()


def test_preprocessed_shape_and_dtype(det, test_df):
    from detector.features import transform
    x = transform(det.pre, test_df.head(100))
    assert x.shape == (100, det.meta["n_features"])
    assert x.dtype == np.float32


def test_unknown_category_does_not_crash(det, test_df):
    row = test_df.head(1).copy()
    row["service"] = "never_seen_service"
    assert len(det.score(row)) == 1


def test_scores_separate_attacks_from_benign(det, test_df):
    sample = test_df.sample(2000, random_state=0)
    s = det.errors(sample).mean(1)
    y = sample["is_attack"].to_numpy()
    assert np.median(s[y == 1]) > 10 * np.median(s[y == 0])


def test_top_features_are_valid_shares(det, test_df):
    for r in det.score(test_df.head(50)):
        assert 0 < len(r.top_features) <= 5
        assert sum(r.top_features.values()) <= 1.0 + 1e-6
        assert r.is_anomaly == (r.score > det.threshold)
