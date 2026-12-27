import numpy as np
import pandas as pd
import pytest

from src.features import build_features, feature_names, make_supervised, required_history, row_features


@pytest.mark.parametrize("freq", ["hourly", "daily"])
def test_row_features_match_vectorised(hourly, freq):
    s = hourly["consumption"]
    if freq == "daily":
        s = s.resample("D").sum()
    X = build_features(s, freq)
    need = required_history(freq)
    for pos in [need, need + 17, len(s) - 1]:
        ts = s.index[pos]
        row = row_features(s.to_numpy()[:pos], ts, freq)
        expected = X.iloc[pos]
        assert list(row) == feature_names(freq)
        np.testing.assert_allclose([row[k] for k in feature_names(freq)], expected.to_numpy(), rtol=1e-9, atol=1e-9)


def test_no_future_leakage(hourly):
    s = hourly["consumption"].copy()
    X1 = build_features(s, "hourly")
    s2 = s.copy()
    pos = 500
    s2.iloc[pos] += 100.0            # change the value at t; features at t must not change
    X2 = build_features(s2, "hourly")
    pd.testing.assert_series_equal(X1.iloc[pos], X2.iloc[pos])
    assert not X1.iloc[pos + 1].equals(X2.iloc[pos + 1])   # but the next row does see it


def test_make_supervised_drops_incomplete_rows(hourly):
    s = hourly["consumption"].copy()
    s.iloc[300] = np.nan
    X, y = make_supervised(s, "hourly")
    assert X.notna().all().all() and y.notna().all()
    assert s.index[300] not in y.index
    assert len(X) < len(s) - required_history("hourly") + 1
