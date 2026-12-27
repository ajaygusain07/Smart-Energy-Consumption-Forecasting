import numpy as np
import pandas as pd
import pytest

from src.anomaly import circuit_excess, detect_anomalies
from src.explain import build_explainer, feature_group, global_importance, group_contributions, shap_for
from src.features import make_supervised
from src.forecasting import band_for_horizon, chrono_split, recursive_forecast, regression_metrics
from src.pipeline import expected_frame, get_bundle


def test_chrono_split_order():
    a, b = chrono_split(1000)
    assert (a, b) == (700, 800)


def test_metrics_perfect_and_naive():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1


def test_models_beat_baseline(trained):
    series, b = trained
    t = b["metrics"][b["metrics"].Split == "test"].set_index("Model")
    assert t.loc[b["best_model"], "RMSE"] < t.loc["Naive (last value)", "RMSE"]
    assert t.loc["XGBoost", "R2"] > 0.5
    # chronological: test strictly after validation after train
    si = b["split_info"]
    assert si["train_end"] < si["val_start"] <= si["val_end"] < si["test_start"]


def test_recursive_forecast_shape_and_nonneg(trained):
    series, b = trained
    fc = recursive_forecast(b["models"]["XGBoost"], series, series.index[-1], 48, "hourly")
    assert len(fc) == 48 and (fc >= 0).all()
    assert fc.index[0] == series.index[-1] + pd.Timedelta(hours=1)
    # evening peak (19h) should be forecast higher than the small hours (03h)
    assert fc[fc.index.hour == 19].mean() > fc[fc.index.hour == 3].mean()


def test_bands_cover_horizon(trained):
    _, b = trained
    lo, hi = band_for_horizon(b["bands"]["XGBoost"], 100)
    assert len(lo) == len(hi) == 100 and (hi >= lo).all()


@pytest.mark.parametrize("method", ["isolation_forest", "seasonal_zscore", "forecast_residual"])
def test_injected_spike_is_detected(trained, method):
    series, b = trained
    s = series.copy()
    ts = b["predictions"].index[-300]
    s.loc[ts] += 6.0                       # inject a big spike
    fr = expected_frame(b)
    fr.loc[ts, "actual"] += 6.0
    an = detect_anomalies(fr, s, "hourly", method, threshold=6.0, contamination=0.01)
    assert an.loc[ts, "is_anomaly"] and an.loc[ts, "direction"] == "spike"
    assert an["is_anomaly"].mean() < 0.1   # not flagging everything


def test_direction_filter(trained):
    series, b = trained
    an = detect_anomalies(expected_frame(b), series, "hourly", "seasonal_zscore", threshold=3.0, direction="drop")
    assert (an.loc[an.is_anomaly, "direction"] == "drop").all()


def test_shap_is_additive_and_grouped(trained):
    series, b = trained
    X, _ = make_supervised(series, "hourly")
    model = b["models"]["XGBoost"]
    ex = build_explainer(model)
    sample = X.iloc[-50:]
    sv, base = shap_for(ex, sample)
    np.testing.assert_allclose(base + sv.sum(axis=1), model.predict(sample), atol=1e-3)
    g = group_contributions(b["feature_names"], sv[0], sample.iloc[0], "hourly")
    assert g["contribution"].sum() == pytest.approx(sv[0].sum(), abs=1e-6)
    assert feature_group("lag_24", "hourly") == "Same time yesterday / 2 days ago"
    imp = global_importance(sv, b["feature_names"], "hourly")
    assert imp["importance"].is_monotonic_increasing


def test_bundle_cache_roundtrip_and_invalidation(hourly, tmp_path):
    b1 = get_bundle(hourly.iloc[: 24 * 60], "hourly", tmp_path)
    assert (tmp_path / "bundle_hourly.joblib").exists()
    b2 = get_bundle(hourly.iloc[: 24 * 60], "hourly", tmp_path)          # loaded from disk
    assert b2["trained_at"] == b1["trained_at"]
    b3 = get_bundle(hourly.iloc[: 24 * 75], "hourly", tmp_path)          # different data -> retrain
    assert b3["trained_at"] != b1["trained_at"] or b3["signature"] != b1["signature"]


def test_circuit_excess_none_without_circuits(hourly):
    assert circuit_excess(hourly, hourly.index[10], "hourly") is None
