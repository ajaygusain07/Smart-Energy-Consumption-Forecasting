"""Anomaly detection on top of the forecasting results.

Three interchangeable methods, all returning the same table:

* ``isolation_forest``   - unsupervised multivariate outlier model (scikit-learn IsolationForest)
* ``seasonal_zscore``    - robust z-score against the typical value for that hour-of-week / weekday
* ``forecast_residual``  - robust z-score of the forecast error (actual vs what the model expected)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import CIRCUIT_COLUMNS, RANDOM_STATE

METHODS = {
    "isolation_forest": "Isolation Forest (multivariate ML)",
    "seasonal_zscore": "Seasonal robust z-score (statistical)",
    "forecast_residual": "Forecast residual (model-based)",
}
DIRECTIONS = {"both": "Spikes & drops", "spike": "Spikes only (waste)", "drop": "Drops only"}


def _keys(index: pd.DatetimeIndex, freq_key: str) -> pd.DataFrame:
    k = pd.DataFrame({"dow": index.dayofweek}, index=index)
    if freq_key == "hourly":
        k["hour"] = index.hour
    return k


def seasonal_profile(series: pd.Series, freq_key: str) -> pd.DataFrame:
    """Typical (median) value and robust spread for every hour-of-week (or weekday for daily data)."""
    keys = _keys(series.index, freq_key)
    cols = list(keys.columns)
    grp = series.groupby([keys[c] for c in cols])
    typical = grp.transform("median")
    mad = (series - typical).abs().groupby([keys[c] for c in cols]).transform("median")
    floor = max(float(mad.median()) * 0.25, 1e-3)
    return pd.DataFrame({"typical": typical, "spread": np.maximum(mad * 1.4826, floor)})


def _residual_z(frame: pd.DataFrame, freq_key: str) -> pd.Series:
    resid = frame["actual"] - frame["expected"]
    ref = frame["split"].isin(["val", "test"]) if "split" in frame else pd.Series(True, index=frame.index)
    if ref.sum() < 50:
        ref = pd.Series(True, index=frame.index)
    group = frame.index.hour if freq_key == "hourly" else frame.index.dayofweek
    r_ref = resid[ref]
    g_ref = pd.Series(group[ref.to_numpy()], index=r_ref.index)
    med = r_ref.groupby(g_ref).median()
    scale = (r_ref - g_ref.map(med)).abs().groupby(g_ref).median() * 1.4826
    scale = scale.clip(lower=max(float(scale.median()) * 0.25, 1e-3))
    g_all = pd.Series(group, index=frame.index)
    return (resid - g_all.map(med).fillna(0.0)) / g_all.map(scale).fillna(float(scale.median()))


def detect_anomalies(frame: pd.DataFrame, series: pd.Series, freq_key: str, method: str = "isolation_forest",
                     threshold: float = 4.0, contamination: float = 0.01, direction: str = "both",
                     random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Score every period and flag anomalies.

    ``frame`` needs columns ``actual`` and ``expected`` (the model's one-step forecast) and
    optionally ``split``. ``threshold`` applies to the z-score methods, ``contamination`` to the
    Isolation Forest.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    prof = seasonal_profile(series.dropna(), freq_key).reindex(frame.index)
    out = frame[["actual", "expected"]].copy()
    out["residual"] = out["actual"] - out["expected"]
    out["residual_pct"] = out["residual"] / out["expected"].clip(lower=1e-3) * 100
    out["typical"] = prof["typical"]
    out["z_seasonal"] = (out["actual"] - prof["typical"]) / prof["spread"]
    out["z_residual"] = _residual_z(frame, freq_key)

    if method == "seasonal_zscore":
        out["score"] = out["z_seasonal"].abs()
        flagged = out["score"] >= threshold
    elif method == "forecast_residual":
        out["score"] = out["z_residual"].abs()
        flagged = out["score"] >= threshold
    else:
        idx = out.index
        feats = pd.DataFrame({
            "actual": out["actual"], "residual": out["residual"],
            "z_seasonal": out["z_seasonal"], "diff1": series.diff().reindex(idx),
            "dow_sin": np.sin(2 * np.pi * idx.dayofweek / 7), "dow_cos": np.cos(2 * np.pi * idx.dayofweek / 7),
        }, index=idx)
        if freq_key == "hourly":
            feats["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
            feats["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
        feats = feats.fillna(0.0)
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=random_state, n_jobs=-1)
        iso.fit(feats)
        out["score"] = -iso.score_samples(feats)
        cut = float(np.quantile(out["score"], 1 - contamination))
        flagged = out["score"] >= cut

    out["direction"] = np.where(out["residual"] >= 0, "spike", "drop")
    if direction != "both":
        flagged = flagged & (out["direction"] == direction)
    out["is_anomaly"] = flagged.to_numpy()

    out["severity"] = ""
    if out["is_anomaly"].any():
        ranks = out.loc[out["is_anomaly"], "score"].rank(pct=True)
        sev = np.where(ranks > 0.9, "Critical", np.where(ranks > 0.6, "High", "Medium"))
        out.loc[out["is_anomaly"], "severity"] = sev
    return out


def circuit_excess(df: pd.DataFrame, ts: pd.Timestamp, freq_key: str) -> pd.Series | None:
    """How much each circuit exceeded its typical value (median for that hour-of-week) at ``ts``."""
    cols = [c for c in CIRCUIT_COLUMNS if c in df.columns]
    if not cols or ts not in df.index:
        return None
    keys = _keys(df.index, freq_key)
    by = [keys[c] for c in keys.columns]
    typical = df[cols].groupby(by).median()
    key = (ts.dayofweek, ts.hour) if freq_key == "hourly" else ts.dayofweek
    try:
        base = typical.loc[key]
    except KeyError:
        return None
    return (df.loc[ts, cols] - base).sort_values(ascending=False)
