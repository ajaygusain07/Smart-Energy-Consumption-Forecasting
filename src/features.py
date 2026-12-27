"""Feature engineering for the forecasting models.

Two builders that MUST stay in sync (this is verified in ``tests/test_features.py``):

* :func:`build_features`  - vectorised, used for training / evaluation.
* :func:`row_features`    - fast single-row version used for recursive multi-step forecasting.

Every feature for time *t* only uses information available at *t-1* or earlier (no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FREQ_CONFIG


def calendar_cols(freq_key: str) -> list[str]:
    base = ["dayofweek", "month", "is_weekend", "dow_sin", "dow_cos"]
    return (["hour"] + base + ["hour_sin", "hour_cos"]) if freq_key == "hourly" else base


def _calendar(hour, dow, month, freq_key: str) -> dict:
    hour, dow, month = np.asarray(hour), np.asarray(dow), np.asarray(month)
    out = {}
    if freq_key == "hourly":
        out["hour"] = hour.astype(float)
    out["dayofweek"] = dow.astype(float)
    out["month"] = month.astype(float)
    out["is_weekend"] = np.where(dow >= 5, 1.0, 0.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    if freq_key == "hourly":
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def feature_names(freq_key: str) -> list[str]:
    cfg = FREQ_CONFIG[freq_key]
    names = list(calendar_cols(freq_key))
    names += [f"lag_{k}" for k in cfg["lags"]]
    names += [f"roll_mean_{w}" for w in cfg["roll_windows"]]
    names += [f"roll_std_{w}" for w in cfg["roll_windows"]]
    return names


def required_history(freq_key: str) -> int:
    cfg = FREQ_CONFIG[freq_key]
    return max(max(cfg["lags"]), max(cfg["roll_windows"]))


def build_features(series: pd.Series, freq_key: str) -> pd.DataFrame:
    """Vectorised feature matrix for every timestamp in ``series`` (NaN where history is missing)."""
    cfg = FREQ_CONFIG[freq_key]
    idx = series.index
    cols = _calendar(idx.hour, idx.dayofweek, idx.month, freq_key)
    for k in cfg["lags"]:
        cols[f"lag_{k}"] = series.shift(k).to_numpy()
    prev = series.shift(1)
    for w in cfg["roll_windows"]:
        cols[f"roll_mean_{w}"] = prev.rolling(w).mean().to_numpy()
    for w in cfg["roll_windows"]:
        cols[f"roll_std_{w}"] = prev.rolling(w).std().to_numpy()
    return pd.DataFrame(cols, index=idx)[feature_names(freq_key)]


def row_features(buf: np.ndarray, ts: pd.Timestamp, freq_key: str) -> dict:
    """Features for the period at ``ts``, given ``buf`` = all values up to the previous period."""
    cfg = FREQ_CONFIG[freq_key]
    row = _calendar(ts.hour, ts.dayofweek, ts.month, freq_key)
    row = {k: float(v) for k, v in row.items()}
    for k in cfg["lags"]:
        row[f"lag_{k}"] = float(buf[-k])
    for w in cfg["roll_windows"]:
        row[f"roll_mean_{w}"] = float(buf[-w:].mean())
    for w in cfg["roll_windows"]:
        row[f"roll_std_{w}"] = float(buf[-w:].std(ddof=1))
    return row


def make_supervised(series: pd.Series, freq_key: str) -> tuple[pd.DataFrame, pd.Series]:
    """Aligned (X, y) with every row that has a complete feature vector and a known target."""
    X = build_features(series, freq_key)
    data = X.assign(__y__=series.to_numpy()).dropna()
    y = data.pop("__y__").rename("consumption")
    return data, y
