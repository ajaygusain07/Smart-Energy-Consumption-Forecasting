"""Forecasting: model zoo, chronological evaluation, recursive multi-step forecasts, uncertainty bands."""
from __future__ import annotations

import datetime as dt
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import (
    BASELINE_NAMES, FREQ_CONFIG, ML_MODEL_NAMES, RANDOM_STATE, TREE_MODEL_NAMES,
)
from .features import feature_names, make_supervised, required_history, row_features


# --------------------------------------------------------------------------- models
def get_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=8, max_features=0.6,
            n_jobs=-1, random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
            early_stopping_rounds=50, eval_metric="rmse", tree_method="hist",
            n_jobs=-1, random_state=random_state,
        ),
    }


def chrono_split(n: int, val_frac: float = 0.10, test_frac: float = 0.20) -> tuple[int, int]:
    """Row positions (train_end, val_end) for a chronological train / validation / test split."""
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return n - n_test - n_val, n - n_test


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.where(denom > 1e-9, np.abs(y_true - y_pred) / denom, 0.0)) * 100)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "sMAPE %": smape,
    }


# --------------------------------------------------------------------------- recursive forecasting
def recursive_forecast(model, history: pd.Series | np.ndarray, last_ts: pd.Timestamp,
                       horizon: int, freq_key: str) -> pd.Series:
    """Forecast ``horizon`` periods ahead by feeding each prediction back in as the newest lag."""
    cfg = FREQ_CONFIG[freq_key]
    names = feature_names(freq_key)
    need = required_history(freq_key)
    if isinstance(history, pd.Series):
        history = history.ffill().bfill().to_numpy(float)
    buf = np.asarray(history, float)[-need:].copy()
    if len(buf) < need:
        raise ValueError(f"Need at least {need} past periods to forecast, got {len(buf)}.")
    step = pd.tseries.frequencies.to_offset(cfg["pandas_freq"])
    ts, out_idx, out = last_ts, [], []
    for _ in range(horizon):
        ts = ts + step
        row = row_features(buf, ts, freq_key)
        pred = float(model.predict(pd.DataFrame([row], columns=names))[0])
        pred = max(pred, 0.0)
        out_idx.append(ts)
        out.append(pred)
        buf = np.append(buf, pred)
    return pd.Series(out, index=pd.DatetimeIndex(out_idx), name="forecast")


def horizon_error_bands(model, series: pd.Series, freq_key: str, first_origin: pd.Timestamp,
                        n_origins: int = 40, q: tuple[float, float] = (0.05, 0.95)) -> dict:
    """Empirical error quantiles per forecast step, measured by backtesting on the held-out period."""
    cfg = FREQ_CONFIG[freq_key]
    H = cfg["backtest_horizon"]
    need = required_history(freq_key)
    pos_start = series.index.get_loc(first_origin)
    pos_end = len(series) - H - 1
    if pos_end <= pos_start:
        return {"low": np.full(H, np.nan), "high": np.full(H, np.nan), "mae": np.full(H, np.nan)}
    origins = np.unique(np.linspace(pos_start, pos_end, n_origins).astype(int))
    errors = np.full((len(origins), H), np.nan)
    for i, p in enumerate(origins):
        if p + 1 < need:
            continue
        hist = series.iloc[: p + 1]
        fc = recursive_forecast(model, hist, hist.index[-1], H, freq_key)
        truth = series.iloc[p + 1: p + 1 + H].to_numpy()
        errors[i, :] = truth - fc.to_numpy()
    with np.errstate(all="ignore"):
        low = np.nanquantile(errors, q[0], axis=0)
        high = np.nanquantile(errors, q[1], axis=0)
        mae = np.nanmean(np.abs(errors), axis=0)
    return {"low": low, "high": high, "mae": mae}


def band_for_horizon(bands: dict, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Extend the backtested bands past their measured length by holding the last value."""
    def ext(a):
        a = np.asarray(a, float)
        a = np.where(np.isnan(a), np.nanmean(a) if np.isfinite(a).any() else 0.0, a)
        return np.concatenate([a, np.full(max(horizon - len(a), 0), a[-1])])[:horizon]
    return ext(bands["low"]), ext(bands["high"])


# --------------------------------------------------------------------------- training
def train_and_evaluate(series: pd.Series, freq_key: str, progress: Callable[[float, str], None] | None = None,
                       n_backtest_origins: int = 40, random_state: int = RANDOM_STATE) -> dict:
    """Train every model, evaluate chronologically and return a self-contained results bundle."""
    cfg = FREQ_CONFIG[freq_key]
    say = progress or (lambda f, m: None)

    X, y = make_supervised(series, freq_key)
    if len(X) < 120:
        raise ValueError(f"only {len(X)} usable {cfg['period_name']}s of history after cleaning; at least 120 are needed.")
    tr_end, va_end = chrono_split(len(X))
    Xtr, ytr = X.iloc[:tr_end], y.iloc[:tr_end]
    Xva, yva = X.iloc[tr_end:va_end], y.iloc[tr_end:va_end]

    split = np.array(["train"] * tr_end + ["val"] * (va_end - tr_end) + ["test"] * (len(X) - va_end))
    preds = pd.DataFrame({"actual": y, "split": split})
    preds["Seasonal Naive"] = X[f"lag_{cfg['season']}"]
    preds["Naive (last value)"] = X["lag_1"]

    models = get_models(random_state)
    n_models = len(models)
    info = {}
    for i, (name, model) in enumerate(models.items()):
        say(0.05 + 0.45 * i / n_models, f"Training {name} ({cfg['label']})...")
        if name == "XGBoost":
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            info["xgb_best_iteration"] = int(model.best_iteration)
        else:
            model.fit(Xtr, ytr)
        preds[name] = np.clip(model.predict(X), 0, None)
        if hasattr(model, "set_params") and "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)  # faster single-row inference

    rows = []
    for name in BASELINE_NAMES + ML_MODEL_NAMES:
        for sp in ("train", "val", "test"):
            m = preds["split"] == sp
            rows.append({"Model": name, "Split": sp, **regression_metrics(preds.loc[m, "actual"], preds.loc[m, name])})
    metrics = pd.DataFrame(rows)

    val_rmse = metrics[(metrics.Split == "val") & metrics.Model.isin(ML_MODEL_NAMES)].set_index("Model")["RMSE"]
    best = str(val_rmse.idxmin())
    tree_rmse = val_rmse[[m for m in TREE_MODEL_NAMES if m in val_rmse.index]]
    explain_model = str(tree_rmse.idxmin())

    bands = {}
    first_origin = X.index[va_end]
    for i, (name, model) in enumerate(models.items()):
        say(0.5 + 0.45 * i / n_models, f"Backtesting {name} to calibrate uncertainty bands...")
        bands[name] = horizon_error_bands(model, series, freq_key, first_origin, n_backtest_origins)
    say(1.0, "Done")

    return {
        "freq_key": freq_key,
        "feature_names": list(X.columns),
        "models": models,
        "metrics": metrics,
        "predictions": preds,
        "best_model": best,
        "explain_model": explain_model,
        "bands": bands,
        "split_info": {
            "train_start": X.index[0], "train_end": X.index[tr_end - 1],
            "val_start": X.index[tr_end], "val_end": X.index[va_end - 1],
            "test_start": X.index[va_end], "test_end": X.index[-1],
        },
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        **info,
    }


def metrics_wide(metrics: pd.DataFrame, split: str) -> pd.DataFrame:
    out = metrics[metrics.Split == split].drop(columns="Split").set_index("Model")
    return out.sort_values("RMSE")
