"""Glue: build/load the cached results bundle for a dataset + granularity."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from .config import FREQ_CONFIG, MODELS_DIR
from .data import data_signature, frame_for
from .forecasting import train_and_evaluate


def prepare_series(df: pd.DataFrame, freq_key: str) -> pd.Series:
    s = df["consumption"].astype(float)
    s = s.asfreq(FREQ_CONFIG[freq_key]["pandas_freq"])
    return s.rename("consumption")


def bundle_path(freq_key: str, cache_dir: Path = MODELS_DIR) -> Path:
    return Path(cache_dir) / f"bundle_{freq_key}.joblib"


def _is_valid(bundle: dict, signature: str) -> bool:
    v = bundle.get("versions", {})
    return (bundle.get("signature") == signature
            and v.get("sklearn") == sklearn.__version__
            and v.get("xgboost") == xgboost.__version__)


def get_bundle(hourly: pd.DataFrame, freq_key: str, cache_dir: Path | None = MODELS_DIR,
               force: bool = False, progress: Callable[[float, str], None] | None = None) -> dict:
    """Load the cached bundle if it matches the data and library versions, else train and cache."""
    frame = frame_for(hourly, freq_key)
    signature = data_signature(frame)
    path = bundle_path(freq_key, cache_dir) if cache_dir else None
    if path and path.exists() and not force:
        try:
            bundle = joblib.load(path)
            if _is_valid(bundle, signature):
                return bundle
        except Exception:
            pass  # corrupted / incompatible cache -> retrain
    series = prepare_series(frame, freq_key)
    bundle = train_and_evaluate(series, freq_key, progress=progress)
    bundle["signature"] = signature
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path, compress=3)
    return bundle


def expected_frame(bundle: dict, model_name: str | None = None) -> pd.DataFrame:
    """Frame of actual vs one-step-ahead expected values for the chosen model."""
    name = model_name or bundle["best_model"]
    p = bundle["predictions"]
    return pd.DataFrame({"actual": p["actual"], "expected": p[name], "split": p["split"]})
