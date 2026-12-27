import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_hourly(days: int = 150, seed: int = 0) -> pd.DataFrame:
    """Synthetic household: morning + evening peaks, weekend uplift, noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=days * 24, freq="h")
    h = idx.hour.to_numpy()
    base = 0.4 + 1.2 * np.exp(-((h - 19) ** 2) / 6) + 0.6 * np.exp(-((h - 7) ** 2) / 4)
    base = base * np.where(idx.dayofweek >= 5, 1.25, 1.0)
    y = np.clip(base + rng.normal(0, 0.12, len(idx)), 0.05, None)
    df = pd.DataFrame({"consumption": y}, index=idx)
    df.index.name = "timestamp"
    df["imputed"] = False
    return df


@pytest.fixture(scope="session")
def hourly():
    return make_hourly()


@pytest.fixture(scope="session")
def trained(hourly):
    from src.forecasting import train_and_evaluate
    from src.pipeline import prepare_series
    series = prepare_series(hourly, "hourly")
    return series, train_and_evaluate(series, "hourly", n_backtest_origins=6)
