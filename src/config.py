"""Central configuration for the Smart Energy Forecasting & Anomaly Detection project."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"

RAW_FILE_NAME = "household_power_consumption.txt"
HOURLY_CSV = PROCESSED_DIR / "hourly.csv"

RANDOM_STATE = 42

# Gaps (in hours) up to this length are linearly interpolated; longer gaps stay missing.
MAX_GAP_HOURS = 6
# An hour needs at least this many valid minute readings to be kept (out of 60).
MIN_VALID_MINUTES = 30
# A day needs at least this many valid hours to be kept (out of 24).
MIN_VALID_HOURS_PER_DAY = 18

# Columns that describe where the energy went (all in kWh per period).
CIRCUIT_COLUMNS = ["kitchen", "laundry", "water_heater_ac", "other"]
CIRCUIT_LABELS = {
    "kitchen": "Kitchen (oven, dishwasher, microwave)",
    "laundry": "Laundry room (washer, dryer, fridge, light)",
    "water_heater_ac": "Water heater & air-conditioner",
    "other": "Everything else (not sub-metered)",
}

# Per-granularity settings. `season` is the length of the dominant seasonal cycle in periods.
FREQ_CONFIG = {
    "hourly": {
        "label": "Hourly",
        "pandas_freq": "h",
        "period_name": "hour",
        "lags": [1, 2, 3, 6, 12, 24, 48, 168],
        "roll_windows": [6, 24, 168],
        "season": 168,
        "default_horizon": 24,
        "max_horizon": 168,
        "backtest_horizon": 48,
        "default_view_periods": 24 * 7,
    },
    "daily": {
        "label": "Daily",
        "pandas_freq": "D",
        "period_name": "day",
        "lags": [1, 2, 3, 7, 14, 21, 28],
        "roll_windows": [7, 14, 28],
        "season": 7,
        "default_horizon": 7,
        "max_horizon": 30,
        "backtest_horizon": 14,
        "default_view_periods": 60,
    },
}

ML_MODEL_NAMES = ["Linear Regression", "Random Forest", "XGBoost"]
BASELINE_NAMES = ["Seasonal Naive", "Naive (last value)"]
TREE_MODEL_NAMES = ["Random Forest", "XGBoost"]
