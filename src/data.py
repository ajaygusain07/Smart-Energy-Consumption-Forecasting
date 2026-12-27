"""Data loading, cleaning and aggregation.

The raw UCI file holds one reading per minute. We convert it into a clean, regularly spaced
*hourly* table (the base of everything else) and derive a *daily* table from it.

Units used throughout the project
---------------------------------
* ``consumption``      energy used in the period, kWh (for an hour this equals the average kW)
* ``kitchen`` ...      energy of each sub-metered circuit, kWh per period
* ``other``            energy not covered by any sub-meter (consumption - sum of circuits), kWh
* ``voltage``          mean voltage (V), hourly only
* ``imputed``          True where the consumption value was filled by interpolation
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .config import (
    CIRCUIT_COLUMNS,
    MAX_GAP_HOURS,
    MIN_VALID_HOURS_PER_DAY,
    MIN_VALID_MINUTES,
)

UCI_COLUMNS = [
    "Date", "Time", "Global_active_power", "Global_reactive_power",
    "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]


# --------------------------------------------------------------------------- loading
def load_raw_uci(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Read the UCI 'Individual household electric power consumption' file (minute level)."""
    df = pd.read_csv(source, sep=";", na_values=["?", ""], low_memory=False)
    missing = set(UCI_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Not a UCI household power file - missing columns: {sorted(missing)}")
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"])
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    df = df.astype(float).sort_index()
    return df[~df.index.duplicated(keep="first")]


def fill_short_gaps(s: pd.Series, max_gap: int = MAX_GAP_HOURS) -> tuple[pd.Series, pd.Series]:
    """Linearly interpolate only the gaps that are at most ``max_gap`` periods long.

    Returns the filled series and a boolean mask marking which values were filled. Longer gaps
    (e.g. a week-long power cut or meter outage) are left as NaN instead of inventing data.
    """
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fill_mask = isna & (run_len <= max_gap)
    interpolated = s.interpolate(method="time", limit_area="inside")
    out = s.copy()
    out.loc[fill_mask] = interpolated.loc[fill_mask]
    fill_mask = fill_mask & out.notna()
    return out, fill_mask


def to_hourly(minute: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the minute-level UCI table into the clean hourly table."""
    g = minute.resample("h")
    n_valid = g["Global_active_power"].count()
    hourly = pd.DataFrame({
        "consumption": g["Global_active_power"].mean(),            # mean kW over 1 h == kWh
        "kitchen": g["Sub_metering_1"].mean() * 60 / 1000,         # Wh/min -> kWh/h
        "laundry": g["Sub_metering_2"].mean() * 60 / 1000,
        "water_heater_ac": g["Sub_metering_3"].mean() * 60 / 1000,
        "reactive": g["Global_reactive_power"].mean(),
        "voltage": g["Voltage"].mean(),
    })
    hourly.loc[n_valid < MIN_VALID_MINUTES, :] = np.nan
    return _finalise_hourly(hourly)


def _finalise_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    hourly = hourly.asfreq("h")
    filled_cols = {}
    imputed = pd.Series(False, index=hourly.index)
    for col in hourly.columns:
        filled, mask = fill_short_gaps(hourly[col])
        filled_cols[col] = filled
        if col == "consumption":
            imputed = mask
    out = pd.DataFrame(filled_cols)
    if {"kitchen", "laundry", "water_heater_ac"}.issubset(out.columns):
        subs = out[["kitchen", "laundry", "water_heater_ac"]].sum(axis=1, skipna=False)
        out["other"] = (out["consumption"] - subs).clip(lower=0)
    out["imputed"] = imputed.astype(bool)
    ordered = [c for c in ["consumption", *CIRCUIT_COLUMNS, "reactive", "voltage"] if c in out.columns]
    return out[ordered + ["imputed"]]


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Derive the daily table (kWh/day) from the hourly table."""
    valid_hours = hourly["consumption"].notna().resample("D").sum()
    energy_cols = [c for c in ["consumption", *CIRCUIT_COLUMNS] if c in hourly.columns]
    daily = hourly[energy_cols].resample("D").mean() * 24
    daily.loc[valid_hours < MIN_VALID_HOURS_PER_DAY, :] = np.nan
    daily["imputed"] = hourly["imputed"].astype(int).resample("D").max().astype(bool)
    return daily.asfreq("D")


def frame_for(hourly: pd.DataFrame, freq_key: str) -> pd.DataFrame:
    return hourly if freq_key == "hourly" else to_daily(hourly)


# --------------------------------------------------------------------------- persistence
def save_hourly(hourly: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(path, index_label="timestamp", float_format="%.5f")


def load_hourly_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    df = df.asfreq("h")
    if "imputed" in df.columns:
        df["imputed"] = df["imputed"].fillna(False).astype(bool)
    else:
        df["imputed"] = False
    return df


# --------------------------------------------------------------------------- user uploads
_TS_HINTS = ("timestamp", "datetime", "date_time", "date", "time")
_VALUE_HINTS = ("consumption", "global_active_power", "power", "energy", "kwh", "usage", "load", "value")


def load_uploaded(file: BinaryIO, min_hours: int = 24 * 45) -> pd.DataFrame:
    """Turn an uploaded file into the hourly table.

    Accepted formats
    ----------------
    1. The original UCI ``household_power_consumption.txt`` (semicolon separated).
    2. Any CSV with a timestamp column and one numeric consumption column (kWh or average kW).
       Data finer than one hour is averaged to hourly.
    """
    raw = file.read()
    head = raw[:2000].decode("utf-8", errors="ignore")
    if "Global_active_power" in head and ";" in head:
        return to_hourly(load_raw_uci(io.BytesIO(raw)))

    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    if df.shape[1] < 2:
        raise ValueError("The CSV needs at least two columns: a timestamp and a consumption value.")

    lowered = {c: str(c).strip().lower() for c in df.columns}
    ts_col = next((c for h in _TS_HINTS for c, l in lowered.items() if l == h), df.columns[0])
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    if ts.notna().mean() < 0.9:
        raise ValueError(f"Could not read timestamps from column '{ts_col}'.")

    numeric = df.drop(columns=[ts_col]).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.empty:
        raise ValueError("No numeric consumption column found.")
    val_col = next((c for h in _VALUE_HINTS for c in numeric.columns if str(c).strip().lower() == h),
                   numeric.columns[0])

    series = pd.Series(numeric[val_col].to_numpy(float), index=pd.DatetimeIndex(ts), name="consumption")
    series = series[series.index.notna()].sort_index()
    series = series[~series.index.duplicated(keep="first")]
    hourly = series.resample("h").mean().to_frame()
    if hourly["consumption"].notna().sum() < min_hours:
        raise ValueError(f"Need at least {min_hours} hours of data (about {min_hours // 24} days).")
    out = _finalise_hourly(hourly)
    # trim leading/trailing NaN
    valid = out["consumption"].notna()
    return out.loc[valid.idxmax(): valid[::-1].idxmax()]


# --------------------------------------------------------------------------- reporting
def quality_report(df: pd.DataFrame) -> dict:
    s = df["consumption"]
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    longest = int(isna.groupby(run_id).sum().max()) if isna.any() else 0
    return {
        "start": s.index.min(),
        "end": s.index.max(),
        "periods": int(len(s)),
        "missing": int(isna.sum()),
        "missing_pct": float(isna.mean() * 100),
        "imputed": int(df["imputed"].sum()) if "imputed" in df else 0,
        "longest_gap": longest,
    }


def data_signature(df: pd.DataFrame) -> str:
    """Short fingerprint of a table, used to detect stale cached models."""
    s = df["consumption"]
    payload = f"{s.index[0]}|{s.index[-1]}|{len(s)}|{s.sum():.3f}|{s.count()}"
    return hashlib.md5(payload.encode()).hexdigest()[:12]
