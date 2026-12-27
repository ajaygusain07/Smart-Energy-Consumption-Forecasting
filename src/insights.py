"""Decision-support numbers: cost, stand-by load, peak hours and rule-based recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CIRCUIT_COLUMNS, CIRCUIT_LABELS


def period_cost(df: pd.DataFrame, days: int, tariff: float, end: pd.Timestamp | None = None) -> dict:
    """kWh and cost of the last ``days`` days of data vs. the ``days`` before that."""
    s = df["consumption"].dropna()
    end = end or s.index.max()
    cur = s[(s.index > end - pd.Timedelta(days=days)) & (s.index <= end)]
    prev = s[(s.index > end - pd.Timedelta(days=2 * days)) & (s.index <= end - pd.Timedelta(days=days))]
    cur_kwh, prev_kwh = float(cur.sum()), float(prev.sum())
    change = (cur_kwh - prev_kwh) / prev_kwh * 100 if prev_kwh > 0 else np.nan
    return {"kwh": cur_kwh, "cost": cur_kwh * tariff, "prev_kwh": prev_kwh,
            "prev_cost": prev_kwh * tariff, "change_pct": change}


def standby_load(hourly: pd.DataFrame) -> dict:
    """Always-on load: the 10th percentile of night-time (00-05h) usage, in kW."""
    night = hourly.loc[hourly.index.hour < 6, "consumption"].dropna()
    if night.empty:
        return {"kw": np.nan, "share": np.nan}
    kw = float(night.quantile(0.10))
    mean = float(hourly["consumption"].mean())
    return {"kw": kw, "share": kw / mean if mean > 0 else np.nan}


def hourly_profile(hourly: pd.DataFrame) -> pd.DataFrame:
    return hourly["consumption"].groupby(hourly.index.hour).mean().rename("avg_kwh").to_frame()


def peak_hours(hourly: pd.DataFrame, n: int = 3) -> list[int]:
    return hourly_profile(hourly)["avg_kwh"].nlargest(n).index.tolist()


def circuit_shares(df: pd.DataFrame) -> pd.Series | None:
    cols = [c for c in CIRCUIT_COLUMNS if c in df.columns]
    if not cols:
        return None
    tot = df[cols].sum()
    return (tot / tot.sum()).rename(index=CIRCUIT_LABELS)


def anomaly_waste(anoms: pd.DataFrame, tariff: float) -> dict:
    """Energy above expectation during flagged spikes."""
    sp = anoms[anoms["is_anomaly"] & (anoms["residual"] > 0)]
    kwh = float(sp["residual"].sum())
    return {"events": int(len(sp)), "kwh": kwh, "cost": kwh * tariff}


def recommendations(hourly: pd.DataFrame, waste: dict | None, tariff: float, currency: str) -> list[str]:
    recs = []
    sb = standby_load(hourly)
    if pd.notna(sb["kw"]):
        yearly = sb["kw"] * 24 * 365
        recs.append(f"**Cut always-on load.** Your night-time base load is about {sb['kw'] * 1000:.0f} W "
                    f"({sb['share'] * 100:.0f}% of average usage) - roughly {yearly:,.0f} kWh "
                    f"({currency}{yearly * tariff:,.0f}) per year. Unplug or switch off idle devices overnight.")
    prof = hourly_profile(hourly)["avg_kwh"]
    if not prof.empty:
        ph = peak_hours(hourly)
        ratio = prof.max() / prof.mean()
        recs.append(f"**Shift flexible loads away from the peak.** Usage peaks around "
                    f"{', '.join(f'{h:02d}:00' for h in sorted(ph))} (up to {ratio:.1f}x the daily average). "
                    f"Move laundry, dishwashing and water heating outside these hours.")
    shares = circuit_shares(hourly)
    if shares is not None:
        top, val = shares.idxmax(), shares.max()
        if val > 0.3:
            recs.append(f"**Look at your biggest circuit.** {top} accounts for {val * 100:.0f}% of consumption - "
                        f"efficiency upgrades or timers there give the largest savings.")
    if waste and waste["events"] > 0:
        recs.append(f"**Act on the alerts.** {waste['events']} usage spikes were flagged, together "
                    f"{waste['kwh']:,.0f} kWh above expectation ({currency}{waste['cost']:,.0f}). "
                    f"Check the Anomalies tab for the circuits and times involved.")
    return recs
