import io

import numpy as np
import pandas as pd
import pytest

from src.data import fill_short_gaps, load_uploaded, to_daily, to_hourly, quality_report


def test_short_gaps_filled_long_gaps_kept():
    idx = pd.date_range("2020-01-01", periods=40, freq="h")
    s = pd.Series(np.arange(40, dtype=float), index=idx)
    s.iloc[5:8] = np.nan      # 3-hour gap -> fill
    s.iloc[20:30] = np.nan    # 10-hour gap -> keep
    out, mask = fill_short_gaps(s, max_gap=6)
    assert out.iloc[5:8].notna().all() and mask.iloc[5:8].all()
    assert out.iloc[20:30].isna().all() and not mask.iloc[20:30].any()
    assert out.iloc[6] == pytest.approx(6.0)


def _minute_frame(hours=48):
    idx = pd.date_range("2021-03-01", periods=hours * 60, freq="min", name="timestamp")
    return pd.DataFrame({"Global_active_power": 1.2, "Global_reactive_power": 0.1, "Voltage": 240.0,
                         "Global_intensity": 5.0, "Sub_metering_1": 1.0, "Sub_metering_2": 2.0,
                         "Sub_metering_3": 6.0}, index=idx)


def test_to_hourly_units_and_other():
    h = to_hourly(_minute_frame())
    assert h["consumption"].iloc[0] == pytest.approx(1.2)            # 1.2 kW for an hour = 1.2 kWh
    assert h["kitchen"].iloc[0] == pytest.approx(1 * 60 / 1000)      # 1 Wh/min -> 0.06 kWh/h
    assert h["other"].iloc[0] == pytest.approx(1.2 - 0.06 - 0.12 - 0.36)
    assert len(h) == 48


def test_hours_with_too_few_minutes_become_nan():
    m = _minute_frame(6)
    m.iloc[60:100, m.columns.get_loc("Global_active_power")] = np.nan   # 40 of 60 minutes missing
    h = to_hourly(m)
    assert h["consumption"].iloc[1] != h["consumption"].iloc[1] or h["imputed"].iloc[1]  # NaN or interpolated


def test_to_daily_requires_enough_hours(hourly):
    d = to_daily(hourly)
    assert d["consumption"].iloc[0] == pytest.approx(hourly["consumption"].iloc[:24].mean() * 24)
    h2 = hourly.copy()
    h2.iloc[:10, h2.columns.get_loc("consumption")] = np.nan
    h2["imputed"] = False
    assert np.isnan(to_daily(h2)["consumption"].iloc[0])


def test_upload_generic_csv(hourly):
    csv = hourly[["consumption"]].rename(columns={"consumption": "kWh"}).to_csv().encode()
    out = load_uploaded(io.BytesIO(csv))
    assert len(out) == len(hourly)
    assert out["consumption"].iloc[3] == pytest.approx(hourly["consumption"].iloc[3], abs=1e-6)


def test_upload_too_short_rejected(hourly):
    csv = hourly[["consumption"]].iloc[:100].to_csv().encode()
    with pytest.raises(ValueError):
        load_uploaded(io.BytesIO(csv))


def test_upload_uci_format():
    lines = ["Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"]
    for i in range(24 * 60 * 50):
        t = pd.Timestamp("2008-01-01") + pd.Timedelta(minutes=i)
        lines.append(f"{t:%d/%m/%Y};{t:%H:%M:%S};1.000;0.100;240.0;4.2;0.0;1.0;2.0")
    out = load_uploaded(io.BytesIO("\n".join(lines).encode()))
    assert len(out) == 24 * 50 and "kitchen" in out.columns


def test_quality_report(hourly):
    q = quality_report(hourly)
    assert q["periods"] == len(hourly) and q["missing"] == 0
