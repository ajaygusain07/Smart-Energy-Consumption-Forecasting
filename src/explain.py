"""Explainability: SHAP values -> grouped, plain-language reasons."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import shap

from .config import CIRCUIT_LABELS, FREQ_CONFIG

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["", "January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

CIRCUIT_HINTS = {
    "kitchen": "an oven, dishwasher or microwave running longer than usual",
    "laundry": "a washing machine, tumble dryer or fridge/freezer cycle running unusually",
    "water_heater_ac": "the electric water heater or air-conditioner running longer or harder than normal",
    "other": "loads that are not sub-metered (e.g. space heaters, lighting, TV, computers, cooking hobs)",
}


def build_explainer(model) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def shap_for(explainer: shap.TreeExplainer, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP matrix (rows x features) and the base value (average model output)."""
    sv = explainer(X, check_additivity=False)
    base = float(np.ravel(sv.base_values)[0])
    return np.asarray(sv.values), base


# --------------------------------------------------------------------------- grouping
def _unit_name(freq_key: str, n: int) -> str:
    name = FREQ_CONFIG[freq_key]["period_name"]
    return name if n == 1 else f"{name}s"


def feature_group(name: str, freq_key: str) -> str:
    """Map a raw feature to a human concept so credit can be summed per concept."""
    if name in ("hour", "hour_sin", "hour_cos"):
        return "Time of day"
    if name in ("dayofweek", "dow_sin", "dow_cos", "is_weekend"):
        return "Day of week"
    if name == "month":
        return "Season / month"
    m = re.fullmatch(r"lag_(\d+)", name)
    if m:
        k = int(m.group(1))
        if freq_key == "hourly":
            if k <= 3: return "Usage in the last 3 hours"
            if k <= 12: return "Usage 6-12 hours ago"
            if k <= 48: return "Same time yesterday / 2 days ago"
            return "Same time last week"
        if k <= 3: return "Usage in the last 3 days"
        return "Same weekday in earlier weeks"
    m = re.fullmatch(r"roll_(mean|std)_(\d+)", name)
    if m:
        w = int(m.group(2))
        if freq_key == "hourly":
            return {6: "Average level, last 6 hours", 24: "Average level, last 24 hours"}.get(w, "Average level, last week")
        return {7: "Average level, last week", 14: "Average level, last 2 weeks"}.get(w, "Average level, last 4 weeks")
    return name


def feature_phrase(name: str, x: pd.Series, freq_key: str, unit: str = "kWh") -> str:
    """Describe one feature value in plain English."""
    if name in ("hour", "hour_sin", "hour_cos"):
        return f"it is {int(x['hour']):02d}:00" if "hour" in x else "the time of day"
    if name in ("dayofweek", "dow_sin", "dow_cos", "is_weekend"):
        return f"it is a {DAY_NAMES[int(x['dayofweek'])]}" + (" (weekend)" if x["is_weekend"] else "")
    if name == "month":
        return f"the season ({MONTH_NAMES[int(x['month'])]})"
    m = re.fullmatch(r"lag_(\d+)", name)
    if m:
        k = int(m.group(1))
        if freq_key == "hourly" and k % 168 == 0:
            ago = f"{k // 168} week{'s' if k > 168 else ''}"
        elif freq_key == "hourly" and k % 24 == 0:
            ago = f"{k // 24} day{'s' if k > 24 else ''}"
        elif freq_key == "daily" and k % 7 == 0:
            ago = f"{k // 7} week{'s' if k > 7 else ''}"
        else:
            ago = f"{k} {_unit_name(freq_key, k)}"
        return f"usage {ago} earlier was {x[name]:.2f} {unit}"
    m = re.fullmatch(r"roll_(mean|std)_(\d+)", name)
    if m:
        kind, w = m.group(1), int(m.group(2))
        if kind == "mean":
            return f"the average over the previous {w} {_unit_name(freq_key, w)} was {x[name]:.2f} {unit}"
        return f"usage over the previous {w} {_unit_name(freq_key, w)} varied by {x[name]:.2f} {unit}"
    return name


def group_contributions(names: list[str], shap_row: np.ndarray, x: pd.Series, freq_key: str,
                        unit: str = "kWh") -> pd.DataFrame:
    """Sum SHAP values per concept; keep the phrase of the strongest feature in each concept."""
    df = pd.DataFrame({"feature": names, "shap": shap_row})
    df["group"] = [feature_group(n, freq_key) for n in names]
    rows = []
    for g, part in df.groupby("group"):
        top = part.loc[part["shap"].abs().idxmax(), "feature"]
        rows.append({"group": g, "contribution": float(part["shap"].sum()),
                     "detail": feature_phrase(top, x, freq_key, unit)})
    out = pd.DataFrame(rows)
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def global_importance(shap_values: np.ndarray, names: list[str], freq_key: str, grouped: bool = True) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({"feature": names, "importance": mean_abs})
    if grouped:
        df["feature"] = [feature_group(n, freq_key) for n in names]
        df = df.groupby("feature", as_index=False)["importance"].sum()
    return df.sort_values("importance", ascending=True).reset_index(drop=True)


# --------------------------------------------------------------------------- narratives
def _fmt_ts(ts: pd.Timestamp, freq_key: str) -> str:
    return ts.strftime("%a %d %b %Y, %H:%M") if freq_key == "hourly" else ts.strftime("%a %d %b %Y")


def explain_prediction_text(ts: pd.Timestamp, x: pd.Series, shap_row: np.ndarray, base: float,
                            prediction: float, names: list[str], freq_key: str,
                            unit: str = "kWh", top_n: int = 3) -> str:
    groups = group_contributions(names, shap_row, x, freq_key, unit)
    diff = prediction - base
    side = "above" if diff >= 0 else "below"
    lines = [f"For **{_fmt_ts(ts, freq_key)}** the model expects **{prediction:.2f} {unit}**, "
             f"which is {abs(diff):.2f} {unit} {side} its average prediction ({base:.2f} {unit}). "
             f"The main reasons:"]
    for i, r in groups.head(top_n).iterrows():
        arrow = "pushes the forecast up" if r["contribution"] > 0 else "pulls the forecast down"
        lines.append(f"{i + 1}. **{r['group']}** - {r['detail']}; this {arrow} by {abs(r['contribution']):.2f} {unit}.")
    return "\n".join(lines)


def anomaly_narrative(ts: pd.Timestamp, row: pd.Series, excess: pd.Series | None, freq_key: str,
                      unit: str = "kWh") -> str:
    when = _fmt_ts(ts, freq_key)
    resid, pct = float(row["residual"]), float(row["residual_pct"])
    typical = row.get("typical", np.nan)
    kind = "higher" if resid >= 0 else "lower"
    text = (f"On **{when}** consumption was **{row['actual']:.2f} {unit}**, "
            f"**{abs(resid):.2f} {unit} ({abs(pct):.0f}%) {kind}** than the model expected ({row['expected']:.2f} {unit})")
    if pd.notna(typical) and typical > 0:
        text += f" and {row['actual'] / typical:.1f}x the typical value for this time ({typical:.2f} {unit})"
    text += f". Severity: **{row['severity'] or 'n/a'}**."
    if resid >= 0:
        if excess is not None and len(excess) and excess.iloc[0] > 0.05:
            top = excess.index[0]
            text += (f"\n\nMost of the extra energy came from the **{CIRCUIT_LABELS.get(top, top)}** circuit "
                     f"(+{excess.iloc[0]:.2f} {unit} vs typical). A likely cause is {CIRCUIT_HINTS.get(top, 'an appliance on that circuit')}.")
        else:
            text += "\n\nNo single circuit stands out; check for appliances left running or a faulty device."
    else:
        text += ("\n\nUsage was far below normal. Possible causes: the home was empty (holiday), a power cut, "
                 "or a meter / data-recording problem.")
    return text
