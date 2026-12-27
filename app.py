"""Smart Energy Consumption Forecasting & Anomaly Detection - interactive Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import io
import warnings
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import shap
import streamlit as st

from src import insights
from src.anomaly import DIRECTIONS, METHODS, circuit_excess, detect_anomalies
from src.config import (
    CIRCUIT_LABELS, FREQ_CONFIG, HOURLY_CSV, ML_MODEL_NAMES, MODELS_DIR, RAW_DIR, RAW_FILE_NAME,
    TREE_MODEL_NAMES,
)
from src.data import (
    data_signature, frame_for, load_hourly_csv, load_raw_uci, load_uploaded, quality_report,
    save_hourly, to_daily, to_hourly,
)
from src.explain import (
    anomaly_narrative, build_explainer, explain_prediction_text, global_importance,
    group_contributions, shap_for,
)
from src.features import make_supervised
from src.forecasting import band_for_horizon, metrics_wide, recursive_forecast
from src.pipeline import expected_frame, get_bundle, prepare_series

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Smart Energy Forecasting & Anomaly Detection", page_icon="⚡", layout="wide")

COLORS = {"actual": "#1f77b4", "forecast": "#ff7f0e", "anomaly": "#d62728", "band": "rgba(255,127,14,0.18)"}


# =========================================================================== cached loaders
@st.cache_data(show_spinner=False)
def load_default_hourly() -> pd.DataFrame | None:
    if HOURLY_CSV.exists():
        return load_hourly_csv(HOURLY_CSV)
    raw = RAW_DIR / RAW_FILE_NAME
    if raw.exists():
        hourly = to_hourly(load_raw_uci(raw))
        save_hourly(hourly, HOURLY_CSV)
        return hourly
    return None


@st.cache_data(show_spinner=False)
def parse_upload(name: str, content: bytes) -> pd.DataFrame:
    return load_uploaded(io.BytesIO(content))


@st.cache_resource(show_spinner=False)
def cached_bundle(signature: str, freq_key: str, persist: bool, _hourly: pd.DataFrame) -> dict:
    return get_bundle(_hourly, freq_key, MODELS_DIR if persist else None)


@st.cache_data(show_spinner=False)
def cached_supervised(signature: str, freq_key: str, _series: pd.Series):
    return make_supervised(_series, freq_key)


@st.cache_resource(show_spinner=False)
def cached_explainer(signature: str, freq_key: str, model_name: str, _model):
    return build_explainer(_model)


@st.cache_data(show_spinner=False)
def cached_global_shap(signature: str, freq_key: str, model_name: str, _model, _X: pd.DataFrame):
    sample = _X.sample(min(600, len(_X)), random_state=0).sort_index()
    sv, base = shap_for(cached_explainer(signature, freq_key, model_name, _model), sample)
    return sample, sv


@st.cache_data(show_spinner=False)
def cached_anomalies(signature: str, freq_key: str, model_name: str, method: str, threshold: float,
                     contamination: float, direction: str, _frame: pd.DataFrame, _series: pd.Series):
    return detect_anomalies(_frame, _series, freq_key, method, threshold, contamination, direction)


# =========================================================================== small helpers
def scatter(x, y, **kw):
    cls = go.Scattergl if len(x) > 6000 else go.Scatter
    return cls(x=x, y=y, **kw)


def style_fig(fig: go.Figure, height: int = 380, ytitle: str = "") -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), yaxis_title=ytitle)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch")


def date_range_input(label: str, lo: pd.Timestamp, hi: pd.Timestamp, start: pd.Timestamp, key: str):
    val = st.date_input(label, value=(max(start, lo).date(), hi.date()), min_value=lo.date(),
                        max_value=hi.date(), key=key)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return pd.Timestamp(val[0]), pd.Timestamp(val[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    st.info("Pick both a start and an end date.")
    return None


def fmt_ts(ts: pd.Timestamp, freq_key: str) -> str:
    return ts.strftime("%d %b %Y %H:%M") if freq_key == "hourly" else ts.strftime("%d %b %Y")


# =========================================================================== sidebar & setup
def sidebar_and_context() -> SimpleNamespace:
    st.sidebar.title("⚡ Smart Energy")
    st.sidebar.caption("Forecasting · Anomaly detection · Explainable AI")

    source = st.sidebar.radio("Data source", ["Bundled UCI household dataset", "Upload my own data"])
    persist = True
    if source.startswith("Upload"):
        up = st.sidebar.file_uploader(
            "Upload CSV / UCI .txt", type=["csv", "txt"],
            help="CSV with a timestamp column and one consumption column (kWh or kW), or the original "
                 "UCI household_power_consumption.txt")
        if up is None:
            st.info("Upload a file in the sidebar to continue - or switch back to the bundled dataset. "
                    "See the README for the accepted formats.")
            st.stop()
        try:
            hourly = parse_upload(up.name, up.getvalue())
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read that file: {e}")
            st.stop()
        persist = False
    else:
        hourly = load_default_hourly()
        if hourly is None:
            st.error("No dataset found.")
            st.markdown(f"Place the UCI file at `data/raw/{RAW_FILE_NAME}` (see README), then reload.")
            st.stop()

    freq_label = st.sidebar.radio("Forecast granularity", ["Hourly", "Daily"], horizontal=True)
    freq_key = freq_label.lower()
    cfg = FREQ_CONFIG[freq_key]

    df = frame_for(hourly, freq_key)
    signature = data_signature(df)
    try:
        with st.spinner(f"Preparing {freq_label.lower()} models (the first run takes about a minute, then it is cached)..."):
            bundle = cached_bundle(signature, freq_key, persist, hourly)
    except ValueError as e:
        st.error(f"Cannot build {freq_label.lower()} models: {e}")
        st.info("Try the **Hourly** granularity or provide a longer history (a year or more works best).")
        st.stop()
    series = prepare_series(df, freq_key)

    st.sidebar.divider()
    default_idx = ML_MODEL_NAMES.index(bundle["best_model"])
    model_name = st.sidebar.selectbox("Forecast model", ML_MODEL_NAMES, index=default_idx,
                                      help="The best model on the validation set is pre-selected.")
    st.sidebar.caption(f"Best on validation data: **{bundle['best_model']}**")

    st.sidebar.divider()
    st.sidebar.subheader("Tariff")
    currency = st.sidebar.text_input("Currency symbol", value="$", max_chars=3)
    tariff = st.sidebar.number_input(f"Price per kWh ({currency})", min_value=0.0, value=0.15, step=0.01)

    return SimpleNamespace(hourly=hourly, df=df, series=series, freq_key=freq_key, cfg=cfg, bundle=bundle,
                           signature=signature, model_name=model_name, tariff=tariff, currency=currency,
                           unit="kWh")


# =========================================================================== tab: overview
def tab_overview(c: SimpleNamespace) -> None:
    q = quality_report(c.df)
    daily = to_daily(c.hourly)
    k = st.columns(5)
    k[0].metric("Period covered", f"{(q['end'] - q['start']).days:,} days", f"{q['start']:%b %Y} → {q['end']:%b %Y}")
    k[1].metric("Avg. daily usage", f"{daily['consumption'].mean():.1f} kWh")
    k[2].metric("Peak hour (avg.)", f"{insights.peak_hours(c.hourly, 1)[0]:02d}:00")
    k[3].metric("Missing data", f"{q['missing_pct']:.2f}%", f"{q['imputed']:,} filled by interpolation", delta_color="off")
    k[4].metric("Longest gap", f"{q['longest_gap']:,} {c.cfg['period_name']}s")

    st.subheader("Consumption over time")
    c1, c2 = st.columns([2, 1])
    options = ["Hourly", "Daily", "Weekly", "Monthly"] if c.freq_key == "hourly" else ["Daily", "Weekly", "Monthly"]
    agg = c1.selectbox("Aggregate by", options, index=options.index("Daily"))
    rng = date_range_input("Date range", c.df.index.min(), c.df.index.max(), c.df.index.min(), "ov_range")
    if rng is None:
        return
    rule = {"Hourly": "h", "Daily": "D", "Weekly": "W", "Monthly": "MS"}[agg]
    s = c.df.loc[rng[0]:rng[1], "consumption"].resample(rule).sum(min_count=1)
    fig = go.Figure(scatter(s.index, s.values, mode="lines", name="Energy", line=dict(color=COLORS["actual"], width=1.4)))
    show(style_fig(fig, 340, f"{agg} energy (kWh)"))

    st.subheader("When and where is energy used?")
    a, b = st.columns(2)
    with a:
        src = c.df.loc[rng[0]:rng[1], "consumption"].dropna()
        if c.freq_key == "hourly":
            pv = src.groupby([src.index.dayofweek, src.index.hour]).mean().unstack()
            xlabel, title = "Hour of day", "Average kWh by weekday and hour"
        else:
            pv = src.groupby([src.index.dayofweek, src.index.month]).mean().unstack()
            xlabel, title = "Month", "Average kWh/day by weekday and month"
        pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(pv.index)] if len(pv.index) == 7 else pv.index
        fig2, ax = plt.subplots(figsize=(7, 3.6))
        sns.heatmap(pv, cmap="YlOrRd", ax=ax, cbar_kws={"label": "kWh"})
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        ax.set_title(title, fontsize=10)
        st.pyplot(fig2)
        plt.close(fig2)
    with b:
        shares = insights.circuit_shares(c.df.loc[rng[0]:rng[1]])
        if shares is not None:
            fig3 = go.Figure(go.Pie(labels=shares.index, values=(shares * 100).round(1), hole=0.5, sort=False))
            fig3.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), title="Share of energy by circuit",
                               legend=dict(orientation="h", y=-0.1))
            show(fig3)
        else:
            st.info("Circuit breakdown is only available for datasets with sub-metering (like the UCI data).")

    m1, m2 = st.columns(2)
    with m1:
        by_month = daily["consumption"].groupby(daily.index.month).mean()
        fig4 = go.Figure(go.Bar(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: len(by_month)]
                                if len(by_month) == 12 else by_month.index, y=by_month.values,
                                marker_color=COLORS["actual"]))
        fig4.update_layout(title="Average daily usage by month of year", height=300, margin=dict(l=10, r=10, t=40, b=10),
                           yaxis_title="kWh / day")
        show(fig4)
    with m2:
        prof = c.hourly["consumption"].groupby([c.hourly.index.hour, c.hourly.index.dayofweek >= 5]).mean().unstack()
        fig5 = go.Figure()
        if False in prof.columns:
            fig5.add_trace(go.Scatter(x=prof.index, y=prof[False], name="Weekday", mode="lines+markers"))
        if True in prof.columns:
            fig5.add_trace(go.Scatter(x=prof.index, y=prof[True], name="Weekend", mode="lines+markers"))
        fig5.update_layout(title="Daily load profile", height=300, margin=dict(l=10, r=10, t=40, b=10),
                           xaxis_title="Hour of day", yaxis_title="Avg kWh", legend=dict(orientation="h", y=1.1))
        show(fig5)

    with st.expander("Data quality & preview"):
        st.write(f"**Rows:** {q['periods']:,} · **Missing:** {q['missing']:,} ({q['missing_pct']:.2f}%) · "
                 f"**Interpolated (gaps ≤ 6 h):** {q['imputed']:,} · **Longest gap:** {q['longest_gap']:,} "
                 f"{c.cfg['period_name']}s (long gaps are left empty rather than invented).")
        st.dataframe(c.df.tail(200).round(3), width="stretch")
        st.download_button("Download cleaned data (CSV)", c.df.to_csv().encode(), f"cleaned_{c.freq_key}.csv", "text/csv")


# =========================================================================== tab: forecast
def tab_forecast(c: SimpleNamespace) -> None:
    b, cfg = c.bundle, c.cfg
    si = b["split_info"]
    st.caption(f"Chronological split · train {si['train_start']:%b %Y}–{si['train_end']:%b %Y} · "
               f"validation until {si['val_end']:%b %Y} · **test {si['test_start']:%d %b %Y}–{si['test_end']:%d %b %Y}** "
               "(never seen during training).")

    st.subheader("Model comparison")
    split = st.radio("Evaluate on", ["test", "val"], format_func=lambda x: "Test set (unseen)" if x == "test" else "Validation set",
                     horizontal=True)
    tbl = metrics_wide(b["metrics"], split)
    st.dataframe(
        tbl.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}", "sMAPE %": "{:.1f}"})
        .highlight_min(subset=["MAE", "RMSE", "sMAPE %"], color="#c8e6c9").highlight_max(subset=["R2"], color="#c8e6c9"),
        width="stretch")
    st.caption(f"Errors are in kWh per {cfg['period_name']}. *Seasonal Naive* repeats the value from one "
               f"week earlier; *Naive* repeats the previous value - "
               "good models must beat both.")
    best_rmse = tbl.loc[b["best_model"], "RMSE"]
    naive = tbl.loc["Naive (last value)", "RMSE"]
    st.success(f"**{b['best_model']}** is the best model - its RMSE is {(1 - best_rmse / naive) * 100:.0f}% lower than the naive baseline.")

    st.subheader("Actual vs predicted (one step ahead)")
    p = b["predictions"]
    test = p[p["split"] == "test"]
    cA, cB = st.columns([1, 2])
    with cA:
        default_start = max(test.index[0], test.index[-1] - pd.Timedelta(days=7 if c.freq_key == "hourly" else 60))
        rng = date_range_input("Window (test period)", test.index[0], test.index[-1], default_start, "fc_range")
    with cB:
        shown = st.multiselect("Series to show", ML_MODEL_NAMES + ["Seasonal Naive", "Naive (last value)"], default=[c.model_name])
    if rng is not None:
        w = p.loc[rng[0]:rng[1]]
        fig = go.Figure(scatter(w.index, w["actual"], mode="lines", name="Actual", line=dict(color="#222", width=2)))
        for m in shown:
            fig.add_trace(scatter(w.index, w[m], mode="lines", name=m, line=dict(width=1.5, dash="dot" if "Naive" in m else "solid")))
        show(style_fig(fig, 380, f"Energy per {cfg['period_name']} (kWh)"))

    d1, d2 = st.columns(2)
    t = test.copy()
    t["err"] = t["actual"] - t[c.model_name]
    with d1:
        lim = float(max(t["actual"].max(), t[c.model_name].max()))
        fig = go.Figure(go.Scattergl(x=t["actual"], y=t[c.model_name], mode="markers", marker=dict(size=4, opacity=0.4)))
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="red", dash="dash"), name="perfect"))
        fig.update_layout(title=f"{c.model_name}: predicted vs actual (test)", height=330, showlegend=False,
                          xaxis_title="Actual (kWh)", yaxis_title="Predicted (kWh)", margin=dict(l=10, r=10, t=40, b=10))
        show(fig)
    with d2:
        fig = go.Figure(go.Histogram(x=t["err"], nbinsx=60, marker_color=COLORS["actual"]))
        fig.update_layout(title="Forecast error distribution (test)", height=330, xaxis_title="Actual − predicted (kWh)",
                          margin=dict(l=10, r=10, t=40, b=10))
        show(fig)

    st.subheader("Forecast the future")
    mode = st.radio("Start the forecast", ["From the end of the data", "Backtest from an earlier point"], horizontal=True)
    horizon = st.slider(f"Horizon ({cfg['period_name']}s ahead)", 1, cfg["max_horizon"], cfg["default_horizon"])
    series = c.series.dropna()
    if mode.startswith("From"):
        origin = series.index[-1]
    else:
        last_ok = series.index[-1] - pd.Timedelta(hours=horizon) if c.freq_key == "hourly" else series.index[-1] - pd.Timedelta(days=horizon)
        d = st.date_input("Forecast origin date", value=max(si["test_start"], last_ok - pd.Timedelta(days=14)).date(),
                          min_value=si["test_start"].date(), max_value=last_ok.date(), key="fc_origin_date")
        origin = pd.Timestamp(d)
        if c.freq_key == "hourly":
            origin += pd.Timedelta(hours=st.slider("Origin hour", 0, 23, 18, key="fc_origin_hour"))
        if origin not in c.series.index or pd.isna(c.series.get(origin)):
            st.warning("There is no data at that exact point (data gap) - pick another one.")
            return
    hist = c.series.loc[:origin]
    model = b["models"][c.model_name]
    fc = recursive_forecast(model, hist, origin, horizon, c.freq_key)
    lo, hi = band_for_horizon(b["bands"][c.model_name], horizon)
    fc_lo, fc_hi = (fc + lo).clip(lower=0), (fc + hi).clip(lower=0)

    view = cfg["default_view_periods"]
    h = hist.iloc[-view:]
    fig = go.Figure()
    fig.add_trace(scatter(h.index, h.values, mode="lines", name="History", line=dict(color=COLORS["actual"])))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc_hi) + list(fc_lo[::-1]), fill="toself",
                             fillcolor=COLORS["band"], line=dict(width=0), name="90% error band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.values, mode="lines+markers", name="Forecast",
                             line=dict(color=COLORS["forecast"], width=2.5), marker=dict(size=4)))
    actual = None
    if not mode.startswith("From"):
        actual = c.series.reindex(fc.index)
        fig.add_trace(go.Scatter(x=actual.index, y=actual.values, mode="lines", name="Actual (hidden from model)",
                                 line=dict(color="#222", dash="dot")))
    fig.add_vline(x=origin, line_dash="dash", line_color="grey")
    show(style_fig(fig, 420, f"Energy per {cfg['period_name']} (kWh)"))

    k = st.columns(4)
    total = float(fc.sum())
    k[0].metric(f"Forecast energy ({horizon} {cfg['period_name']}s)", f"{total:,.1f} kWh")
    k[1].metric("Estimated cost", f"{c.currency}{total * c.tariff:,.2f}")
    k[2].metric("Peak expected", fmt_ts(fc.idxmax(), c.freq_key), f"{fc.max():.2f} kWh", delta_color="off")
    if actual is not None and actual.notna().any():
        mae = float((actual - fc).abs().mean())
        k[3].metric("Backtest MAE", f"{mae:.3f} kWh", f"{(actual.sum() - total):+.1f} kWh total vs actual", delta_color="off")
    else:
        k[3].metric("Typical 1-step error (MAE)", f"{tbl.loc[c.model_name, 'MAE']:.3f} kWh")
    st.caption("The shaded band shows where 90% of past forecast errors fell for each step ahead, measured by "
               f"backtesting {c.model_name} on the unseen test period. Multi-step forecasts feed their own predictions "
               "back in, so uncertainty grows with the horizon.")
    out = pd.DataFrame({"forecast_kwh": fc, "low_kwh": fc_lo, "high_kwh": fc_hi})
    st.download_button("Download forecast (CSV)", out.to_csv(index_label="timestamp").encode(), "forecast.csv", "text/csv")


# =========================================================================== tab: anomalies
def tab_anomalies(c: SimpleNamespace) -> None:
    cfg = c.cfg
    st.write("Flag unusual consumption automatically. Pick a method, tune the sensitivity, and click an event to see why it was flagged.")
    a1, a2, a3 = st.columns(3)
    method = a1.selectbox("Detection method", list(METHODS), format_func=METHODS.get)
    direction = a2.selectbox("What to flag", list(DIRECTIONS), format_func=DIRECTIONS.get)
    if method == "isolation_forest":
        cont = a3.slider("Share of points to flag (%)", 0.1, 5.0, 1.0, 0.1) / 100
        thr = 6.0
    else:
        thr = a3.slider("Z-score threshold (higher = fewer alerts)", 3.0, 12.0, 6.0, 0.5)
        cont = 0.01

    frame = expected_frame(c.bundle, c.model_name)
    an = cached_anomalies(c.signature, c.freq_key, c.model_name, method, thr, cont, direction, frame, c.series.dropna())

    default_days = 120 if c.freq_key == "hourly" else 365
    rng = date_range_input("Date range", an.index.min(), an.index.max(), an.index.max() - pd.Timedelta(days=default_days), "an_range")
    if rng is None:
        return
    win = an.loc[rng[0]:rng[1]]
    flagged = win[win["is_anomaly"]]
    waste = insights.anomaly_waste(win, c.tariff)

    k = st.columns(4)
    k[0].metric("Anomalies found", f"{len(flagged):,}", f"{len(flagged) / max(len(win), 1) * 100:.2f}% of {cfg['period_name']}s", delta_color="off")
    k[1].metric("Critical / High", f"{(flagged['severity'] == 'Critical').sum()} / {(flagged['severity'] == 'High').sum()}")
    k[2].metric("Excess energy in spikes", f"{waste['kwh']:,.1f} kWh")
    k[3].metric("Estimated cost of spikes", f"{c.currency}{waste['cost']:,.2f}")

    fig = go.Figure()
    fig.add_trace(scatter(win.index, win["actual"], mode="lines", name="Actual", line=dict(color=COLORS["actual"], width=1.2)))
    fig.add_trace(scatter(win.index, win["expected"], mode="lines", name="Expected (model)", line=dict(color="#999", width=1, dash="dot")))
    if len(flagged):
        fig.add_trace(go.Scatter(x=flagged.index, y=flagged["actual"], mode="markers", name="Anomaly",
                                 marker=dict(color=COLORS["anomaly"], size=8, symbol="x"),
                                 customdata=flagged[["severity", "expected"]],
                                 hovertemplate="%{x}<br>actual %{y:.2f} kWh<br>expected %{customdata[1]:.2f}<br>%{customdata[0]}<extra></extra>"))
    show(style_fig(fig, 400, f"Energy per {cfg['period_name']} (kWh)"))

    if flagged.empty:
        st.info("No anomalies with these settings - try lowering the threshold or widening the date range.")
        return

    st.subheader("Alerts")
    top = flagged.sort_values("score", ascending=False)
    table = top[["actual", "expected", "residual", "residual_pct", "severity", "direction", "score"]].round(2)
    table.columns = ["Actual kWh", "Expected kWh", "Difference kWh", "Difference %", "Severity", "Type", "Score"]
    st.dataframe(table, width="stretch", height=260)
    st.download_button("Download alerts (CSV)", table.to_csv(index_label="timestamp").encode(), "anomalies.csv", "text/csv")

    st.subheader("Why was this flagged?")
    pick_pool = top.head(200)
    labels = {ts: f"{fmt_ts(ts, c.freq_key)} · {r.severity} · {r.actual:.2f} vs {r.expected:.2f} kWh" for ts, r in pick_pool.iterrows()}
    ts = st.selectbox("Choose an alert", list(labels), format_func=labels.get)
    row = an.loc[ts]
    excess = circuit_excess(c.df, ts, c.freq_key)
    st.markdown(anomaly_narrative(ts, row, excess, c.freq_key))

    left, right = st.columns(2)
    with left:
        span = pd.Timedelta(hours=48) if c.freq_key == "hourly" else pd.Timedelta(days=14)
        ctx = an.loc[ts - span: ts + span]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ctx.index, y=ctx["actual"], mode="lines", name="Actual", line=dict(color=COLORS["actual"])))
        fig.add_trace(go.Scatter(x=ctx.index, y=ctx["expected"], mode="lines", name="Expected", line=dict(color="#999", dash="dot")))
        fig.add_trace(go.Scatter(x=[ts], y=[row["actual"]], mode="markers", name="This event",
                                 marker=dict(color=COLORS["anomaly"], size=12, symbol="x")))
        show(style_fig(fig, 320, "kWh"))
    with right:
        if excess is not None:
            ex = excess.rename(index=CIRCUIT_LABELS)
            fig = go.Figure(go.Bar(x=ex.values, y=ex.index, orientation="h",
                                   marker_color=["#d62728" if v > 0 else "#2ca02c" for v in ex.values]))
            fig.update_layout(title="Usage vs typical, by circuit (kWh)", height=320, margin=dict(l=10, r=10, t=40, b=10),
                              yaxis=dict(autorange="reversed"))
            show(fig)
        else:
            st.info("Circuit breakdown not available for this dataset.")


# =========================================================================== tab: explainability
def tab_explain(c: SimpleNamespace) -> None:
    st.write("Machine-learning forecasts are only useful if you can trust them. **SHAP** shows how much each factor pushed a "
             "prediction up or down; we translate that into plain language.")
    name = st.selectbox("Model to explain (tree-based)", TREE_MODEL_NAMES, index=TREE_MODEL_NAMES.index(c.bundle["explain_model"]))
    X, y = cached_supervised(c.signature, c.freq_key, c.series)
    model = c.bundle["models"][name]
    explainer = cached_explainer(c.signature, c.freq_key, name, model)
    names = c.bundle["feature_names"]

    st.subheader("What drives forecasts overall?")
    with st.spinner("Computing SHAP values..."):
        sample, sv = cached_global_shap(c.signature, c.freq_key, name, model, X)
    grouped = st.toggle("Group related features into concepts", value=True)
    imp = global_importance(sv, names, c.freq_key, grouped=grouped)
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=COLORS["actual"]))
    fig.update_layout(height=max(280, 28 * len(imp)), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=f"Mean |SHAP| = average impact on the forecast (kWh)")
    show(fig)
    with st.expander("SHAP beeswarm plot (every point = one forecast)"):
        fig2 = plt.figure(figsize=(8, 5.5))
        shap.summary_plot(sv, sample, show=False, max_display=14)
        st.pyplot(fig2)
        plt.close("all")

    st.subheader("Explain one forecast")
    test_idx = X.index[X.index >= c.bundle["split_info"]["test_start"]]
    lo, hi = test_idx.min(), test_idx.max()

    kd, kh = f"exp_date_{c.freq_key}", f"exp_hour_{c.freq_key}"

    def _random():
        t = pd.Timestamp(np.random.choice(test_idx.values))
        st.session_state[kd] = t.date()
        st.session_state[kh] = t.hour

    st.session_state.setdefault(kd, hi.date())
    st.session_state.setdefault(kh, int(hi.hour))
    e1, e2, e3 = st.columns([2, 2, 1])
    d = e1.date_input("Date (test period)", min_value=lo.date(), max_value=hi.date(), key=kd)
    ts = pd.Timestamp(d)
    if c.freq_key == "hourly":
        ts += pd.Timedelta(hours=e2.slider("Hour", 0, 23, key=kh))
    e3.write("")
    e3.button("🎲 Random", on_click=_random)
    if ts not in X.index:
        st.warning("No forecast available for that moment (missing data). Choose another.")
        return

    x = X.loc[ts]
    sv_row, base = shap_for(explainer, X.loc[[ts]])
    sv_row = sv_row[0]
    pred = float(max(model.predict(X.loc[[ts]])[0], 0))
    actual = float(y.loc[ts])
    m = st.columns(3)
    m[0].metric("Model forecast", f"{pred:.2f} kWh")
    m[1].metric("What actually happened", f"{actual:.2f} kWh", f"{actual - pred:+.2f} vs forecast", delta_color="off")
    m[2].metric("Average prediction (baseline)", f"{base:.2f} kWh")
    st.markdown(explain_prediction_text(ts, x, sv_row, base, pred, names, c.freq_key))

    groups = group_contributions(names, sv_row, x, c.freq_key)
    top, rest = groups.head(7), groups.iloc[7:]
    labels = ["Average prediction"] + top["group"].tolist() + (["Other factors"] if len(rest) else []) + ["Forecast"]
    vals = [base] + top["contribution"].tolist() + ([float(rest["contribution"].sum())] if len(rest) else []) + [pred]
    measure = ["absolute"] + ["relative"] * (len(labels) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(x=labels, y=vals, measure=measure, increasing=dict(marker=dict(color="#d62728")),
                                 decreasing=dict(marker=dict(color="#2ca02c")), totals=dict(marker=dict(color="#1f77b4")),
                                 connector=dict(line=dict(color="#888"))))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="kWh",
                      title="How the forecast was built (red = pushes usage up, green = pushes it down)", showlegend=False)
    show(fig)
    with st.expander("Raw SHAP waterfall (individual features)"):
        expl = shap.Explanation(values=sv_row, base_values=base, data=x.values, feature_names=names)
        fig3 = plt.figure()
        shap.plots.waterfall(expl, show=False, max_display=12)
        st.pyplot(plt.gcf())
        plt.close("all")


# =========================================================================== tab: insights
def tab_insights(c: SimpleNamespace) -> None:
    st.write("Turning predictions into decisions: what does the household spend, where is energy wasted, and what could change?")
    cost = insights.period_cost(c.hourly, 30, c.tariff)
    sb = insights.standby_load(c.hourly)
    frame = expected_frame(c.bundle, c.model_name)
    an = cached_anomalies(c.signature, c.freq_key, c.model_name, "isolation_forest", 6.0, 0.01, "both", frame, c.series.dropna())
    recent = an.loc[an.index.max() - pd.Timedelta(days=90):]
    waste = insights.anomaly_waste(recent, c.tariff)

    series = c.series.dropna()
    fc = recursive_forecast(c.bundle["models"][c.model_name], c.series.loc[:series.index[-1]], series.index[-1],
                            c.cfg["default_horizon"], c.freq_key)

    k = st.columns(4)
    k[0].metric("Last 30 days", f"{cost['kwh']:,.0f} kWh", f"{cost['change_pct']:+.1f}% vs previous 30 days", delta_color="inverse")
    k[1].metric("Cost, last 30 days", f"{c.currency}{cost['cost']:,.2f}")
    k[2].metric("Always-on (night) load", f"{sb['kw'] * 1000:,.0f} W" if pd.notna(sb["kw"]) else "n/a",
                f"{sb['share'] * 100:.0f}% of avg usage" if pd.notna(sb["share"]) else None, delta_color="off")
    k[3].metric(f"Next {c.cfg['default_horizon']} {c.cfg['period_name']}s (forecast)", f"{c.currency}{fc.sum() * c.tariff:,.2f}",
                f"{fc.sum():,.1f} kWh", delta_color="off")

    prof = insights.hourly_profile(c.hourly)["avg_kwh"]
    fig = go.Figure(go.Bar(x=prof.index, y=prof.values,
                           marker_color=[COLORS["anomaly"] if h in insights.peak_hours(c.hourly) else COLORS["actual"] for h in prof.index]))
    fig.update_layout(title="Average usage by hour of day (peak hours in red)", height=300, xaxis_title="Hour",
                      yaxis_title="kWh", margin=dict(l=10, r=10, t=40, b=10))
    show(fig)

    st.subheader("Recommended actions")
    for r in insights.recommendations(c.hourly, waste, c.tariff, c.currency):
        st.markdown(f"- {r}")
    st.caption("Recommendations are generated from rules applied to your own data and are estimates, not guarantees.")


# =========================================================================== tab: about
def tab_about(c: SimpleNamespace) -> None:
    st.markdown("""
### Smart Energy Consumption Forecasting & Anomaly Detection
An explainable decision-support system for electricity usage. Most households only see a monthly bill; this
project predicts short-term consumption, automatically flags unusual usage and explains *why* in plain language.

**Team Avengers** - Ajay Singh Gusain (lead), Krishna Naudiyal, Amit Rawat, Ashutosh Kandpal
""")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e8f1fb", fontname="Helvetica"];
  A [label="Smart-meter data\\n(UCI household / upload)"];
  B [label="Cleaning &\\nfeature engineering"];
  C [label="Forecasting models\\n(LR · RF · XGBoost)"];
  D [label="Anomaly detection\\n(IsoForest · z-score · residual)"];
  E [label="Explainability\\n(SHAP + plain language)"];
  F [label="Streamlit dashboard\\n+ cost insights", fillcolor="#fdebd0"];
  A -> B; B -> C; B -> D; C -> D [style=dashed, label=" expected value"];
  C -> E; D -> E; E -> F; C -> F; D -> F;
}""")
    st.markdown("""
**Method in brief**
1. Minute-level readings → clean hourly table (short gaps interpolated, long gaps left empty) → daily table.
2. Features at time *t* use only information from *t-1* and earlier: calendar (hour, weekday, season, cyclic encodings), lags (1 h … 1 week), rolling means/std.
3. Chronological 70/10/20 train/validation/test split. Models are compared with MAE, RMSE, R² and sMAPE against naive baselines.
4. Multi-step forecasts are produced recursively; uncertainty bands come from backtesting on the unseen test period.
5. Anomalies are scored three ways and ranked by severity; SHAP explains forecasts, and sub-meter data attributes spikes to circuits.

**Limitations** - single household; no weather data; the recursive forecast gets less certain with longer horizons; anomaly labels are unsupervised, so "anomaly" means *unusual*, not necessarily *faulty*.
""")


# =========================================================================== main
def main() -> None:
    ctx = sidebar_and_context()
    st.title("⚡ Smart Energy Forecasting & Anomaly Detection")
    tabs = st.tabs(["📊 Overview", "🔮 Forecast", "🚨 Anomalies", "🧠 Explainability", "💡 Insights", "ℹ️ About"])
    with tabs[0]:
        tab_overview(ctx)
    with tabs[1]:
        tab_forecast(ctx)
    with tabs[2]:
        tab_anomalies(ctx)
    with tabs[3]:
        tab_explain(ctx)
    with tabs[4]:
        tab_insights(ctx)
    with tabs[5]:
        tab_about(ctx)


main()
