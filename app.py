import math
import warnings
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# External events integration (real APIs with safe fallbacks)
try:
    from services.external_events import ExternalEventsConfig, get_external_events  # type: ignore
except Exception:
    ExternalEventsConfig = None  # type: ignore
    def get_external_events(*args, **kwargs):  # type: ignore
        # Fallback: return empty DataFrame; forecasting will degrade to internal synthetic builder
        return pd.DataFrame({"date": []})

# Optional services: DB, indexing, notifications, telemetry, workload, vacuum
try:
    from services.db import DBClient, DBConfig  # type: ignore
except Exception:
    DBClient = None  # type: ignore
    DBConfig = None  # type: ignore

try:
    from services.index_recommender import recommend_indexes  # type: ignore
except Exception:
    def recommend_indexes(*args, **kwargs):  # type: ignore
        return []

try:
    from services.notifications import NotificationConfig, send_slack, send_email  # type: ignore
except Exception:
    NotificationConfig = None  # type: ignore
    def send_slack(*args, **kwargs):  # type: ignore
        return "[NOTIFY] Slack unavailable"
    def send_email(*args, **kwargs):  # type: ignore
        return "[NOTIFY] Email unavailable"

try:
    from services.perf_telemetry import TelemetryConfig, fetch_pg_telemetry  # type: ignore
except Exception:
    TelemetryConfig = None  # type: ignore
    def fetch_pg_telemetry(*args, **kwargs):  # type: ignore
        return {}

try:
    from services.workload import forecast_crud  # type: ignore
except Exception:
    def forecast_crud(*args, **kwargs):  # type: ignore
        raise RuntimeError("workload service unavailable")

try:
    from services.vacuum import optimize_vacuum  # type: ignore
except Exception:
    def optimize_vacuum(*args, **kwargs):  # type: ignore
        return None

warnings.filterwarnings("ignore")

try:
    # statsmodels is optional at runtime; we fallback if unavailable
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_SARIMAX = True
except Exception:
    HAS_SARIMAX = False


# -------------------------------
# Configuration and thresholds
# -------------------------------
class AppConfig(BaseModel):
    forecast_horizon_days: int = Field(365, ge=30, le=730)
    stats_staleness_days_threshold: int = Field(3, ge=1, le=30)
    high_insert_rate_threshold: int = Field(50000, ge=1000)
    recent_window_days: int = Field(28, ge=7, le=120)
    anomaly_contamination: float = Field(0.05, ge=0.001, le=0.2)
    assume_weekend_delta_stats: bool = True


DEFAULT_CONFIG = AppConfig()


# -------------------------------
# Data utilities
# -------------------------------
EXPECTED_COLUMNS = [
    "date",
    "disk_used_gb",
    "rows_inserted",
    "rows_updated",
    "rows_deleted",
    # Optional operational columns
    "stats_last_analyzed_at",
    "vacuum_ran_at",
]


def parse_input_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Ensure expected columns exist or create them with defaults
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            if col == "date":
                raise ValueError("CSV must contain a 'date' column")
            df[col] = np.nan

    # Parse dates
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for c in ["stats_last_analyzed_at", "vacuum_ran_at"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date

    # Sort, drop dupes, forward fill optional operational metadata
    df = df.sort_values("date").drop_duplicates("date")
    for c in ["stats_last_analyzed_at"]:
        if c in df.columns:
            df[c] = df[c].fillna(method="ffill")

    # Fill numeric NaNs with 0
    for c in ["disk_used_gb", "rows_inserted", "rows_updated", "rows_deleted"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df.reset_index(drop=True)


def generate_synthetic_data(days: int = 365, assume_weekend_delta_stats: bool = True) -> pd.DataFrame:
    rng = pd.date_range(end=date.today(), periods=days, freq="D")
    base = 100.0
    growth_per_day = 0.15  # GB/day
    seasonal_amp = 2.0
    noise_sd = 0.8

    disk = []
    rows_ins = []
    rows_upd = []
    rows_del = []
    stats_last = []
    vacuum_ran = []

    last_stats_day = None
    last_vacuum_day = None

    for i, d in enumerate(rng):
        trend = base + i * growth_per_day
        seasonal = seasonal_amp * math.sin(2 * math.pi * i / 7)
        value = max(0.0, trend + seasonal + np.random.normal(0, noise_sd))
        disk.append(value)

        inserted = max(0, int(np.random.normal(60000, 8000)))
        updated = max(0, int(inserted * np.random.uniform(0.15, 0.35)))
        deleted = max(0, int(inserted * np.random.uniform(0.05, 0.15)))
        rows_ins.append(inserted)
        rows_upd.append(updated)
        rows_del.append(deleted)

        # Assume weekly stats gather on weekends (Saturday)
        if assume_weekend_delta_stats and d.weekday() == 5:
            last_stats_day = d.date()
        stats_last.append(last_stats_day)

        # Simulate vacuum roughly every 30-45 days
        if last_vacuum_day is None or (d.date() - last_vacuum_day).days >= int(np.random.uniform(30, 45)):
            last_vacuum_day = d.date()
            vacuum_ran.append(last_vacuum_day)
        else:
            vacuum_ran.append(None)

    df = pd.DataFrame(
        {
            "date": rng.date,
            "disk_used_gb": disk,
            "rows_inserted": rows_ins,
            "rows_updated": rows_upd,
            "rows_deleted": rows_del,
            "stats_last_analyzed_at": stats_last,
            "vacuum_ran_at": vacuum_ran,
        }
    )
    return df


# -------------------------------
# External events features (replaced by services.external_events)
# -------------------------------
# Keep a thin wrapper for backward compatibility; now uses get_external_events

def build_external_events(start: date, end: date, events_cfg: Optional[object] = None) -> pd.DataFrame:
    try:
        if ExternalEventsConfig is not None and events_cfg is not None:
            return get_external_events(start, end, events_cfg)  # type: ignore
        elif ExternalEventsConfig is not None:
            # default config
            return get_external_events(start, end, ExternalEventsConfig())  # type: ignore
    except Exception:
        pass
    # Fallback: no events
    days = pd.date_range(start=start, end=end, freq="D").date
    df = pd.DataFrame({"date": days})
    df["event_intensity"] = 0.0
    return df


# -------------------------------
# Forecasting
# -------------------------------
@dataclass
class ForecastResult:
    forecast_df: pd.DataFrame
    model_name: str
    mae: Optional[float] = None
    conf_int_lower: Optional[np.ndarray] = None
    conf_int_upper: Optional[np.ndarray] = None


def _prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    enriched = df.copy()
    enriched["day_of_week"] = pd.to_datetime(enriched["date"]).dt.weekday
    enriched["month"] = pd.to_datetime(enriched["date"]).dt.month
    feature_cols = [
        "event_intensity",
        "day_of_week",
        "month",
        "rows_inserted",
        "rows_updated",
        "rows_deleted",
    ]
    for col in feature_cols:
        if col not in enriched.columns:
            enriched[col] = 0.0
    return enriched, feature_cols


def forecast_disk_usage(df: pd.DataFrame, horizon_days: int, events_cfg: Optional[object] = None) -> ForecastResult:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    history_end = df["date"].max()
    future_end = history_end + timedelta(days=horizon_days)

    events = build_external_events(df["date"].min(), future_end, events_cfg)
    merged = pd.merge(df, events, on="date", how="left")
    merged.fillna(0.0, inplace=True)

    # Prepare features
    enriched, feature_cols = _prepare_features(merged)

    # Build future frame
    future_days = pd.date_range(start=history_end + timedelta(days=1), end=future_end, freq="D").date
    future = pd.DataFrame({"date": future_days})
    events_future = events[events["date"].isin(future_days)].copy()
    future = pd.merge(future, events_future, on="date", how="left").fillna(0.0)
    future_enriched, _ = _prepare_features(future)

    # Try SARIMAX first, fallback to RF if not enough data or errors
    y = enriched["disk_used_gb"].astype(float).values
    exog_cols = [c for c in enriched.columns if c.startswith("event_")] + ["event_intensity"]
    exog_cols = sorted(set(exog_cols + ["day_of_week", "month"]))

    model_name = ""
    mae_val: Optional[float] = None
    forecast_values: Optional[np.ndarray] = None
    ci_lower: Optional[np.ndarray] = None
    ci_upper: Optional[np.ndarray] = None

    if HAS_SARIMAX and len(enriched) >= 90:
        try:
            model = SARIMAX(
                y,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 7),
                exog=enriched[exog_cols].values,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False)
            fc_obj = res.get_forecast(steps=len(future_enriched), exog=future_enriched[exog_cols].values)
            forecast_values = fc_obj.predicted_mean
            conf = fc_obj.conf_int()
            # Handle generic column names defensively (two columns: lower, upper)
            if conf is not None and conf.shape[1] >= 2:
                ci_lower = conf.iloc[:, 0].to_numpy(dtype=float)
                ci_upper = conf.iloc[:, 1].to_numpy(dtype=float)
            model_name = "SARIMAX(1,1,1)(1,1,1)[7] + exog"
            # Simple MAE via backtest on last 28 days
            if len(enriched) > 56:
                train = enriched.iloc[:-28]
                test = enriched.iloc[-28:]
                m = SARIMAX(
                    train["disk_used_gb"].values,
                    order=(1, 1, 1),
                    seasonal_order=(1, 1, 1, 7),
                    exog=train[exog_cols].values,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
                pred = m.get_forecast(steps=28, exog=test[exog_cols].values).predicted_mean
                mae_val = float(mean_absolute_error(test["disk_used_gb"].values, pred))
        except Exception:
            forecast_values = None
            ci_lower = None
            ci_upper = None

    if forecast_values is None:
        # Fallback: RandomForestRegressor on features + calendar/events
        model_name = "RandomForestRegressor + calendar/events"
        tscv = TimeSeriesSplit(n_splits=3)
        X = enriched[feature_cols]
        y_vals = enriched["disk_used_gb"].values
        rf = RandomForestRegressor(n_estimators=300, random_state=42)
        last_mae = None
        for train_idx, test_idx in tscv.split(X):
            rf.fit(X.iloc[train_idx], y_vals[train_idx])
            pred = rf.predict(X.iloc[test_idx])
            last_mae = float(mean_absolute_error(y_vals[test_idx], pred))
        mae_val = last_mae if last_mae is not None else None
        rf.fit(X, y_vals)
        forecast_values = rf.predict(future_enriched[feature_cols])
        ci_lower = None
        ci_upper = None

    forecast_df = pd.DataFrame({
        "date": future_days,
        "forecast_disk_used_gb": forecast_values,
    })

    return ForecastResult(
        forecast_df=forecast_df,
        model_name=model_name,
        mae=mae_val,
        conf_int_lower=ci_lower,
        conf_int_upper=ci_upper,
    )


# -------------------------------
# Performance analytics and alerts
# -------------------------------
class Alert(BaseModel):
    severity: str  # INFO/WARN/ERROR
    title: str
    details: str


def compute_stats_staleness_alert(df: pd.DataFrame, cfg: AppConfig) -> Optional[Alert]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    latest = df.iloc[-1]
    today = latest["date"]
    weekday = datetime.combine(today, datetime.min.time()).weekday()
    is_weekday = weekday < 5

    last_analyzed = latest.get("stats_last_analyzed_at", None)
    if pd.isna(last_analyzed):
        last_analyzed = None

    # If we assume weekend delta stats but no explicit timestamp is available, treat last weekend as analyzed
    if cfg.assume_weekend_delta_stats and last_analyzed is None and is_weekday:
        # Find most recent Saturday before today
        days_since_sat = (weekday - 5) % 7
        last_analyzed = (today - timedelta(days=days_since_sat)) if days_since_sat != 0 else today

    recent_window_start = today - timedelta(days=cfg.recent_window_days)
    recent = df[df["date"] >= recent_window_start]
    inserts_recent = int(recent["rows_inserted"].sum())

    if is_weekday and last_analyzed is not None:
        days_since = (today - last_analyzed).days
        if days_since >= cfg.stats_staleness_days_threshold and inserts_recent >= cfg.high_insert_rate_threshold:
            return Alert(
                severity="ERROR",
                title="Statistics may be outdated on a weekday",
                details=(
                    f"Last analyzed: {last_analyzed} ({days_since} days ago). "
                    f"Inserts last {cfg.recent_window_days}d: {inserts_recent:,}. "
                    "Schedule an immediate delta stats gather to avoid performance regressions."
                ),
            )
    return None


def predict_next_vacuum(df: pd.DataFrame) -> Optional[Tuple[date, int]]:
    # Use median inter-vacuum interval; fallback to heuristic 35 days
    vac = df.dropna(subset=["vacuum_ran_at"]).copy()
    if vac.empty:
        last_date = df["date"].max()
        return last_date + timedelta(days=35), 35

    vac = vac.sort_values("vacuum_ran_at")
    vs = vac["vacuum_ran_at"].dropna().tolist()
    if len(vs) < 2:
        return vs[-1] + timedelta(days=35), 35
    intervals = [(vs[i] - vs[i - 1]).days for i in range(1, len(vs))]
    med = int(np.median(intervals)) if intervals else 35
    next_day = vs[-1] + timedelta(days=med)
    return next_day, med


def workload_forecast_and_anomalies(df: pd.DataFrame, cfg: AppConfig) -> Dict[str, object]:
    recent = df.tail(max(cfg.recent_window_days, 28)).copy()
    recent["rolling_7d"] = recent["rows_inserted"].rolling(window=7, min_periods=3).mean().fillna(method="bfill")
    recent["rolling_14d"] = recent["rows_inserted"].rolling(window=14, min_periods=5).mean().fillna(method="bfill")

    x = np.arange(len(recent)).reshape(-1, 1)
    y = recent["rolling_7d"].values
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(x, y)
    future_x = np.arange(len(recent), len(recent) + 14).reshape(-1, 1)
    y_future = rf.predict(future_x)

    feats = recent[["rows_inserted", "rows_updated", "rows_deleted"]].copy()
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats)
    iso = IsolationForest(contamination=cfg.anomaly_contamination, random_state=42)
    iso.fit(feats_scaled)
    scores = iso.decision_function(feats_scaled)
    anomalies = recent[scores < np.quantile(scores, cfg.anomaly_contamination)].copy()

    threshold = np.quantile(recent["rows_inserted"], 0.9)
    will_exceed_threshold = bool(np.any(y_future > threshold))

    return {
        "recent_window": recent,
        "predicted_inserts_next_14": y_future,
        "anomalies": anomalies,
        "exceeds_recent_90p": will_exceed_threshold,
        "recent_90p_threshold": threshold,
    }


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="DB Capacity & Performance Planner", layout="wide")

st.title("AI-driven Table/Disk Capacity Planning & Performance Alerts (MVP)")

with st.sidebar:
    st.header("Configuration")
    horizon = st.slider("Forecast horizon (days)", min_value=90, max_value=730, value=DEFAULT_CONFIG.forecast_horizon_days, step=30)
    stats_threshold = st.number_input(
        "Weekday stats staleness threshold (days)", min_value=1, max_value=30, value=DEFAULT_CONFIG.stats_staleness_days_threshold
    )
    insert_threshold = st.number_input(
        "High insert volume threshold over recent window", min_value=1000, max_value=1_000_000, value=DEFAULT_CONFIG.high_insert_rate_threshold, step=1000,
    )
    recent_window = st.slider("Recent window (days) for stats/workload checks", min_value=14, max_value=120, value=DEFAULT_CONFIG.recent_window_days, step=7)
    anomaly_cont = st.slider("Anomaly contamination", min_value=0.005, max_value=0.2, value=DEFAULT_CONFIG.anomaly_contamination, step=0.005)
    assume_weekend_delta_stats = st.toggle("Assume weekend-only delta stats runs", value=DEFAULT_CONFIG.assume_weekend_delta_stats)
    capacity_limit_gb = st.number_input("Optional: Disk capacity limit (GB) for alerting", min_value=0.0, max_value=1000000.0, value=0.0, step=10.0)
    use_sample_if_present = st.toggle("Use sample_data.csv if present", value=True)

    # External events settings
    with st.expander("External factors (CPI, FOMC, elections, disasters)"):
        if ExternalEventsConfig is None:
            st.warning("External events service unavailable; using no-event fallback.")
            events_cfg = None
        else:
            use_cpi = st.toggle("Include CPI releases", value=True)
            use_fomc = st.toggle("Include FOMC meetings", value=True)
            use_elections = st.toggle("Include election cycles (US)", value=True)
            use_disasters = st.toggle("Include natural disasters (NASA EONET)", value=True)
            weight_cpi = st.slider("CPI impact weight", 0.0, 2.0, 0.6, 0.1)
            weight_fomc = st.slider("FOMC impact weight", 0.0, 2.0, 0.8, 0.1)
            weight_elections = st.slider("Election impact weight", 0.0, 2.0, 1.0, 0.1)
            weight_disasters = st.slider("Disaster impact weight", 0.0, 2.0, 0.5, 0.1)
            events_cfg = ExternalEventsConfig(
                enabled=True,
                use_cpi=use_cpi,
                use_fomc=use_fomc,
                use_elections=use_elections,
                use_disasters=use_disasters,
                weight_cpi=weight_cpi,
                weight_fomc=weight_fomc,
                weight_elections=weight_elections,
                weight_disasters=weight_disasters,
            )

    cfg = AppConfig(
        forecast_horizon_days=horizon,
        stats_staleness_days_threshold=stats_threshold,
        high_insert_rate_threshold=insert_threshold,
        recent_window_days=recent_window,
        anomaly_contamination=anomaly_cont,
        assume_weekend_delta_stats=assume_weekend_delta_stats,
    )

    uploaded = st.file_uploader("Upload CSV (date,disk_used_gb,rows_inserted,rows_updated,rows_deleted,[stats_last_analyzed_at],[vacuum_ran_at])", type=["csv"])

# Data loading
try:
    if uploaded is not None:
        data = parse_input_csv(uploaded)
        st.success("Loaded uploaded data")
    elif use_sample_if_present and os.path.exists("sample_data.csv"):
        data = parse_input_csv("sample_data.csv")
        st.success("Loaded sample_data.csv from project root")
    else:
        data = generate_synthetic_data(days=420, assume_weekend_delta_stats=cfg.assume_weekend_delta_stats)
        st.info("Using synthetic sample data (upload CSV to replace)")
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# Forecasting
with st.spinner("Forecasting disk usage..."):
    try:
        fc = forecast_disk_usage(data, cfg.forecast_horizon_days, events_cfg if 'events_cfg' in locals() else None)
    except Exception as e:
        st.warning(f"External events integration failed ({e}); falling back to baseline forecast.")
        fc = forecast_disk_usage(data, cfg.forecast_horizon_days, None)

# Build plots
hist_trace = go.Scatter(
    x=pd.to_datetime(data["date"]), y=data["disk_used_gb"], mode="lines", name="Historical Disk (GB)", line=dict(color="#1f77b4")
)
forecast_trace = go.Scatter(
    x=pd.to_datetime(fc.forecast_df["date"]), y=fc.forecast_df["forecast_disk_used_gb"], mode="lines", name="Forecast Disk (GB)", line=dict(color="#ff7f0e", dash="dash")
)
fig = go.Figure(data=[hist_trace, forecast_trace])

# Confidence interval shading if available
if fc.conf_int_lower is not None and fc.conf_int_upper is not None:
    x_ci = pd.to_datetime(fc.forecast_df["date"])  # dates for CI
    fig.add_trace(
        go.Scatter(
            x=x_ci,
            y=fc.conf_int_upper,
            line=dict(color="rgba(255,127,14,0)"),
            showlegend=False,
            hoverinfo="skip",
            name="Upper CI",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_ci,
            y=fc.conf_int_lower,
            line=dict(color="rgba(255,127,14,0)"),
            fill="tonexty",
            fillcolor="rgba(255,127,14,0.2)",
            name="Confidence Interval",
            hoverinfo="skip",
        )
    )

# Capacity limit alert and marker
capacity_cross_date: Optional[pd.Timestamp] = None
if capacity_limit_gb and capacity_limit_gb > 0:
    fut = fc.forecast_df.copy()
    fut["date_ts"] = pd.to_datetime(fut["date"])
    cross = fut.loc[fut["forecast_disk_used_gb"] >= capacity_limit_gb]
    if not cross.empty:
        capacity_cross_date = cross.iloc[0]["date_ts"]
        fig.add_vline(x=capacity_cross_date, line=dict(color="red", dash="dot"))
        st.error(f"Forecast will exceed capacity {capacity_limit_gb:,.0f} GB on {capacity_cross_date.date()}.")
    else:
        st.success("Forecast stays below the configured capacity limit in the selected horizon.")

fig.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))

st.subheader("Disk usage forecast")
mae_text = f" (Backtest MAE: {fc.mae:,.2f})" if fc.mae is not None else ""
st.caption(f"Model: {fc.model_name}{mae_text}")
st.plotly_chart(fig, use_container_width=True)

# Downloads & notifications
col_dl1, col_dl2 = st.columns(2)
with col_dl1:
    st.download_button("Download forecast CSV", data=fc.forecast_df.to_csv(index=False), file_name="forecast.csv", mime="text/csv")
with col_dl2:
    with st.expander("Alert notifications"):
        slack_webhook = st.text_input("Slack webhook URL", value="")
        email_webhook = st.text_input("Email webhook URL", value="")
        critical_msg = st.text_area("Message to send for critical alerts", value="Capacity threshold or stale stats detected.")
        if st.button("Send test notifications"):
            if NotificationConfig is None:
                st.warning("Notification service unavailable.")
            else:
                cfg_n = NotificationConfig(slack_webhook_url=slack_webhook or None, email_webhook_url=email_webhook or None)
                st.write(send_slack(critical_msg, cfg_n))
                st.write(send_email(critical_msg, cfg_n))

# Performance analytics
col1, col2 = st.columns(2)
with col1:
    st.subheader("Stats freshness, indexing & automation")
    alert = compute_stats_staleness_alert(data, cfg)
    if alert:
        if alert.severity == "ERROR":
            st.error(f"{alert.title}: {alert.details}")
        elif alert.severity == "WARN":
            st.warning(f"{alert.title}: {alert.details}")
        else:
            st.info(f"{alert.title}: {alert.details}")
    else:
        st.success("Weekday stats look fresh relative to recent insert volume.")

    # Optional: trigger delta stats (simulation/execute)
    with st.expander("Stats automation"):
        dsn = st.text_input("Postgres DSN (for ANALYZE)", value="", type="default")
        simulate = st.toggle("Simulation mode", value=True)
        if st.button("Trigger ANALYZE (schema)"):
            if DBClient is None or DBConfig is None:
                st.warning("DB client not available. Install psycopg2-binary to enable.")
            elif not dsn:
                st.warning("Provide a DSN to proceed.")
            else:
                client = DBClient(DBConfig(dsn=dsn, enable_execute=not simulate))
                st.write(client.analyze_schema(simulate=simulate))
                client.close()

    # Heuristic indexing suggestion + concrete recommendations
    recent = data.tail(cfg.recent_window_days)
    growth_rate = (recent["disk_used_gb"].iloc[-1] - recent["disk_used_gb"].iloc[0]) / max(1.0, recent.shape[0])
    high_updates = recent["rows_updated"].mean() > 0.25 * recent["rows_inserted"].mean()
    if growth_rate > 0.25 and high_updates:
        st.warning(
            "High data churn detected (updates/deletes with notable growth). Review indexing strategy and consider targeted reindexing/partial indexes.")
    else:
        st.info("No immediate indexing red flags detected from churn heuristics.")

    with st.expander("Indexing recommendations"):
        st.caption("Upload workload CSV; required headers in any of these forms:")
        st.markdown("- table (table, table_name, relation, relname, tbl)\n- columns or where_cols (columns, column, cols, fields, field_names) | (where_cols, where, filters, predicates, filter_cols, filter_columns, where_columns)")
        st.download_button(
            "Download sample workload CSV",
            data=__import__("services.index_recommender", fromlist=["sample_workload_csv"]).sample_workload_csv(),
            file_name="workload_template.csv",
            mime="text/csv",
        )
        wl = st.file_uploader("Upload workload CSV", type=["csv"], key="wl")
        if wl is not None:
            try:
                wl_df = pd.read_csv(wl)
                recs = recommend_indexes(wl_df)
                if not recs:
                    st.info("No strong index candidates found (increase data or adjust min_support).")
                else:
                    for rec in recs:
                        st.write(f"- {rec.reason}")
                        st.code(rec.to_sql(), language="sql")
            except Exception as e:
                st.error(f"Failed to analyze workload CSV: {e}")
        dsn_idx = st.text_input("Postgres DSN (for CREATE INDEX)", value="", key="dsn_idx")
        simulate_idx = st.toggle("Simulation mode (index create)", value=True, key="sim_idx")
        sql_to_run = st.text_area("Custom DDL to run (optional)", value="")
        if st.button("Execute DDL"):
            if DBClient is None or DBConfig is None:
                st.warning("DB client not available.")
            elif not dsn_idx:
                st.warning("Provide a DSN to proceed.")
            elif not sql_to_run.strip():
                st.warning("Provide DDL to execute.")
            else:
                client = DBClient(DBConfig(dsn=dsn_idx, enable_execute=not simulate_idx))
                st.write(client.execute(sql_to_run, simulate=simulate_idx))
                client.close()

with col2:
    st.subheader("Vacuum optimization")
    try:
        plan = optimize_vacuum(data)
        if plan is not None:
            st.write(f"Recommended interval: {plan.interval_days} days")
            st.write(f"Next vacuum suggested on: {plan.next_date}")
            st.caption(plan.reason)
        else:
            raise RuntimeError("no plan")
    except Exception:
        next_vac, interval = predict_next_vacuum(data)
        st.write(f"Estimated median vacuum interval: {interval} days")
        st.write(f"Next vacuum suggested on: {next_vac}")

# Workload forecasting and anomalies
wf = workload_forecast_and_anomalies(data, cfg)

# Advanced CRUD forecasts (14 days)
try:
    from services.workload import forecast_crud as _fc
    crud = _fc(data, days=14)
    st.subheader("Predictive workload forecasting (next 14 days)")
    wf_fig = go.Figure()
    w_recent = wf["recent_window"]
    wf_fig.add_trace(go.Scatter(x=pd.to_datetime(w_recent["date"]), y=w_recent["rows_inserted"], name="Rows inserted (recent)", mode="lines"))
    wf_fig.add_trace(go.Scatter(x=crud.dates, y=crud.inserts, name="Predicted inserts", mode="lines"))
    wf_fig.add_trace(go.Scatter(x=crud.dates, y=crud.updates, name="Predicted updates", mode="lines"))
    wf_fig.add_trace(go.Scatter(x=crud.dates, y=crud.deletes, name="Predicted deletes", mode="lines"))
    wf_fig.add_hline(y=wf["recent_90p_threshold"], line=dict(color="red", dash="dot"))
    wf_fig.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=10))
    st.plotly_chart(wf_fig, use_container_width=True)
except Exception:
    st.subheader("Predictive workload forecasting (next 14 days)")
    wf_fig = go.Figure()
    w_recent = wf["recent_window"]
    wf_fig.add_trace(go.Scatter(x=pd.to_datetime(w_recent["date"]), y=w_recent["rows_inserted"], name="Rows inserted (recent)", mode="lines"))
    pred_dates = pd.date_range(start=pd.to_datetime(w_recent["date"].iloc[-1]) + timedelta(days=1), periods=14, freq="D")
    wf_fig.add_trace(go.Scatter(x=pred_dates, y=wf["predicted_inserts_next_14"], name="Predicted inserts", mode="lines"))
    wf_fig.add_hline(y=wf["recent_90p_threshold"], line=dict(color="red", dash="dot"))
    wf_fig.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=10))
    st.plotly_chart(wf_fig, use_container_width=True)

if wf["exceeds_recent_90p"]:
    st.error("Predicted insert workload may exceed recent 90th percentile. Prepare capacity and optimize hot queries.")
else:
    st.success("Predicted insert workload stays within recent norms.")

# Anomaly table and download
if not wf["anomalies"].empty:
    st.subheader("Recent workload anomalies")
    st.dataframe(wf["anomalies"][
        ["date", "rows_inserted", "rows_updated", "rows_deleted"]
    ].tail(10), use_container_width=True)
    st.download_button("Download anomalies CSV", data=wf["anomalies"].to_csv(index=False), file_name="anomalies.csv", mime="text/csv")
else:
    st.info("No recent anomalies detected by isolation forest.")

st.divider()
st.markdown(
    """
    - Data model: daily aggregates with optional operational metadata. Upload CSV to override synthetic sample.
    - External factors: real feeds (CPI, FOMC, elections, disasters) with adjustable weights; graceful fallback if unavailable.
    - Forecasting: SARIMAX with calendar/events; fallback to RandomForest. Confidence interval shaded when available.
    - Performance: weekday stats freshness checks, vacuum optimization, workload anomaly detection and 14-day CRUD forecast.
    - Capacity: optional limit alert with estimated overrun date within horizon; out-of-band notifications (Slack/Email) supported.
    - Automation: optional ANALYZE trigger and gated DDL execution with simulation mode.
    - Security: input validated, errors handled; no destructive operations without explicit opt-in.
    """
)
