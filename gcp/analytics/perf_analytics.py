import os
from datetime import date, datetime, timedelta
from typing import Dict, Optional

import numpy as np
import pandas as pd
from google.cloud import bigquery
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler


def _compute_stats_staleness_alert(df: pd.DataFrame, stats_staleness_days_threshold: int = 3, recent_window_days: int = 28, high_insert_rate_threshold: int = 50000) -> Optional[Dict[str, str]]:
    if df.empty:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    latest = df.iloc[-1]
    today = latest["date"]
    weekday = datetime.combine(today, datetime.min.time()).weekday()
    is_weekday = weekday < 5

    # If no last analyzed timestamp column, infer last weekend (Saturday)
    last_analyzed = latest.get("stats_last_analyzed_at", None)
    if pd.isna(last_analyzed) or last_analyzed is None:
        days_since_sat = (weekday - 5) % 7
        last_analyzed = (today - timedelta(days=days_since_sat)) if days_since_sat != 0 else today

    recent_window_start = today - timedelta(days=recent_window_days)
    recent = df[df["date"] >= recent_window_start]
    inserts_recent = int(recent.get("rows_inserted", pd.Series(dtype=float)).fillna(0).sum())

    if is_weekday and last_analyzed is not None:
        days_since = (today - last_analyzed).days
        if days_since >= stats_staleness_days_threshold and inserts_recent >= high_insert_rate_threshold:
            return {
                "severity": "ERROR",
                "title": "Statistics may be outdated on a weekday",
                "details": f"Last analyzed: {last_analyzed} ({days_since} days ago). Inserts last {recent_window_days}d: {inserts_recent:,}. Schedule an immediate delta stats gather to avoid performance regressions.",
            }
    return None


def _predict_next_vacuum(df: pd.DataFrame) -> Dict[str, object]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    vac = df.dropna(subset=["vacuum_ran_at"]).copy()
    if vac.empty:
        last_date = df["date"].max()
        return {"next_vacuum_date": last_date + timedelta(days=35), "interval_days": 35}

    vac = vac.sort_values("vacuum_ran_at")
    vs = vac["vacuum_ran_at"].dropna().tolist()
    if len(vs) < 2:
        return {"next_vacuum_date": vs[-1] + timedelta(days=35), "interval_days": 35}
    intervals = [(vs[i] - vs[i - 1]).days for i in range(1, len(vs))]
    med = int(np.median(intervals)) if intervals else 35
    next_day = vs[-1] + timedelta(days=med)
    return {"next_vacuum_date": next_day, "interval_days": med}


def _workload_forecast_and_anomalies(df: pd.DataFrame, recent_window_days: int = 28, horizon_days: int = 14, anomaly_contamination: float = 0.05) -> Dict[str, object]:
    if df.empty:
        return {"forecast": [], "exceeds_90p": False, "threshold": 0.0, "anomalies": pd.DataFrame()}

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    recent = df.tail(max(recent_window_days, 28)).copy()

    if recent["rows_inserted"].isna().all():
        recent["rows_inserted"] = 0

    recent["rolling_7d"] = (
        pd.Series(recent["rows_inserted"], dtype=float).rolling(window=7, min_periods=3).mean().fillna(method="bfill")
    )

    x = np.arange(len(recent)).reshape(-1, 1)
    y = recent["rolling_7d"].values
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(x, y)
    future_x = np.arange(len(recent), len(recent) + horizon_days).reshape(-1, 1)
    y_future = rf.predict(future_x)

    feats = recent[["rows_inserted", "rows_updated", "rows_deleted"]].copy()
    feats = feats.fillna(0.0)
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats)
    iso = IsolationForest(contamination=anomaly_contamination, random_state=42)
    iso.fit(feats_scaled)
    scores = iso.decision_function(feats_scaled)
    anomalies = recent[scores < np.quantile(scores, anomaly_contamination)].copy()

    threshold = float(np.quantile(recent["rows_inserted"], 0.9)) if recent["rows_inserted"].size else 0.0
    will_exceed_threshold = bool(np.any(y_future > threshold))

    start_next = pd.to_datetime(recent["date"].iloc[-1]) + timedelta(days=1)
    pred_dates = pd.date_range(start=start_next, periods=horizon_days, freq="D").date

    return {
        "forecast": list(zip(pred_dates, [float(v) for v in y_future])),
        "exceeds_90p": will_exceed_threshold,
        "threshold": threshold,
        "anomalies": anomalies,
    }


def run_perf_analytics(project_id: str, source_table_id: str, dataset_id: str) -> Dict[str, str]:
    client = bigquery.Client(project=project_id)

    # Pull raw data
    sql = f"""
    SELECT
      CAST(date AS DATE) AS date,
      CAST(COALESCE(disk_used_gb,0) AS FLOAT64) AS disk_used_gb,
      CAST(COALESCE(rows_inserted,0) AS INT64) AS rows_inserted,
      CAST(COALESCE(rows_updated,0) AS INT64) AS rows_updated,
      CAST(COALESCE(rows_deleted,0) AS INT64) AS rows_deleted,
      CAST(stats_last_analyzed_at AS DATE) AS stats_last_analyzed_at,
      CAST(vacuum_ran_at AS DATE) AS vacuum_ran_at
    FROM `{source_table_id}`
    ORDER BY date
    """
    df = client.query(sql).to_dataframe()

    # 1) Stats freshness alert
    alert = _compute_stats_staleness_alert(df)

    alerts_df = pd.DataFrame(columns=["generated_at", "severity", "title", "details"]) if not alert else pd.DataFrame([
        {
            "generated_at": datetime.utcnow(),
            "severity": alert["severity"],
            "title": alert["title"],
            "details": alert["details"],
        }
    ])

    # 2) Vacuum plan
    vac = _predict_next_vacuum(df)
    vacuum_df = pd.DataFrame([
        {
            "generated_at": datetime.utcnow(),
            "next_vacuum_date": vac["next_vacuum_date"],
            "median_interval_days": vac["interval_days"],
        }
    ])

    # 3) Workload forecast and anomalies
    wf = _workload_forecast_and_anomalies(df)
    workload_fc = pd.DataFrame([
        {"date": d, "predicted_rows_inserted": v, "generated_at": datetime.utcnow()} for d, v in wf["forecast"]
    ])
    anomalies_out = wf["anomalies"][
        ["date", "rows_inserted", "rows_updated", "rows_deleted"]
    ].copy() if isinstance(wf.get("anomalies"), pd.DataFrame) and not wf["anomalies"].empty else pd.DataFrame(columns=["date", "rows_inserted", "rows_updated", "rows_deleted"])  
    anomalies_out["generated_at"] = datetime.utcnow()

    # Write to BigQuery tables
    def _write_df(df_out: pd.DataFrame, table_name: str):
        full_table = f"{project_id}.{dataset_id}.{table_name}"
        job_config = bigquery.LoadJobConfig(write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
        job = client.load_table_from_dataframe(df_out, full_table, job_config=job_config)
        job.result()
        return full_table

    written = {}
    written["alerts_table"] = _write_df(alerts_df, "alerts")
    written["vacuum_table"] = _write_df(vacuum_df, "vacuum_plan")
    written["workload_forecast_table"] = _write_df(workload_fc, "workload_forecast")
    written["anomalies_table"] = _write_df(anomalies_out, "workload_anomalies")

    return written


if __name__ == "__main__":
    project = os.environ.get("PROJECT_ID") or os.environ.get("GCP_PROJECT")
    dataset = os.environ.get("DATASET", "dbcap")
    source = os.environ.get("SOURCE_TABLE")
    if not project or not source:
        raise SystemExit("Set PROJECT_ID and SOURCE_TABLE env vars.")
    out = run_perf_analytics(project, source, dataset)
    print(out)


