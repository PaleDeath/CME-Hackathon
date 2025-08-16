import os
from typing import Tuple

import pandas as pd
from google.cloud import bigquery

try:
    from prophet import Prophet
except Exception:
    # lightweight fallback if prophet missing, will raise at runtime if used
    Prophet = None  # type: ignore


def generate_forecast(project_id: str, source_table_id: str, destination_table_id: str) -> Tuple[int, str]:
    if Prophet is None:
        raise RuntimeError("prophet is not installed. Add 'prophet' to requirements and rebuild.")

    client = bigquery.Client(project=project_id)

    sql = f"""
    SELECT
      CAST(date AS DATE) AS ds,
      CAST(disk_used_gb AS FLOAT64) AS y
    FROM `{source_table_id}`
    WHERE date IS NOT NULL AND disk_used_gb IS NOT NULL
    ORDER BY ds
    """

    df = client.query(sql).to_dataframe()
    if df.empty:
        return 0, "No data found in source table"

    # Basic Prophet model with weekly seasonality
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=365)
    fc = m.predict(future)

    out = fc[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]].copy()

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(out, destination_table_id, job_config=job_config)
    job.result()

    return len(out), f"Wrote {len(out)} rows to {destination_table_id}"

