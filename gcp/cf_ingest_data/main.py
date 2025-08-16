import os
import io
import json
import datetime as dt
from typing import List

import pandas as pd
from google.cloud import storage
import psycopg2


def _get_env(name: str, required: bool = True, default: str = "") -> str:
    value = os.environ.get(name, default)
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _connect_pg():
    conn = psycopg2.connect(
        host=_get_env("PGHOST"),
        port=_get_env("PGPORT", required=False, default="5432"),
        user=_get_env("PGUSER"),
        password=_get_env("PGPASSWORD"),
        dbname=_get_env("PGDATABASE"),
        connect_timeout=10,
        sslmode=os.environ.get("PGSSLMODE", "prefer"),
    )
    return conn


def _fetch_metrics(conn, tables: List[str]) -> pd.DataFrame:
    # Query table sizes and activity for provided tables (public schema by default)
    with conn.cursor() as cur:
        cur.execute("SET statement_timeout = 5000")
        placeholders = ",".join(["%s"] * len(tables)) if tables else None
        if tables:
            q = f"""
            SELECT
              NOW()::date AS date,
              relname AS table_name,
              pg_total_relation_size(relid) AS size_bytes,
              COALESCE(n_tup_ins,0) AS rows_inserted,
              COALESCE(n_tup_upd,0) AS rows_updated,
              COALESCE(n_tup_del,0) AS rows_deleted
            FROM pg_stat_user_tables
            WHERE relname IN ({placeholders})
            ORDER BY relname
            """
            cur.execute(q, tables)
        else:
            q = """
            SELECT
              NOW()::date AS date,
              relname AS table_name,
              pg_total_relation_size(relid) AS size_bytes,
              COALESCE(n_tup_ins,0) AS rows_inserted,
              COALESCE(n_tup_upd,0) AS rows_updated,
              COALESCE(n_tup_del,0) AS rows_deleted
            FROM pg_stat_user_tables
            ORDER BY relname
            """
            cur.execute(q)
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
    df = pd.DataFrame(rows, columns=cols)
    # Convert size to GB for downstream consistency
    df["disk_used_gb"] = (df["size_bytes"].astype(float) / (1024**3)).round(6)
    df = df.drop(columns=["size_bytes"])  # keep compact
    return df


def _upload_to_gcs(df: pd.DataFrame, bucket: str, prefix: str) -> str:
    client = storage.Client()
    today = dt.datetime.utcnow().strftime("%Y%m%d")
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    blob_name = f"{prefix.rstrip('/')}/metrics_{ts}.csv"
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    data = buf.getvalue().encode("utf-8")

    b = client.bucket(bucket)
    bl = b.blob(blob_name)
    bl.cache_control = "no-store"
    bl.upload_from_string(data, content_type="text/csv")
    return f"gs://{bucket}/{blob_name}"


# Cloud Function entrypoint
# Trigger: Cloud Scheduler via Pub/Sub (event will carry optional table list)
# Required env vars: PGHOST, PGUSER, PGPASSWORD, PGDATABASE, GCS_BUCKET, GCS_PREFIX
# Optional env var: TABLES_JSON (e.g., '["orders","users"]')

def ingest_db_metrics(event, context):
    del context  # unused
    bucket = _get_env("GCS_BUCKET")
    prefix = _get_env("GCS_PREFIX")

    # Determine tables list (event overrides env default)
    tables_json = None
    if event and isinstance(event, dict) and event.get("data"):
        try:
            import base64
            payload = json.loads(base64.b64decode(event["data"]).decode("utf-8"))
            tables_json = payload.get("tables_json")
        except Exception:
            tables_json = None
    if not tables_json:
        tables_json = os.environ.get("TABLES_JSON", "")

    tables: List[str] = []
    if tables_json:
        try:
            tables = list(json.loads(tables_json))
        except Exception:
            # Fallback: comma-separated
            tables = [t.strip() for t in tables_json.split(",") if t.strip()]

    conn = None
    try:
        conn = _connect_pg()
        df = _fetch_metrics(conn, tables)
        uri = _upload_to_gcs(df, bucket, prefix)
        print(f"Uploaded metrics to {uri}. Rows: {len(df)}")
        return {"status": "ok", "rows": len(df), "uri": uri}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

