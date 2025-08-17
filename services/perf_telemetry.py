from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

try:
    import psycopg2  # type: ignore
except Exception:  # pragma: no cover
    psycopg2 = None  # type: ignore


@dataclass
class TelemetryConfig:
    dsn: str


PG_QUERIES = {
    "bloat": """
        SELECT schemaname, relname, n_dead_tup
        FROM pg_stat_user_tables
        ORDER BY n_dead_tup DESC
        LIMIT 50;
    """,
    "waits": """
        SELECT wait_event_type, wait_event, COUNT(*) as cnt
        FROM pg_stat_activity
        WHERE state = 'active' AND wait_event IS NOT NULL
        GROUP BY 1,2
        ORDER BY cnt DESC;
    """,
    "indexes": """
        SELECT relname as table, indexrelname as index, idx_scan
        FROM pg_stat_user_indexes
        ORDER BY idx_scan ASC
        LIMIT 50;
    """,
}


def fetch_pg_telemetry(cfg: TelemetryConfig) -> dict:
    if psycopg2 is None:
        return {k: pd.DataFrame() for k in PG_QUERIES}
    import pandas as pd
    conn = psycopg2.connect(cfg.dsn)
    try:
        out = {}
        for name, sql in PG_QUERIES.items():
            out[name] = pd.read_sql(sql, conn)
        return out
    finally:
        conn.close()

