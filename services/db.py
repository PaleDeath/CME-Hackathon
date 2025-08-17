from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

# Optional PostgreSQL client
try:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore
except Exception:  # pragma: no cover
    psycopg2 = None  # type: ignore


@dataclass
class DBConfig:
    dsn: str  # e.g., postgresql://user:pass@host:5432/dbname
    enable_execute: bool = False  # require explicit opt-in for DDL execution


class DBClient:
    def __init__(self, cfg: DBConfig):
        self.cfg = cfg
        self._conn = None

    def available(self) -> bool:
        return psycopg2 is not None

    def connect(self):
        if not self.available():
            raise RuntimeError("psycopg2 not available. Install psycopg2-binary to enable DB operations.")
        if self._conn is None:
            self._conn = psycopg2.connect(self.cfg.dsn)
            self._conn.autocommit = False
        return self._conn

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def execute(self, sql: str, params: Optional[Sequence] = None, simulate: bool = True) -> str:
        """Execute a SQL statement within a transaction.
        If simulate=True or enable_execute=False, do not execute and return a preview string.
        Returns a status message.
        """
        if simulate or not self.cfg.enable_execute:
            return f"[SIMULATION] Would execute: {sql.strip()}"
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
        conn.commit()
        return "Executed successfully"

    def analyze_table(self, table: str, simulate: bool = True) -> str:
        sql = f"ANALYZE {table};"
        return self.execute(sql, simulate=simulate)

    def analyze_schema(self, schema: str = "public", simulate: bool = True) -> str:
        sql = f"ANALYZE {schema};"
        return self.execute(sql, simulate=simulate)

    def fetch_df(self, sql: str):  # type: ignore
        if not self.available():
            raise RuntimeError("psycopg2 not available.")
        import pandas as pd  # local import
        conn = self.connect()
        return pd.read_sql(sql, conn)

