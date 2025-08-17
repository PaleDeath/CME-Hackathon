from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import io
import pandas as pd


@dataclass
class IndexRecommendation:
    table: str
    columns: Tuple[str, ...]
    where: Optional[str] = None
    reason: str = ""

    def to_sql(self, schema: str = "public", concurrently: bool = True) -> str:
        idx_name = f"idx_{self.table}_{'_'.join(self.columns)}"
        parts = ["CREATE"]
        if concurrently:
            parts.append("INDEX CONCURRENTLY")
        else:
            parts.append("INDEX")
        parts.append(f"{idx_name} ON {schema}.{self.table} ({', '.join(self.columns)})")
        if self.where:
            parts.append(f"WHERE {self.where}")
        return " ".join(parts) + ";"


# Accepted column name variations
SYNONYMS: Dict[str, List[str]] = {
    "table": ["table", "table_name", "relation", "relname", "tbl"],
    "op": ["op", "operation", "query_type", "method", "verb"],
    "columns": ["columns", "column", "cols", "fields", "field_names", "select_cols"],
    "where_cols": ["where_cols", "where", "filters", "predicates", "filter_cols", "filter_columns", "where_columns"],
    "rows_est": ["rows_est", "rows", "row_count", "est_rows"],
}


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _resolve_column(df: pd.DataFrame, target: str) -> Optional[str]:
    for name in SYNONYMS.get(target, [target]):
        if name in df.columns:
            return name
    return None


def sample_workload_csv() -> bytes:
    template = pd.DataFrame([
        {
            "table": "orders",
            "op": "select",
            "columns": "order_id, customer_id, order_date",
            "where_cols": "customer_id, order_date",
            "rows_est": 10000,
        },
        {
            "table": "order_items",
            "op": "select",
            "columns": "order_id, product_id, quantity",
            "where_cols": "order_id",
            "rows_est": 50000,
        },
    ])
    buf = io.StringIO()
    template.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def recommend_indexes(workload: pd.DataFrame, min_support: int = 5) -> List[IndexRecommendation]:
    """Recommend indexes based on a naive heuristic over workload samples.
    Expected workload columns (flexible naming via synonyms):
    - table (required)
    - op (optional)
    - columns (comma-separated) and/or where_cols (comma-separated)
    - rows_est (optional)

    If required columns are missing, raises ValueError with guidance and a sample template suggestion.
    """
    recs: List[IndexRecommendation] = []
    if workload.empty:
        return recs

    df = _normalize_cols(workload)

    # Resolve columns with synonyms
    col_table = _resolve_column(df, "table")
    col_cols = _resolve_column(df, "columns")
    col_where = _resolve_column(df, "where_cols")

    # Validate presence
    missing_msgs: List[str] = []
    if not col_table:
        missing_msgs.append(
            "Missing required column 'table' (accepted: " + ", ".join(SYNONYMS["table"]) + ")"
        )
    if not col_cols and not col_where:
        missing_msgs.append(
            "At least one of 'columns' or 'where_cols' must be present (accepted: "
            + ", ".join(SYNONYMS["columns"]) + " | " + ", ".join(SYNONYMS["where_cols"]) + ")"
        )

    if missing_msgs:
        raise ValueError(
            "Indexing recommendations: Invalid CSV.\n" +
            "\n".join(f"- {m}" for m in missing_msgs) +
            "\nExample headers: table,op,columns,where_cols,rows_est"
        )

    # Ensure required structures exist
    if col_cols and col_cols not in df.columns:
        df[col_cols] = ""
    if col_where and col_where not in df.columns:
        df[col_where] = ""

    # Normalize list-like columns
    for name in [c for c in [col_cols, col_where] if c]:
        df[name] = df[name].fillna("")
        df[name] = df[name].apply(lambda x: [c.strip() for c in str(x).split(",") if c.strip()])

    # Candidate combos: where_cols take priority; otherwise leading projection columns
    df["key"] = df.apply(
        lambda r: (
            r[col_table],
            tuple(r[col_where][:3]) if (col_where and r[col_where]) else tuple((r[col_cols] if col_cols else [])[:2])
        ),
        axis=1,
    )

    agg = df.groupby("key").size().reset_index(name="support")
    strong = agg[agg["support"] >= min_support]

    for (table, cols), support in strong.itertuples(index=False):
        if not cols:
            continue
        reason = f"Observed in {support} workload samples; improves filters/joins on ({', '.join(cols)})."
        recs.append(IndexRecommendation(table=table, columns=cols, where=None, reason=reason))

    return recs
