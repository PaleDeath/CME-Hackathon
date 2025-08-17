from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


@dataclass
class DailyAggregate:
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_deleted: int = 0
    bytes_approx: int = 0


def _find_csv(path: str, candidates: List[str]) -> Optional[str]:
    lower = {f.lower(): f for f in os.listdir(path) if f.lower().endswith(".csv")}
    for c in candidates:
        if c.lower() in lower:
            return os.path.join(path, lower[c.lower()])
    # fallback: partial contains
    for key, val in lower.items():
        for c in candidates:
            if c.lower().replace(" ", "") in key.replace(" ", ""):
                return os.path.join(path, val)
    return None


def _detect_date_column(columns: Iterable[str]) -> Optional[str]:
    signals = ["date", "datetime", "timestamp", "time"]
    for col in columns:
        c = col.strip().lower()
        if any(sig in c for sig in signals):
            return col
    return None


def _approximate_row_bytes(df: pd.DataFrame) -> pd.Series:
    # Conservative, avoids huge object expansion: count non-null chars length
    # Convert only a small sample of columns if extremely wide
    cols = list(df.columns)
    if len(cols) > 16:
        cols = cols[:16]
    as_str = df[cols].astype(str)
    # applymap(len) deprecated; use vectorized str.len per column then sum
    per_col_len = as_str.apply(lambda s: s.str.len())
    return per_col_len.sum(axis=1)


def _aggregate_daily(file_path: str, date_col: Optional[str]) -> Dict[date, DailyAggregate]:
    agg: Dict[date, DailyAggregate] = {}

    # First, detect columns by reading header only
    with open(file_path, "r", newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader)
        if date_col is None:
            date_col = _detect_date_column(header)

    # Stream in chunks
    for chunk in pd.read_csv(
        file_path,
        chunksize=200_000,
        low_memory=False,
        dtype=str,
        encoding="utf-8",
        on_bad_lines="skip",
    ):
        if date_col and date_col in chunk.columns:
            dt = pd.to_datetime(chunk[date_col], errors="coerce")
            chunk["__day__"] = dt.dt.date
        else:
            # If no date column, assign today's date for all rows to avoid failure
            today_date = pd.Timestamp.today().date()
            chunk["__day__"] = today_date

        # Inserted rows ~= number of rows written per day in this file
        day_counts = chunk.groupby("__day__").size()

        # Approximate bytes written per row, then by day
        row_bytes = _approximate_row_bytes(chunk)
        bytes_by_day = row_bytes.groupby(chunk["__day__"]).sum()

        for d, cnt in day_counts.items():
            if pd.isna(d):
                continue
            dd = agg.setdefault(d, DailyAggregate())
            dd.rows_inserted += int(cnt)

        for d, b in bytes_by_day.items():
            if pd.isna(d):
                continue
            dd = agg.setdefault(d, DailyAggregate())
            dd.bytes_approx += int(b)

    return agg


def _inject_maintenance_columns(frame: pd.DataFrame) -> pd.DataFrame:
    # Assume weekly stats gather on Saturdays
    stats = []
    last_stats: Optional[date] = None
    for d in frame["date"].tolist():
        dt = pd.to_datetime(d).date()
        if dt.weekday() == 5:
            last_stats = dt
        stats.append(last_stats)
    frame["stats_last_analyzed_at"] = stats

    # Vacuum every ~35 days using a simple cadence
    vac = []
    last_vacuum: Optional[date] = None
    for d in frame["date"].tolist():
        dt = pd.to_datetime(d).date()
        if last_vacuum is None or (dt - last_vacuum).days >= 35:
            last_vacuum = dt
            vac.append(last_vacuum)
        else:
            vac.append(None)
    frame["vacuum_ran_at"] = vac
    return frame


def build_capacity_from_jmeter(dataset_dir: str, out_csv: str) -> str:
    # Try to locate plausible files
    hdr = _find_csv(dataset_dir, ["transaction_hdr.csv", "transaction_header.csv", "trans_hdr.csv"])
    dtl = _find_csv(dataset_dir, ["transaction_dtl.csv", "transaction_detail.csv", "trans_dtl.csv"])

    if not hdr and not dtl:
        raise FileNotFoundError("Could not find transaction header/detail CSVs in the provided directory.")

    daily: Dict[date, DailyAggregate] = {}

    # Aggregate header and detail independently, then merge
    if hdr:
        part = _aggregate_daily(hdr, None)
        for d, a in part.items():
            tgt = daily.setdefault(d, DailyAggregate())
            tgt.rows_inserted += a.rows_inserted
            tgt.bytes_approx += a.bytes_approx
    if dtl:
        part = _aggregate_daily(dtl, None)
        for d, a in part.items():
            tgt = daily.setdefault(d, DailyAggregate())
            tgt.rows_inserted += a.rows_inserted
            tgt.bytes_approx += a.bytes_approx

    if not daily:
        raise RuntimeError("No daily aggregates computed from dataset.")

    days_sorted = sorted(daily.keys())
    rows: List[Dict[str, object]] = []

    cumulative_bytes = 0
    for d in days_sorted:
        a = daily[d]
        # Treat daily bytes as new bytes; accumulate to approximate disk usage
        cumulative_bytes += max(0, a.bytes_approx)
        disk_used_gb = cumulative_bytes / float(1024 ** 3)
        rows.append(
            {
                "date": d,
                "disk_used_gb": round(disk_used_gb, 6),
                "rows_inserted": int(a.rows_inserted),
                # Updates/deletes unknown in this dataset; keep 0 for compatibility
                "rows_updated": 0,
                "rows_deleted": 0,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values("date").reset_index(drop=True)
    out = _inject_maintenance_columns(out)

    out.to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform JMeter dataset into capacity-planning CSV schema.")
    parser.add_argument(
        "--dataset_dir",
        default=os.path.join(
            os.getcwd(),
            "Dataset for Performance Comparison Oracle, PostgreSQL, and MySQL Database Using JMeter Tools",
        ),
        help="Path to the JMeter dataset directory",
    )
    parser.add_argument("--out", default="jmeter_capacity.csv", help="Output CSV path")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out_path = build_capacity_from_jmeter(args.dataset_dir, args.out)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()


