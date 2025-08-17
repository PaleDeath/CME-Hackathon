from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class VacuumPlan:
    next_date: date
    interval_days: int
    reason: str


def optimize_vacuum(df: pd.DataFrame) -> VacuumPlan:
    # Use both historical intervals and dead tuple growth heuristic if available
    vac = df.dropna(subset=["vacuum_ran_at"]).copy()
    last_date = pd.to_datetime(df["date"]).max().date()

    # Baseline median interval
    if not vac.empty:
        vs = pd.to_datetime(vac["vacuum_ran_at"]).dt.date.dropna().tolist()
        intervals = [(vs[i] - vs[i - 1]).days for i in range(1, len(vs))]
        med = int(np.median(intervals)) if intervals else 35
    else:
        med = 35

    # Dead tuple growth proxy from rows_updated/deleted
    recent = df.tail(60)
    churn = (recent["rows_updated"].mean() + recent["rows_deleted"].mean())
    inserted = recent["rows_inserted"].mean() + 1
    churn_ratio = churn / inserted

    adjust = 0
    reason = f"Median-based interval {med}d"
    if churn_ratio > 0.6:
        adjust = -10
        reason += "; high churn detected"
    elif churn_ratio > 0.3:
        adjust = -5
        reason += "; moderate churn detected"
    interval = max(14, med + adjust)

    return VacuumPlan(next_date=last_date + timedelta(days=interval), interval_days=interval, reason=reason)

