from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class WorkloadForecast:
    dates: pd.DatetimeIndex
    inserts: np.ndarray
    updates: np.ndarray
    deletes: np.ndarray


def forecast_crud(df: pd.DataFrame, days: int = 14) -> WorkloadForecast:
    # Train simple RFs on recent rolling means for each CRUD op
    out = {}
    last_date = pd.to_datetime(df["date"]).max()
    pred_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq="D")

    for col in ("rows_inserted", "rows_updated", "rows_deleted"):
        recent = df.tail(120).copy()
        y = recent[col].rolling(window=7, min_periods=3).mean().fillna(method="bfill").values
        X = np.arange(len(y)).reshape(-1, 1)
        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        rf.fit(X, y)
        fut_X = np.arange(len(y), len(y) + days).reshape(-1, 1)
        out[col] = rf.predict(fut_X)

    return WorkloadForecast(dates=pred_dates, inserts=out["rows_inserted"], updates=out["rows_updated"], deletes=out["rows_deleted"])
