from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

# Requests is an indirect dependency via Streamlit; keep optional import safe
try:
    import requests  # type: ignore
except Exception:  # pragma: no cover - degrade gracefully if unavailable
    requests = None  # type: ignore


@dataclass
class ExternalEventsConfig:
    enabled: bool = True
    # Source toggles
    use_cpi: bool = True
    use_fomc: bool = True
    use_elections: bool = True
    use_disasters: bool = True  # via NASA EONET

    # Weights (impact multipliers)
    weight_cpi: float = 0.6
    weight_fomc: float = 0.8
    weight_elections: float = 1.0
    weight_disasters: float = 0.5

    # API keys / options (optional)
    fred_api_key: Optional[str] = None  # Not used yet; placeholder for future enhancement
    bls_api_key: Optional[str] = None   # Not used yet; placeholder for future enhancement
    eonet_base_url: str = "https://eonet.gsfc.nasa.gov/api/v3/events"


def _daterange(start: date, end: date) -> List[date]:
    days = []
    d = start
    while d <= end:
        days.append(d)
        d = d + timedelta(days=1)
    return days


def _approx_cpi_dates(start: date, end: date) -> List[date]:
    # Approximate CPI release day around the 12th of each month
    out: List[date] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        d = date(cursor.year, cursor.month, min(12, 28))
        if start <= d <= end:
            out.append(d)
        # increment month
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    return out


def _approx_fomc_dates(start: date, end: date) -> List[date]:
    # Roughly first Wednesday of Mar, Jun, Sep, Dec
    out: List[date] = []
    cursor = date(start.year, 1, 1)
    while cursor <= end:
        for m in (3, 6, 9, 12):
            first = date(cursor.year, m, 1)
            wd = first.weekday()
            offset = (2 - wd) % 7  # Wednesday idx 2
            d = first + timedelta(days=offset)
            if start <= d <= end:
                out.append(d)
        cursor = date(cursor.year + 1, 1, 1)
    return out


def _election_dates_us(start: date, end: date) -> List[date]:
    # US general elections: first Tuesday after the first Monday in November of even years
    out: List[date] = []
    cursor = date(start.year, 11, 1)
    last = date(end.year, 11, 30)
    while cursor <= last:
        if cursor.year % 2 == 0:
            # find first Monday in November
            first_day = date(cursor.year, 11, 1)
            wd = first_day.weekday()  # Monday=0
            days_to_monday = (0 - wd) % 7
            first_monday = first_day + timedelta(days=days_to_monday)
            election_day = first_monday + timedelta(days=1)  # Tuesday
            if start <= election_day <= end:
                out.append(election_day)
        cursor = date(cursor.year + 1, 11, 1)
    return out


def _disaster_dates_eonet(start: date, end: date, base_url: str) -> List[date]:
    if requests is None:
        return []
    try:
        params = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "status": "all",
        }
        resp = requests.get(base_url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        dates: List[date] = []
        for ev in data.get("events", []):
            for geo in ev.get("geometry", []):
                dt = geo.get("date")
                if not dt:
                    continue
                try:
                    d = datetime.fromisoformat(dt.replace("Z", "+00:00")).date()
                    if start <= d <= end:
                        dates.append(d)
                except Exception:
                    continue
        return dates
    except Exception:
        # fail closed to empty list; UI can show a warning
        return []


def get_external_events(start: date, end: date, cfg: ExternalEventsConfig) -> pd.DataFrame:
    """Build an external-events dataframe with columns:
    - date
    - event_cpi, event_fomc, event_election, event_disaster (weighted floats)
    - event_intensity (sum of weights per day)

    Falls back to approximate schedules where live data is unavailable.
    """
    days = _daterange(start, end)
    df = pd.DataFrame({"date": days})

    # Initialize columns
    cols = [
        ("event_cpi", cfg.weight_cpi if cfg.use_cpi else 0.0),
        ("event_fomc", cfg.weight_fomc if cfg.use_fomc else 0.0),
        ("event_election", cfg.weight_elections if cfg.use_elections else 0.0),
        ("event_disaster", cfg.weight_disasters if cfg.use_disasters else 0.0),
    ]
    for name, _ in cols:
        df[name] = 0.0

    # CPI (approximate dates unless future enhancement adds API-backed releases)
    if cfg.use_cpi:
        for d in _approx_cpi_dates(start, end):
            df.loc[df["date"] == d, "event_cpi"] = cfg.weight_cpi

    # FOMC (approximate quarterly schedule)
    if cfg.use_fomc:
        for d in _approx_fomc_dates(start, end):
            df.loc[df["date"] == d, "event_fomc"] = cfg.weight_fomc

    # Elections (US general)
    if cfg.use_elections:
        for d in _election_dates_us(start, end):
            df.loc[df["date"] == d, "event_election"] = cfg.weight_elections

    # Disasters via EONET (live API, best-effort)
    if cfg.use_disasters:
        for d in _disaster_dates_eonet(start, end, cfg.eonet_base_url):
            df.loc[df["date"] == d, "event_disaster"] = cfg.weight_disasters

    # Intensity
    df["event_intensity"] = (
        df["event_cpi"] + df["event_fomc"] + df["event_election"] + df["event_disaster"]
    )

    return df

