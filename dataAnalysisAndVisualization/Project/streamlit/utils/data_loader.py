from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

import streamlit as st

BASE_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ROOT_DIR = Path(__file__).resolve().parents[2]

METER_TYPES = [
    "electricity",
    "chilledwater",
    "gas",
    "hotwater",
    "steam",
    "water",
    "irrigation",
    "solar",
]

def _get_base_dir(cleaned: bool = True) -> Path:
    """Resolve directory path for cleaned or raw data with robust fallback."""
    if cleaned:
        clean_path = BASE_DATA_DIR / "clean"
        if clean_path.exists():
            return clean_path
        alt_clean = ROOT_DIR / "cleaned_data"
        if alt_clean.exists():
            return alt_clean
        return BASE_DATA_DIR
    else:
        raw_path = BASE_DATA_DIR / "raw"
        if raw_path.exists():
            return raw_path
        return BASE_DATA_DIR

@st.cache_data(show_spinner=False)
def load_metadata(cleaned: bool = True) -> pd.DataFrame:
    """Load building metadata table."""
    base_dir = _get_base_dir(cleaned)
    meta_path = base_dir / "metadata" / "metadata.csv"
    if not meta_path.exists():
        meta_path = BASE_DATA_DIR / "metadata" / "metadata.csv"
    
    df = pd.read_csv(meta_path)
    numeric_cols = ["sqm", "sqft", "lat", "lng", "yearbuilt", "numberoffloors", "occupants"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

@st.cache_data(show_spinner=False)
def load_weather(nrows: int | None = None, cleaned: bool = True) -> pd.DataFrame:
    """Load site weather observations."""
    base_dir = _get_base_dir(cleaned)
    weather_path = base_dir / "weather" / "weather.csv"
    if not weather_path.exists():
        weather_path = BASE_DATA_DIR / "weather" / "weather.csv"
        
    df = pd.read_csv(weather_path, parse_dates=["timestamp"], nrows=nrows)
    return df

@st.cache_data(show_spinner=False)
def load_meter(
    meter_type: str,
    nrows: int | None = None,
    cleaned: bool = True,
) -> pd.DataFrame:
    """Load hourly time-series readings for a given meter type."""
    base_dir = _get_base_dir(cleaned)
    file_path = base_dir / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        file_path = BASE_DATA_DIR / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Meter file '{meter_type}.csv' not found in {base_dir}")

    df = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
        index_col="timestamp",
        nrows=nrows,
    )
    return df

@st.cache_data(show_spinner=False)
def load_all_meter_totals(cleaned: bool = True) -> dict[str, float]:
    """Compute aggregate consumption total for each meter type (cached)."""
    totals = {}
    for m in METER_TYPES:
        try:
            df = load_meter(m, cleaned=cleaned)
            totals[m] = float(df.sum().sum())
        except Exception:  # noqa: BLE001
            totals[m] = 0.0
    return totals

def get_sites(meta: pd.DataFrame) -> list[str]:
    """Return sorted unique site identifiers."""
    if "site_id" in meta.columns:
        return sorted([str(s) for s in meta["site_id"].dropna().unique()])
    return []

def get_usage_types(meta: pd.DataFrame) -> list[str]:
    """Return sorted primary space usage categories."""
    if "primaryspaceusage" in meta.columns:
        return sorted([str(u) for u in meta["primaryspaceusage"].dropna().unique() if str(u).strip()])
    return []

def get_buildings_for_site(meta: pd.DataFrame, site: str) -> pd.DataFrame:
    """Filter metadata to a specific site."""
    if "site_id" in meta.columns:
        return meta[meta["site_id"] == site].copy()
    return meta.copy()

def get_meter_columns_for_site(df_meter: pd.DataFrame, site: str) -> list[str]:
    """Extract columns from meter DataFrame that belong to a specific site."""
    prefix = f"{site}_"
    return [col for col in df_meter.columns if col.startswith(prefix)]

def get_active_meters_for_building(meta: pd.DataFrame, building_id: str) -> list[str]:
    """Determine which meters are recorded or flagged for a given building."""
    match = meta[meta["building_id"] == building_id]
    if match.empty:
        return []
    row = match.iloc[0]
    active = []
    for m in METER_TYPES:
        if m in row.index:
            val = str(row[m]).strip().lower()
            if val in ["yes", "1", "true", "1.0"]:
                active.append(m)
    return active

def get_building_info(meta: pd.DataFrame, building_id: str) -> dict[str, Any]:
    """Retrieve full attribute dictionary for a single building."""
    match = meta[meta["building_id"] == building_id]
    if match.empty:
        return {}
    return match.iloc[0].to_dict()