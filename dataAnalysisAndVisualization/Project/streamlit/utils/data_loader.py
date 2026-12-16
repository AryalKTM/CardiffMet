from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

BASE_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ROOT_DIR = Path(__file__).resolve().parents[2]
SUMMARY_FILE = Path(__file__).resolve().parent / "precomputed_summary.json"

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


def _resolve_meter_path(meter_type: str, cleaned: bool = True) -> Path:
    """Resolve path to a meter CSV file."""
    base_dir = _get_base_dir(cleaned)
    file_path = base_dir / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        file_path = BASE_DATA_DIR / "meters" / f"{meter_type}.csv"
    return file_path


def _assert_not_lfs_pointer(file_path: Path) -> None:
    """Raise an actionable error if a data file is an unresolved Git LFS pointer."""
    if not file_path.exists():
        return
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()
    if first_line == "version https://git-lfs.github.com/spec/v1":
        raise RuntimeError(
            f"Data file '{file_path}' is an unresolved Git LFS pointer. "
            "Run 'git lfs install && git lfs pull' to download the dataset."
        )


def _read_meter_columns(file_path: Path, target_cols: list[str]) -> pd.DataFrame:
    """Read selected meter columns with timestamp index and float32 optimization."""
    _assert_not_lfs_pointer(file_path)
    if len(target_cols) <= 1:
        return pd.DataFrame()
    df = pd.read_csv(
        file_path,
        usecols=target_cols,
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    for col in df.select_dtypes(include="float64").columns:
        df[col] = df[col].astype(np.float32)
    return df


@st.cache_data(show_spinner=False)
def load_metadata(cleaned: bool = True) -> pd.DataFrame:
    """Load building metadata table."""
    base_dir = _get_base_dir(cleaned)
    meta_path = base_dir / "metadata" / "metadata.csv"
    if not meta_path.exists():
        meta_path = BASE_DATA_DIR / "metadata" / "metadata.csv"

    _assert_not_lfs_pointer(meta_path)
    df = pd.read_csv(meta_path)
    numeric_cols = ["sqm", "sqft", "lat", "lng", "yearbuilt", "numberoffloors", "occupants"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

@st.cache_data(show_spinner=False, max_entries=2)
def load_weather(nrows: int | None = None, cleaned: bool = True) -> pd.DataFrame:
    """Load site weather observations."""
    base_dir = _get_base_dir(cleaned)
    weather_path = base_dir / "weather" / "weather.csv"
    if not weather_path.exists():
        weather_path = BASE_DATA_DIR / "weather" / "weather.csv"

    _assert_not_lfs_pointer(weather_path)
    df = pd.read_csv(weather_path, parse_dates=["timestamp"], nrows=nrows)
    for col in df.select_dtypes(include="float64").columns:
        df[col] = df[col].astype(np.float32)
    return df

@st.cache_data(show_spinner=False, max_entries=1)
def load_meter(
    meter_type: str,
    nrows: int | None = None,
    cleaned: bool = True,
) -> pd.DataFrame:
    """Load hourly time-series readings for a given meter type with float32 optimization."""
    base_dir = _get_base_dir(cleaned)
    file_path = base_dir / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        file_path = BASE_DATA_DIR / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Meter file '{meter_type}.csv' not found in {base_dir}")

    _assert_not_lfs_pointer(file_path)
    df = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
        index_col="timestamp",
        nrows=nrows,
    )
    for col in df.select_dtypes(include="float64").columns:
        df[col] = df[col].astype(np.float32)
    return df

@st.cache_data(show_spinner=False, max_entries=20)
def load_meter_series(
    meter_type: str,
    building_id: str,
    cleaned: bool = True,
) -> pd.Series | None:
    """Load hourly time-series readings for a single building column (low memory)."""
    base_dir = _get_base_dir(cleaned)
    file_path = base_dir / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        file_path = BASE_DATA_DIR / "meters" / f"{meter_type}.csv"
    if not file_path.exists():
        return None
    try:
        df = pd.read_csv(
            file_path,
            usecols=["timestamp", building_id],
            parse_dates=["timestamp"],
            index_col="timestamp",
        )
        return df[building_id].astype(np.float32)
    except Exception:  # noqa: BLE001
        return None

@st.cache_data(show_spinner=False, max_entries=5)
def load_site_meter(
    meter_type: str,
    site: str,
    cleaned: bool = True,
) -> pd.DataFrame:
    """Load hourly time-series readings only for buildings belonging to a specific site."""
    if site == "All Sites":
        return load_meter(meter_type, cleaned=cleaned)

    file_path = _resolve_meter_path(meter_type, cleaned)
    if not file_path.exists():
        raise FileNotFoundError(f"Meter file '{meter_type}.csv' not found in {_get_base_dir(cleaned)}")

    header_cols = list(pd.read_csv(file_path, nrows=0).columns)
    site_prefix = f"{site}_"
    target_cols = ["timestamp"] + [c for c in header_cols if c.startswith(site_prefix)]
    return _read_meter_columns(file_path, target_cols)

@st.cache_data(show_spinner=False, max_entries=5)
def load_meter_buildings(
    meter_type: str,
    building_ids: tuple[str, ...],
    cleaned: bool = True,
) -> pd.DataFrame:
    """Load hourly time-series readings for an explicit list of building IDs."""
    file_path = _resolve_meter_path(meter_type, cleaned)
    if not file_path.exists():
        return pd.DataFrame()

    header_cols = set(pd.read_csv(file_path, nrows=0).columns)
    target_cols = ["timestamp"] + [b for b in building_ids if b in header_cols]
    return _read_meter_columns(file_path, target_cols)


@st.cache_data(show_spinner=False)
def load_all_meter_totals(cleaned: bool = True) -> dict[str, float]:
    """Compute aggregate consumption total for each meter type (fast precomputed cache)."""
    if SUMMARY_FILE.exists():
        try:
            with open(SUMMARY_FILE, "r") as f:
                data = json.load(f)
            key = "clean" if cleaned else "raw"
            if key in data and "totals" in data[key]:
                return data[key]["totals"]
        except Exception:  # noqa: BLE001, S110
            pass

    totals = {}
    for m in METER_TYPES:
        try:
            df = load_meter(m, cleaned=cleaned)
            totals[m] = float(df.sum().sum())
        except Exception:  # noqa: BLE001
            totals[m] = 0.0
    return totals

def load_meter_building_counts(cleaned: bool = True) -> dict[str, int]:
    """Return building counts equipped per meter type (fast precomputed cache)."""
    if SUMMARY_FILE.exists():
        try:
            with open(SUMMARY_FILE, "r") as f:
                data = json.load(f)
            key = "clean" if cleaned else "raw"
            if key in data and "counts" in data[key]:
                return data[key]["counts"]
        except Exception:  # noqa: BLE001, S110
            pass
    return {}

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
    if not site or site == "All Sites":
        return list(df_meter.columns)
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
