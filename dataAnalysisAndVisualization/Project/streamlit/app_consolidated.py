from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Bipashree Aryal - DAS7000",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_styles():
    st.markdown(
        """
        <style>
        /* Card metrics visual styling */
        div[data-testid="stMetric"] {
            background-color: rgba(240, 242, 246, 0.5);
            border: 1px solid rgba(200, 205, 215, 0.4);
            border-radius: 8px;
            padding: 12px 16px;
            transition: all 0.2s ease-in-out;
        }
        div[data-testid="stMetric"]:hover {
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            border-color: rgba(100, 110, 130, 0.4);
        }
        /* Custom section headers */
        .section-header {
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            color: #1f2937;
        }
        /* Subtitle formatting */
        .page-subtitle {
            font-size: 0.95rem;
            color: #6b7280;
            margin-bottom: 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, icon: str | None = None):
    """Render consistent clean header banner across all dashboard pages."""
    inject_custom_styles()
    header_text = f"{icon} {title}" if icon else title
    st.title(header_text)
    st.markdown(f"<div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DATA_DIR = ROOT_DIR / "data"
SUMMARY_FILE = Path(__file__).resolve().parent / "utils" / "precomputed_summary.json"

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


def _read_meter_columns(file_path: Path, target_cols: list[str]) -> pd.DataFrame:
    """Read selected meter columns with timestamp index and float32 optimization."""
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
    except Exception:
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
        except Exception:
            pass

    totals = {}
    for m in METER_TYPES:
        try:
            df = load_meter(m, cleaned=cleaned)
            totals[m] = float(df.sum().sum())
        except Exception:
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
        except Exception:
            pass
    return {}

@st.cache_data(show_spinner=False)
def load_cleaning_report() -> dict[str, Any]:
    """Return the cleaning report saved by app_cleaning.py (empty if it is missing)."""
    if SUMMARY_FILE.exists():
        try:
            with open(SUMMARY_FILE, "r") as f:
                return json.load(f).get("cleaning", {})
        except Exception:
            pass
    return {}

METER_LABELS = {
    "electricity": "Electricity",
    "chilledwater": "Chilled Water",
    "gas": "Gas",
    "hotwater": "Hot Water",
    "steam": "Steam",
    "water": "Water",
    "irrigation": "Irrigation",
    "solar": "Solar",
}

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


def compute_portfolio_kpis(meta: pd.DataFrame) -> dict[str, float | int]:
    """Compute top-level summary metrics for the full building portfolio."""
    total_buildings = len(meta)
    total_sites = int(meta["site_id"].nunique()) if "site_id" in meta.columns else 0
    total_area_sqm = float(meta["sqm"].sum()) if "sqm" in meta.columns else 0.0
    median_year = float(meta["yearbuilt"].median()) if "yearbuilt" in meta.columns and meta["yearbuilt"].notna().any() else np.nan

    return {
        "total_buildings": total_buildings,
        "total_sites": total_sites,
        "total_area_sqm": total_area_sqm,
        "median_year": median_year,
    }

def compute_site_totals(df_meter: pd.DataFrame, sites: list[str]) -> pd.DataFrame:
    """Compute aggregate meter consumption and building counts per campus site."""
    site_totals = []
    for s in sites:
        cols = [c for c in df_meter.columns if c.startswith(f"{s}_")]
        if cols:
            total_val = float(df_meter[cols].sum().sum())
            site_totals.append({
                "Site": s,
                "Total Consumption": total_val,
                "Buildings Count": len(cols),
            })
    if not site_totals:
        return pd.DataFrame(columns=["Site", "Total Consumption", "Buildings Count"])
    res = pd.DataFrame(site_totals)
    res = res.sort_values("Total Consumption", ascending=False)
    return res

def compute_top_consumers(
    df_meter: pd.DataFrame, site: str | None = None, n: int = 15
) -> pd.DataFrame:
    """Identify and rank top consuming buildings for a given meter utility."""
    if site and site != "All Sites":
        cols = [c for c in df_meter.columns if c.startswith(f"{site}_")]
    else:
        cols = list(df_meter.columns)

    if not cols:
        return pd.DataFrame(columns=["building", "total_consumption", "share_pct"])

    totals = df_meter[cols].sum().sort_values(ascending=False)
    sum_all = totals.sum()

    top_s = totals.head(n)
    res = pd.DataFrame({
        "building": top_s.index,
        "total_consumption": top_s.values,
        "share_pct": ((top_s.values / sum_all * 100.0) if sum_all > 0 else 0.0),
    })
    return res

def compute_monthly_aggregates(
    df_meter: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Aggregate hourly consumption series into calendar month totals."""
    subset = df_meter[columns] if columns else df_meter
    monthly = subset.resample("ME").sum()
    return monthly

def compute_series_stats(series: pd.Series) -> dict[str, float]:
    """Compute summary operational metrics for a building's energy time-series."""
    clean_s = series.dropna()
    if clean_s.empty:
        return {
            "total": 0.0,
            "mean": 0.0,
            "peak": 0.0,
            "min": 0.0,
            "std": 0.0,
            "load_factor": 0.0,
            "missing_pct": 100.0,
        }

    total = float(clean_s.sum())
    mean_val = float(clean_s.mean())
    peak_val = float(clean_s.max())
    min_val = float(clean_s.min())
    std_val = float(clean_s.std())
    load_factor = (mean_val / peak_val * 100.0) if peak_val > 0 else 0.0
    missing_pct = float(series.isna().mean() * 100.0)

    return {
        "total": total,
        "mean": mean_val,
        "peak": peak_val,
        "min": min_val,
        "std": std_val,
        "load_factor": load_factor,
        "missing_pct": missing_pct,
    }

def compute_diurnal_profile(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Calculate 24-hour average consumption profile across selected buildings."""
    subset = df[columns].copy()
    subset["hour"] = subset.index.hour
    
    hourly_mean = subset.groupby("hour")[columns].mean()
    if len(columns) > 1:
        overall_mean = hourly_mean.mean(axis=1)
        res = pd.DataFrame({"mean": overall_mean}, index=hourly_mean.index)
        return res
    else:
        return pd.DataFrame({"mean": hourly_mean[columns[0]]}, index=hourly_mean.index)

def compute_weekday_weekend_profile(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.Series, pd.Series]:
    """Calculate 24-hour profiles separated into Weekdays vs Weekends."""
    subset = df[columns].copy()
    subset["hour"] = subset.index.hour
    subset["is_weekend"] = subset.index.dayofweek >= 5

    weekday = subset[~subset["is_weekend"]].groupby("hour")[columns].mean()
    weekend = subset[subset["is_weekend"]].groupby("hour")[columns].mean()

    s_weekday = weekday.mean(axis=1) if len(columns) > 1 else weekday[columns[0]]
    s_weekend = weekend.mean(axis=1) if len(columns) > 1 else weekend[columns[0]]

    return s_weekday, s_weekend

def compute_heatmap_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute day-of-week by hour-of-day mean consumption matrix."""
    subset = df[columns].copy()
    subset["hour"] = subset.index.hour
    subset["dow"] = subset.index.day_name()

    agg = subset.groupby(["dow", "hour"])[columns].mean()
    mean_val = agg.mean(axis=1).reset_index()
    mean_val.columns = ["Day", "Hour", "Mean"]

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = mean_val.pivot(index="Day", columns="Hour", values="Mean")
    return pivot.reindex([d for d in dow_order if d in pivot.index])

def compute_weather_kpis(site_weather: pd.DataFrame) -> dict[str, float | int]:
    """Compute summary climate metrics for a campus weather station."""
    if site_weather.empty:
        return {
            "records": 0,
            "mean_temp": 0.0,
            "min_temp": 0.0,
            "max_temp": 0.0,
            "mean_wind": 0.0,
            "total_precip": 0.0,
        }

    return {
        "records": len(site_weather),
        "mean_temp": float(site_weather["airTemperature"].mean()) if "airTemperature" in site_weather else 0.0,
        "min_temp": float(site_weather["airTemperature"].min()) if "airTemperature" in site_weather else 0.0,
        "max_temp": float(site_weather["airTemperature"].max()) if "airTemperature" in site_weather else 0.0,
        "mean_wind": float(site_weather["windSpeed"].mean()) if "windSpeed" in site_weather else 0.0,
        "total_precip": float(site_weather["precipDepth1HR"].sum()) if "precipDepth1HR" in site_weather else 0.0,
    }

def align_energy_and_weather(
    df_meter: pd.DataFrame, site_cols: list[str], site_weather: pd.DataFrame
) -> pd.DataFrame:
    """Align daily total consumption with daily mean outdoor temperature."""
    if not site_cols or site_weather.empty:
        return pd.DataFrame(columns=["consumption", "temperature"])

    daily_energy = df_meter[site_cols].sum(axis=1).resample("D").sum()
    daily_temp = site_weather.set_index("timestamp")["airTemperature"].resample("D").mean()

    aligned = pd.DataFrame({
        "consumption": daily_energy,
        "temperature": daily_temp,
    }).dropna()

    return aligned


PALETTE = px.colors.qualitative.Set2
HEATMAP_COLORSCALE = "YlOrRd"
TEMP_COLORSCALE = "RdBu_r"
PLOTLY_CONFIG = {"responsive": True, "displayModeBar": False}


def apply_theme(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    """Apply standard clean styling across all dashboard charts."""
    layout_kwargs: dict = {
        "template": "plotly_white",
        "height": height,
        "margin": {"l": 40, "r": 30, "t": 50, "b": 40},
        "font": {"family": "sans-serif", "size": 12},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.25,
            "xanchor": "center",
            "x": 0.5,
        },
    }
    existing_title = fig.layout.title.text if fig.layout.title else None
    resolved_title = title if title is not None else existing_title
    if resolved_title:
        layout_kwargs["title"] = {"text": resolved_title, "font": {"size": 14, "color": "#1e293b"}}

    fig.update_layout(**layout_kwargs)
    return fig


def site_map(meta: pd.DataFrame, color_by: str = "site_id") -> go.Figure:
    """Interactive geographic map of building locations (OpenStreetMap)."""
    valid_coords = meta.dropna(subset=["lat", "lng"]).copy()
    if valid_coords.empty:
        fig = go.Figure()
        fig.add_annotation(text="No geographic coordinates available.", showarrow=False)
        return apply_theme(fig, height=500)

    valid_coords["size_mapped"] = valid_coords["sqm"].fillna(valid_coords["sqm"].median() or 500)
    valid_coords["size_mapped"] = np.clip(valid_coords["size_mapped"], 100, 40000)

    fig = px.scatter_map(
        valid_coords,
        lat="lat",
        lon="lng",
        color=color_by,
        size="size_mapped",
        hover_name="building_id",
        hover_data={
            "site_id": True,
            "primaryspaceusage": True,
            "sqm": ":,.0f",
            "yearbuilt": True,
            "lat": False,
            "lng": False,
            "size_mapped": False,
        },
        color_discrete_sequence=PALETTE,
        zoom=2.2,
        map_style="open-street-map",
        title="Building Locations (point size shows floor area)",
    )
    fig.update_layout(height=520, margin={"l": 0, "r": 0, "t": 40, "b": 0})
    return fig


def space_usage_bar(meta: pd.DataFrame) -> go.Figure:
    """Simple clean horizontal bar chart showing building counts by space usage."""
    usage_counts = meta["primaryspaceusage"].value_counts().reset_index()
    usage_counts.columns = ["Building Type", "Count"]
    usage_counts = usage_counts.sort_values("Count", ascending=True)

    fig = px.bar(
        usage_counts,
        x="Count",
        y="Building Type",
        orientation="h",
        color_discrete_sequence=[PALETTE[0]],
        title="Number of Buildings by Building Type",
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Number of Buildings", yaxis_title="")
    return apply_theme(fig, height=380)


def distribution_histogram(
    df: pd.DataFrame,
    column: str,
    title: str,
    nbins: int = 30,
    color_idx: int = 0,
    x_label: str | None = None,
) -> go.Figure:
    """Simple clean histogram distribution without cluttering marginal boxplots."""
    clean_series = df[column].dropna()
    fig = px.histogram(
        clean_series,
        x=column,
        nbins=nbins,
        color_discrete_sequence=[PALETTE[color_idx % len(PALETTE)]],
        title=title,
    )
    fig.update_layout(
        xaxis_title=x_label or column.capitalize(),
        yaxis_title="Number of Buildings",
        bargap=0.08,
    )
    return apply_theme(fig, height=340)


def utility_totals_bar(totals_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart showing aggregate recorded consumption by meter type."""
    sorted_df = totals_df.sort_values("Total Consumption", ascending=True)
    fig = px.bar(
        sorted_df,
        y="Meter Type",
        x="Total Consumption",
        orientation="h",
        color="Total Consumption",
        color_continuous_scale="Blues",
        title="Total Reading by Meter Type (2016–2017)",
    )
    fig.update_layout(
        yaxis_title="",
        xaxis_title="Total reading (units differ by meter type)",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=360)


def site_consumption_bar(site_totals_df: pd.DataFrame, utility_name: str) -> go.Figure:
    """Campus-level cumulative energy comparison bar chart."""
    if site_totals_df.empty or "Site" not in site_totals_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No readings for this meter type at any site.", showarrow=False)
        return apply_theme(fig, height=380)

    fig = px.bar(
        site_totals_df,
        x="Site",
        y="Total Consumption",
        color="Total Consumption",
        color_continuous_scale="Teal",
        hover_data={"Buildings Count": True},
        title=f"Total {utility_name.capitalize()} Use by Site (2016–2017)",
    )
    fig.update_layout(
        xaxis_title="Site",
        yaxis_title="Total Use",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=380)


def top_consumers_bar(top_df: pd.DataFrame, title: str = "Buildings That Use the Most") -> go.Figure:
    """Clean ranked horizontal bar chart of the highest consuming facilities."""
    if top_df.empty or "building" not in top_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No building readings available.", showarrow=False)
        return apply_theme(fig, height=360)

    sorted_df = top_df.sort_values("total_consumption", ascending=True)
    fig = px.bar(
        sorted_df,
        y="building",
        x="total_consumption",
        orientation="h",
        color="total_consumption",
        color_continuous_scale="Reds",
        hover_data={"share_pct": ":.2f"},
        labels={"building": "Building", "total_consumption": "Total Use", "share_pct": "Share of Total (%)"},
        title=title,
    )
    fig.update_layout(
        yaxis_title="",
        xaxis_title="Total Use (2016–2017)",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=max(360, len(top_df) * 25))


def box_by_group(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str = "",
    y_label: str = "",
) -> go.Figure:
    """Box plot showing distribution variance across facility usage categories."""
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=x_col,
        color_discrete_sequence=PALETTE,
        title=title,
    )
    fig.update_layout(
        showlegend=False,
        xaxis_tickangle=-35,
        xaxis_title=x_label,
        yaxis_title=y_label,
    )
    return apply_theme(fig, height=400)


def monthly_trend_chart(
    monthly_df: pd.DataFrame,
    title: str = "Monthly Total",
) -> go.Figure:
    """Clean monthly trend line with markers showing consumption progression."""
    fig = go.Figure()
    for i, col in enumerate(monthly_df.columns):
        fig.add_trace(
            go.Scatter(
                x=monthly_df.index.strftime("%b %Y"),
                y=monthly_df[col],
                mode="lines+markers",
                name=col,
                line={"color": PALETTE[i % len(PALETTE)], "width": 2.5},
                marker={"size": 7},
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Monthly Total",
    )
    return apply_theme(fig, height=380)


def seasonal_bar_chart(season_df: pd.DataFrame, utility_name: str) -> go.Figure:
    """Clean seasonal average comparison bar chart."""
    fig = px.bar(
        season_df,
        x="Season",
        y=f"{utility_name.capitalize()} Total",
        color="Season",
        color_discrete_map={
            "Winter": "#4575b4",
            "Spring": "#74add1",
            "Summer": "#f46d43",
            "Autumn": "#fdae61",
        },
        title=f"Average Monthly {utility_name.capitalize()} Use by Season",
    )
    fig.update_layout(showlegend=False, yaxis_title="Average Monthly Total", xaxis_title="")
    return apply_theme(fig, height=380)


def timeseries_line(
    df: pd.DataFrame,
    columns: list[str],
    title: str = "Meter Readings Over Time",
    y_label: str = "Reading",
) -> go.Figure:
    """Simple clean interactive time-series line chart (no clunky range slider)."""
    fig = go.Figure()
    for i, col in enumerate(columns):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                mode="lines",
                name=col,
                line={"color": PALETTE[i % len(PALETTE)], "width": 1.5},
                opacity=0.85,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_label,
    )
    return apply_theme(fig, height=420)


def diurnal_profile_chart(
    profile_df: pd.DataFrame,
    title: str = "Average Use Through the Day",
) -> go.Figure:
    """Clean 24-hour diurnal profile curve with hourly markers."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=profile_df.index,
            y=profile_df["mean"],
            mode="lines+markers",
            name="Average",
            line={"color": PALETTE[0], "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Hour of Day (00:00 - 23:00)",
        yaxis_title="Average Reading",
        xaxis={"dtick": 2},
    )
    return apply_theme(fig, height=360)


def weekday_vs_weekend_chart(
    s_weekday: pd.Series,
    s_weekend: pd.Series,
    title: str = "Weekday vs Weekend",
) -> go.Figure:
    """Clean comparative load profile contrasting operational days vs weekends."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s_weekday.index,
            y=s_weekday.values,
            mode="lines+markers",
            name="Weekday (Mon–Fri)",
            line={"color": PALETTE[1], "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s_weekend.index,
            y=s_weekend.values,
            mode="lines+markers",
            name="Weekend (Sat–Sun)",
            line={"color": PALETTE[2], "width": 2.5, "dash": "dash"},
            marker={"size": 6},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Hour of Day (00:00 - 23:00)",
        yaxis_title="Average Reading",
        xaxis={"dtick": 2},
    )
    return apply_theme(fig, height=360)


def hour_dow_heatmap(
    pivot_df: pd.DataFrame,
    title: str = "Average Use by Hour and Day of the Week",
) -> go.Figure:
    """2D Heatmap visualizing weekly operational rhythms."""
    fig = px.imshow(
        pivot_df,
        aspect="auto",
        color_continuous_scale=HEATMAP_COLORSCALE,
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Average Reading"},
        title=title,
    )
    fig.update_layout(
        xaxis={"dtick": 2},
        margin={"l": 40, "r": 40, "t": 50, "b": 40},
        height=360,
    )
    return fig


def weather_timeseries_line(
    df: pd.DataFrame,
    var_col: str,
    site: str,
    var_label: str | None = None,
) -> go.Figure:
    """Clean line chart for a meteorological variable over time."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    if site == "All Sites" or ("site_id" in df.columns and df["site_id"].nunique() > 1):
        plot_df = df.groupby("timestamp", as_index=False)[var_col].mean()
    else:
        plot_df = df

    fig = px.line(
        plot_df,
        x="timestamp",
        y=var_col,
        title=f"{var_label or var_col} Over Time — {site_label}",
        color_discrete_sequence=["#2b8cbe"],
    )
    fig.update_layout(xaxis_title="Date", yaxis_title=var_label or var_col)
    return apply_theme(fig, height=360)


def weather_month_hour_heatmap(p_table: pd.DataFrame, site: str) -> go.Figure:
    """Clean 2D temperature heatmap across Month × Hour of Day."""
    fig = px.imshow(
        p_table,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        labels={"x": "Hour of Day", "y": "Month", "color": "Temperature (°C)"},
        title=f"Average Outdoor Temperature by Month and Hour — {site}",
    )
    fig.update_layout(height=380, xaxis={"dtick": 2})
    return fig


def weather_correlation_heatmap(weather: pd.DataFrame, site: str) -> go.Figure:
    """Correlation matrix across atmospheric observation variables."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    site_w = (
        weather[weather["site_id"] == site]
        if ("site_id" in weather.columns and site != "All Sites")
        else weather
    )
    numeric_w = site_w.select_dtypes(include="number")
    corr = numeric_w.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Correlation Between Weather Measurements — {site_label}",
    )
    return apply_theme(fig, height=420)


def energy_vs_temperature_scatter(
    df_daily: pd.DataFrame,
    meter_name: str,
    site: str,
) -> go.Figure:
    """Clean scatter plot of daily consumption against outdoor temperature."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    fig = px.scatter(
        df_daily,
        x="temperature",
        y="consumption",
        color_discrete_sequence=[PALETTE[3]],
        opacity=0.55,
        title=f"Daily {meter_name.capitalize()} Use vs Outdoor Temperature — {site_label}",
        labels={
            "temperature": "Daily Average Temperature (°C)",
            "consumption": f"Daily {meter_name.capitalize()} Total",
        },
    )
    return apply_theme(fig, height=400)


def peer_benchmark_histogram(
    peers: pd.DataFrame,
    col: str,
    building_val: float | None,
    building_id: str,
    usage: str,
    title: str,
    x_label: str,
    color_hex: str = "#8da0cb",
    nbins: int = 25,
) -> go.Figure:
    """Clean peer benchmark histogram with a clear marker line for the selected building."""
    fig = px.histogram(
        peers,
        x=col,
        nbins=nbins,
        title=title,
        labels={col: x_label},
        color_discrete_sequence=[color_hex],
    )
    if building_val is not None and pd.notna(building_val):
        fig.add_vline(
            x=float(building_val),
            line_dash="dash",
            line_color="#e11d48",
            line_width=2.5,
            annotation_text=f"This building: {building_val:,.1f}",
            annotation_position="top right",
        )
    fig.update_layout(yaxis_title="Number of Buildings", bargap=0.08)
    return apply_theme(fig, height=350)


def missing_comparison_bar(audit_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing missing data points before and after cleaning."""
    fig = px.bar(
        audit_df,
        x="Meter Type",
        y=["Missing Before Cleaning", "Missing After Cleaning"],
        barmode="group",
        color_discrete_map={"Missing Before Cleaning": "#ef4444", "Missing After Cleaning": "#3b82f6"},
        title="Missing Readings Before and After Cleaning",
    )
    fig.update_layout(
        yaxis_title="Number of Missing Readings",
        xaxis_title="",
        legend_title="",
    )
    return apply_theme(fig, height=360)


def page_overview():
    """Page: General Overview."""
    render_page_header(
        title="Overview",
        subtitle="A summary of all 1,636 buildings in the dataset across 19 sites: where they are, what they are used for, and how much each meter type recorded in 2016 and 2017.",
    )

    meta = load_metadata()
    kpis = compute_portfolio_kpis(meta)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Buildings", f"{kpis['total_buildings']:,}")
    k2.metric("Sites", f"{kpis['total_sites']}")
    k3.metric("Total Floor Area", f"{kpis['total_area_sqm'] / 1e6:.2f}M m²")
    k4.metric("Meter Types", f"{len(METER_TYPES)}")
    k5.metric(
        "Median Year Built",
        f"{kpis['median_year']:.0f}" if pd.notna(kpis["median_year"]) else "N/A",
    )

    st.divider()

    st.markdown("### Where the Buildings Are")
    col_map_opt, _ = st.columns([1, 2])
    with col_map_opt:
        map_color_choice = st.radio(
            "Colour points by:",
            options=["site_id", "primaryspaceusage"],
            format_func=lambda x: "Site" if x == "site_id" else "Building type",
            horizontal=True,
        )

    st.plotly_chart(site_map(meta, color_by=map_color_choice))

    st.divider()

    st.markdown("### Building Types, Size, Age and Height")
    col_usage, col_sqm = st.columns(2)

    with col_usage:
        if "primaryspaceusage" in meta.columns:
            st.plotly_chart(space_usage_bar(meta))

    with col_sqm:
        if "sqm" in meta.columns:
            st.plotly_chart(
                distribution_histogram(
                    meta,
                    "sqm",
                    title="Floor Area of Buildings (m²)",
                    nbins=35,
                    color_idx=1,
                    x_label="Floor Area (m²)",
                )
            )

    col_year, col_floors = st.columns(2)
    with col_year:
        if "yearbuilt" in meta.columns and meta["yearbuilt"].notna().any():
            st.plotly_chart(
                distribution_histogram(
                    meta,
                    "yearbuilt",
                    title="Year Buildings Were Built",
                    nbins=30,
                    color_idx=2,
                    x_label="Year Built",
                )
            )

    with col_floors:
        if "numberoffloors" in meta.columns and meta["numberoffloors"].notna().any():
            st.plotly_chart(
                distribution_histogram(
                    meta,
                    "numberoffloors",
                    title="Number of Floors per Building",
                    nbins=20,
                    color_idx=3,
                    x_label="Number of Floors",
                )
            )

    st.divider()

    st.markdown("### Total Readings by Meter Type")
    st.caption(
        "Each meter type measures something different (for example, water is not energy), "
        "so the totals show the scale of each one but cannot be compared directly."
    )

    with st.spinner("Adding up the totals for each meter type..."):
        meter_totals = load_all_meter_totals()

    col_chart, col_table = st.columns([3, 2])

    with col_chart:
        totals_df = (
            pd.DataFrame([{"Meter Type": k.capitalize(), "Total Consumption": v} for k, v in meter_totals.items()])
            .sort_values("Total Consumption", ascending=True)
        )
        st.plotly_chart(utility_totals_bar(totals_df))

    with col_table:
        st.markdown("#### Summary by Meter Type")
        building_counts = load_meter_building_counts()
        table_rows = []
        for m in METER_TYPES:
            col_count = building_counts.get(m)
            if col_count is None:
                try:
                    df_m = load_meter(m, nrows=5)
                    col_count = len(df_m.columns)
                except Exception:
                    col_count = 0
            table_rows.append({
                "Meter Type": m.capitalize(),
                "Buildings with Meter": col_count,
                "Total Reading": f"{meter_totals.get(m, 0):,.0f}",
            })
        st.dataframe(pd.DataFrame(table_rows), hide_index=True)


def page_energy_analysis():
    """Page: Energy Use and Trends."""
    render_page_header(
        title="Energy Use and Trends",
        subtitle="Compare use between sites, individual buildings and building types, and see how it changes across the months and seasons.",
    )

    meta = load_metadata()
    all_sites = get_sites(meta)

    c_filter1, c_filter2 = st.columns(2)
    with c_filter1:
        selected_utility = st.selectbox(
            "Meter type:",
            options=METER_TYPES,
            index=0,
            format_func=lambda x: x.capitalize(),
        )
    with c_filter2:
        selected_site_filter = st.selectbox(
            "Site:",
            options=["All Sites"] + all_sites,
            index=0,
        )

    st.divider()

    with st.spinner(f"Loading {selected_utility.capitalize()} readings..."):
        df_meter = load_meter(selected_utility)

    st.markdown("### Total Use by Site")
    st.caption("Sites with more buildings usually have higher totals, so this shows the size of each site as well as how much it uses.")

    site_totals_df = compute_site_totals(df_meter, all_sites)

    if not site_totals_df.empty:
        st.plotly_chart(site_consumption_bar(site_totals_df, selected_utility))
    else:
        st.info("No readings for this meter type at any site.")

    st.divider()

    st.markdown("### Buildings That Use the Most")
    col_top_opts, _ = st.columns([1, 2])
    with col_top_opts:
        top_n = st.slider("Number of buildings to show:", min_value=5, max_value=30, value=15, step=5)

    top_df = compute_top_consumers(df_meter, site=selected_site_filter, n=top_n)

    if not top_df.empty:
        t1, t2 = st.columns([3, 1])
        with t1:
            st.plotly_chart(
                top_consumers_bar(
                    top_df,
                    title=f"Top {top_n} Buildings by {selected_utility.capitalize()} Use ({selected_site_filter})",
                )
            )
        with t2:
            st.markdown("#### Share of Total")
            top_share = top_df["share_pct"].sum()
            st.metric(
                f"Top {top_n} Buildings' Share",
                f"{top_share:.1f}%",
                help="The share of the total use that comes from these buildings.",
            )
            highest_bld = top_df.iloc[0]["building"]
            highest_val = top_df.iloc[0]["total_consumption"]
            st.metric("Highest User", highest_bld, f"{highest_val:,.0f}")
            st.dataframe(
                top_df[["building", "total_consumption"]]
                .head(10)
                .rename(columns={"building": "Building", "total_consumption": "Total Use"}),
                hide_index=True,
            )
    else:
        st.warning("No buildings match this filter.")

    st.divider()

    st.markdown("### Use by Building Type")
    st.caption(
        "Each box shows the middle half of the buildings in that group, and the line inside it is the median. "
        "Dots are buildings that are much higher or lower than the rest. Building size is not taken into account."
    )

    building_sums = df_meter.sum()
    usage_rows = []
    for bld, total_val in building_sums.items():
        match = meta[meta["building_id"] == bld]
        if not match.empty:
            usage = match.iloc[0].get("primaryspaceusage")
            site_id = match.iloc[0].get("site_id")
            if pd.notna(usage) and str(usage).strip():
                if selected_site_filter == "All Sites" or site_id == selected_site_filter:
                    usage_rows.append({
                        "building": bld,
                        "primaryspaceusage": str(usage).strip(),
                        "total_consumption": float(total_val),
                    })

    usage_df = pd.DataFrame(usage_rows)
    if not usage_df.empty:
        st.plotly_chart(
            box_by_group(
                usage_df,
                x_col="primaryspaceusage",
                y_col="total_consumption",
                title=f"Total {selected_utility.capitalize()} Use per Building, by Building Type ({selected_site_filter})",
                x_label="Building Type",
                y_label="Total Use per Building",
            )
        )
    else:
        st.info("No building type information for these buildings.")

    st.divider()

    st.markdown("### Monthly and Seasonal Patterns")
    st.caption("Seasons are for the northern hemisphere, where all of the sites are.")

    if selected_site_filter != "All Sites":
        site_meter_cols = get_meter_columns_for_site(df_meter, selected_site_filter)
        trend_data = df_meter[site_meter_cols] if site_meter_cols else df_meter
    else:
        trend_data = df_meter

    monthly_agg = compute_monthly_aggregates(trend_data)
    monthly_total = monthly_agg.sum(axis=1).to_frame(name=f"{selected_utility.capitalize()} Total")

    col_trend_chart, col_season_chart = st.columns([2, 1])

    with col_trend_chart:
        st.plotly_chart(
            monthly_trend_chart(
                monthly_total,
                title=f"Monthly Total {selected_utility.capitalize()} Use ({selected_site_filter})",
            )
        )

    with col_season_chart:
        monthly_total["month"] = monthly_total.index.month
        season_map = {
            12: "Winter", 1: "Winter", 2: "Winter",
            3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Autumn", 10: "Autumn", 11: "Autumn",
        }
        monthly_total["Season"] = monthly_total["month"].map(season_map)
        season_agg = (
            monthly_total.groupby("Season")[f"{selected_utility.capitalize()} Total"]
            .mean()
            .reindex(["Winter", "Spring", "Summer", "Autumn"])
            .reset_index()
        )
        st.plotly_chart(seasonal_bar_chart(season_agg, selected_utility))


def page_meter_explorer():
    """Page: Meter Readings Over Time."""
    render_page_header(
        title="Meter Readings Over Time",
        subtitle="Look at hourly meter readings in detail, and see how use changes through the day and across the week.",
    )

    meta = load_metadata()
    sites = get_sites(meta)

    st.sidebar.markdown("### Filters")
    selected_meter = st.sidebar.selectbox("Meter type:", METER_TYPES, index=0, format_func=lambda x: x.capitalize())
    selected_site = st.sidebar.selectbox("Site:", ["All Sites"] + sites, index=0)

    spinner_scope = "all sites" if selected_site == "All Sites" else selected_site
    with st.spinner(f"Loading {selected_meter.capitalize()} readings for {spinner_scope}..."):
        if selected_site == "All Sites":
            df_full = load_meter(selected_meter)
        else:
            df_full = load_site_meter(selected_meter, selected_site)

    site_buildings = list(df_full.columns)
    if not site_buildings:
        scope_msg = "all sites" if selected_site == "All Sites" else f"site **{selected_site}**"
        st.warning(f"No {selected_meter.capitalize()} readings available for {scope_msg}.")
        st.stop()

    availability_msg = "across all sites" if selected_site == "All Sites" else "at this site"
    st.sidebar.markdown(f"**{len(site_buildings)}** buildings available {availability_msg}.")

    building_options = ["All Buildings"] + site_buildings
    selected_buildings = st.sidebar.multiselect(
        "Buildings (up to 10):",
        options=building_options,
        default=["All Buildings"],
        max_selections=10,
    )

    if not selected_buildings:
        st.info("Select at least one building in the sidebar.")
        st.stop()

    use_all_buildings = "All Buildings" in selected_buildings
    inspected_buildings = site_buildings if use_all_buildings else selected_buildings
    extra_buildings = [b for b in selected_buildings if b != "All Buildings"] if use_all_buildings else []

    min_date = df_full.index.min().date()
    max_date = df_full.index.max().date()
    date_range = st.sidebar.date_input(
        "Date range:",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    resample_freq = st.sidebar.selectbox(
        "Show readings as:",
        options=["Hourly", "Daily total", "Weekly total", "Monthly total"],
        index=0,
    )

    if len(date_range) == 2:
        start_d, end_d = date_range
        df_slice = df_full.loc[str(start_d):str(end_d)]
    else:
        df_slice = df_full

    subset = df_slice[inspected_buildings]
    agg_series = subset.mean(axis=1) if len(inspected_buildings) > 1 else subset[inspected_buildings[0]]
    stats = compute_series_stats(agg_series)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Buildings Selected", len(inspected_buildings))
    k2.metric("Total Use", f"{stats['total']:,.0f}")
    k3.metric("Peak (Highest Hour)", f"{stats['peak']:,.1f}")
    k4.metric("Average per Hour", f"{stats['mean']:,.1f}")
    k5.metric("Load Factor", f"{stats['load_factor']:.1f}%", help="Average use divided by peak use. A high value means steady use; a low value means short, high peaks.")
    if len(inspected_buildings) > 1:
        st.caption("With more than one building selected, these numbers are for the average building.")

    st.divider()

    st.markdown("### Readings Over Time")

    freq_map = {
        "Hourly": None,
        "Daily total": "D",
        "Weekly total": "W",
        "Monthly total": "ME",
    }
    target_freq = freq_map[resample_freq]

    if use_all_buildings:
        mean_hourly = subset.mean(axis=1)
        total_hourly = subset.sum(axis=1)
        agg_plot_series = mean_hourly.resample(target_freq).sum() if target_freq else mean_hourly
        total_plot_series = total_hourly.resample(target_freq).sum() if target_freq else total_hourly

        chart_df = agg_plot_series.to_frame(name="All Buildings (Average)")
        for extra_b in extra_buildings:
            chart_df[extra_b] = subset[extra_b].resample(target_freq).sum() if target_freq else subset[extra_b]
        chart_columns = list(chart_df.columns)
        export_df = pd.DataFrame(
            {
                "All Buildings (Average)": agg_plot_series,
                "All Buildings (Total)": total_plot_series,
            },
            index=chart_df.index,
        )
    else:
        chart_df = subset.resample(target_freq).sum() if target_freq else subset
        chart_columns = inspected_buildings
        export_df = chart_df

    st.plotly_chart(
        timeseries_line(
            chart_df,
            columns=chart_columns,
            title=f"{selected_meter.capitalize()} Readings ({resample_freq}) — {selected_site}",
            y_label=f"{selected_meter.capitalize()} Reading",
        )
    )

    st.divider()

    st.markdown("### Daily and Weekly Patterns")
    st.caption("Average reading for each hour of the day, in the local time of each site.")

    col_diurnal, col_weekday = st.columns(2)

    with col_diurnal:
        profile_data = compute_diurnal_profile(subset, inspected_buildings)
        st.plotly_chart(
            diurnal_profile_chart(
                profile_data,
                title=f"Average Day: {selected_meter.capitalize()} Use by Hour",
            )
        )

    with col_weekday:
        s_weekday, s_weekend = compute_weekday_weekend_profile(subset, inspected_buildings)
        st.plotly_chart(
            weekday_vs_weekend_chart(
                s_weekday,
                s_weekend,
                title=f"Weekday vs Weekend: {selected_meter.capitalize()} Use by Hour",
            )
        )

    st.divider()

    st.markdown("### Use by Hour and Day of the Week")
    st.caption("Darker squares mean higher average use at that hour on that day.")
    heatmap_matrix = compute_heatmap_matrix(subset, inspected_buildings)
    st.plotly_chart(
        hour_dow_heatmap(
            heatmap_matrix,
            title=f"Average {selected_meter.capitalize()} Use by Hour and Day of the Week — {selected_site}",
        )
    )

    st.divider()

    with st.expander("View and download the data"):
        st.dataframe(export_df.tail(100))
        csv_bytes = export_df.to_csv().encode("utf-8")
        st.download_button(
            label="Download as CSV",
            data=csv_bytes,
            file_name=f"{selected_site.lower().replace(' ', '_')}_{selected_meter}_export.csv",
            mime="text/csv",
        )


def page_weather_climate():
    """Page: Weather and Climate."""
    render_page_header(
        title="Weather and Climate",
        subtitle="Hourly weather readings for the 19 sites, and how outdoor temperature relates to energy use.",
    )

    weather = load_weather()
    meta = load_metadata()
    sites = get_sites(meta)

    WEATHER_VARS = [
        "airTemperature",
        "dewTemperature",
        "windSpeed",
        "windDirection",
        "seaLvlPressure",
        "precipDepth1HR",
        "cloudCoverage",
    ]

    selected_site = st.sidebar.selectbox("Site:", ["All Sites"] + sites, index=0)
    if selected_site == "All Sites":
        site_weather = weather.sort_values("timestamp")
    else:
        site_weather = weather[weather["site_id"] == selected_site].sort_values("timestamp")

    if site_weather.empty:
        scope_msg = "all sites" if selected_site == "All Sites" else f"site **{selected_site}**"
        st.warning(f"No weather observations recorded for {scope_msg}.")
        st.stop()

    w_kpis = compute_weather_kpis(site_weather)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Hourly Readings", f"{w_kpis['records']:,}")
    k2.metric("Average Temperature", f"{w_kpis['mean_temp']:.1f} °C")
    k3.metric("Lowest to Highest", f"{w_kpis['min_temp']:.1f} to {w_kpis['max_temp']:.1f} °C")
    k4.metric("Average Wind Speed", f"{w_kpis['mean_wind']:.1f} m/s")
    k5.metric(
        "Total Rainfall",
        f"{w_kpis['total_precip']:,.0f}",
        help=(
            "Sum of the hourly rainfall readings. The values look like tenths of a millimetre rather than "
            "millimetres, so use this to compare sites rather than as an exact amount. "
            "Some sites (mostly in Europe) have no rainfall recorded."
        ),
    )

    st.divider()

    st.markdown("### Weather Over Time")

    col_var1, _ = st.columns([1, 2])
    with col_var1:
        var_labels = {
            "airTemperature": "Air Temperature (°C)",
            "dewTemperature": "Dew Point (°C)",
            "windSpeed": "Wind Speed (m/s)",
            "windDirection": "Wind Direction (degrees)",
            "seaLvlPressure": "Sea Level Pressure (hPa)",
            "precipDepth1HR": "Rainfall per Hour",
            "cloudCoverage": "Cloud Cover (oktas, eighths of the sky)",
        }
        chosen_var = st.selectbox(
            "Weather measurement:",
            options=WEATHER_VARS,
            index=0,
            format_func=lambda x: var_labels.get(x, x),
        )

    st.plotly_chart(
        weather_timeseries_line(
            site_weather,
            var_col=chosen_var,
            site=selected_site,
            var_label=var_labels.get(chosen_var, chosen_var),
        )
    )

    st.divider()

    st.markdown("### Temperature Patterns and Links Between Measurements")
    st.caption(
        "Left: average temperature for each month and hour of the day. "
        "Right: correlation runs from -1 to 1. Close to 1 means two measurements rise together, "
        "close to -1 means one rises as the other falls, and close to 0 means there is no clear straight-line link."
    )

    col_heat, col_corr = st.columns(2)

    with col_heat:
        sw_copy = site_weather.copy()
        sw_copy["hour"] = sw_copy["timestamp"].dt.hour
        sw_copy["month"] = sw_copy["timestamp"].dt.month_name()
        pivot_w = sw_copy.groupby(["month", "hour"])["airTemperature"].mean().reset_index()
        p_table = pivot_w.pivot(index="month", columns="hour", values="airTemperature")
        month_order = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        p_table = p_table.reindex([m for m in month_order if m in p_table.index])
        st.plotly_chart(weather_month_hour_heatmap(p_table, selected_site))

    with col_corr:
        st.plotly_chart(weather_correlation_heatmap(site_weather, selected_site))

    st.divider()

    st.markdown("### Energy Use vs Outdoor Temperature")
    st.caption(
        "Each point is one day. If use goes up on hot days, the meter is likely affected by cooling; "
        "if it goes up on cold days, by heating. Days when meters were not recording yet (showing 0) "
        "can appear as a separate line of points along the bottom."
    )

    col_meter_sel, _ = st.columns([1, 2])
    with col_meter_sel:
        energy_meter_choice = st.selectbox(
            "Meter type:",
            options=METER_TYPES,
            index=0,
            format_func=lambda x: x.capitalize(),
        )

    with st.spinner("Matching daily use with daily temperature..."):
        try:
            df_target_meter = load_meter(energy_meter_choice)
            site_meter_cols = get_meter_columns_for_site(df_target_meter, selected_site)
            aligned_df = align_energy_and_weather(df_target_meter, site_meter_cols, site_weather)

            if not aligned_df.empty:
                st.plotly_chart(
                    energy_vs_temperature_scatter(
                        aligned_df,
                        meter_name=energy_meter_choice,
                        site=selected_site,
                    )
                )
            else:
                scope_msg = "all sites" if selected_site == "All Sites" else f"site {selected_site}"
                st.info(f"Not enough days with both {energy_meter_choice} readings and weather data for {scope_msg}.")
        except Exception as e:
            st.warning(f"Could not compare {energy_meter_choice} with the weather: {e}")


def page_building_profiles():
    """Page: Building Profiles."""
    render_page_header(
        title="Building Profiles",
        subtitle="Details for one building or a group of buildings: size, age, ratings, meter readings, and how they compare with similar buildings.",
    )

    meta = load_metadata()
    all_sites = get_sites(meta)
    all_usages = get_usage_types(meta)

    st.sidebar.markdown("### Find a Building")
    filter_site = st.sidebar.selectbox("Site:", ["All Sites"] + all_sites, index=0)
    filter_usage = st.sidebar.selectbox("Building type:", ["All Usages"] + all_usages, index=0, format_func=lambda x: "All Types" if x == "All Usages" else x)

    filtered_meta = meta.copy()
    if filter_site != "All Sites":
        filtered_meta = filtered_meta[filtered_meta["site_id"] == filter_site]
    if filter_usage != "All Usages":
        filtered_meta = filtered_meta[filtered_meta["primaryspaceusage"] == filter_usage]

    available_building_ids = sorted(filtered_meta["building_id"].dropna().unique().tolist())
    if not available_building_ids:
        st.warning("No buildings match the selected site and building type.")
        st.stop()

    selected_building = st.sidebar.selectbox(
        "Building:",
        options=["All Buildings"] + available_building_ids,
        index=0,
    )

    is_all_buildings = selected_building == "All Buildings"

    if is_all_buildings:
        usage_label = "All Types" if filter_usage == "All Usages" else filter_usage
        st.subheader(f"All Matching Buildings ({len(filtered_meta):,} buildings)")
        st.caption(f"Site: **{filter_site}** | Building type: **{usage_label}**")

        col_spec, col_energy = st.columns(2)

        with col_spec:
            st.markdown("#### Building Details")
            c1, c2 = st.columns(2)
            site_summary = filter_site if filter_site != "All Sites" else f"{filtered_meta['site_id'].nunique()} sites"
            usage_summary = (
                filter_usage
                if filter_usage != "All Usages"
                else f"{filtered_meta['primaryspaceusage'].nunique()} types"
            )
            total_sqm = filtered_meta["sqm"].sum() if "sqm" in filtered_meta.columns else 0.0
            median_year = (
                f"{filtered_meta['yearbuilt'].median():.0f}"
                if "yearbuilt" in filtered_meta.columns and filtered_meta["yearbuilt"].notna().any()
                else "N/A"
            )
            median_floors = (
                f"{filtered_meta['numberoffloors'].median():.1f}"
                if "numberoffloors" in filtered_meta.columns and filtered_meta["numberoffloors"].notna().any()
                else "N/A"
            )
            total_occ = (
                f"{filtered_meta['occupants'].sum():,.0f}"
                if "occupants" in filtered_meta.columns and filtered_meta["occupants"].notna().any()
                else "N/A"
            )
            tz_vals = filtered_meta["timezone"].dropna().unique() if "timezone" in filtered_meta.columns else []
            tz_summary = tz_vals[0] if len(tz_vals) == 1 else f"{len(tz_vals)} timezones"

            c1.markdown(f"**Site:** {site_summary}")
            c1.markdown(f"**Building Type:** {usage_summary}")
            c1.markdown(f"**Total Buildings:** {len(filtered_meta):,}")
            c1.markdown(f"**Total Floor Area (m²):** {total_sqm:,.1f}")

            c2.markdown(f"**Median Year Built:** {median_year}")
            c2.markdown(f"**Median Number of Floors:** {median_floors}")
            c2.markdown(f"**Total Occupants:** {total_occ}")
            c2.markdown(f"**Time Zone:** {tz_summary}")

        with col_energy:
            st.markdown("#### Energy and Efficiency Ratings")
            e1, e2 = st.columns(2)
            es_vals = filtered_meta["energystarscore"].dropna() if "energystarscore" in filtered_meta.columns else pd.Series(dtype=float)
            site_eui_vals = filtered_meta["site_eui"].dropna() if "site_eui" in filtered_meta.columns else pd.Series(dtype=float)
            rated_count = int(filtered_meta["rating"].notna().sum()) if "rating" in filtered_meta.columns else 0
            leed_count = int(filtered_meta["leed_level"].notna().sum()) if "leed_level" in filtered_meta.columns else 0

            e1.metric("Average ENERGY STAR Score", f"{es_vals.mean():.1f}" if not es_vals.empty else "Unrated", help="ENERGY STAR score from 1 to 100. Higher means more efficient than similar buildings.")
            e1.metric("Buildings with a Rating", f"{rated_count:,}")
            e2.metric("Average Site EUI", f"{site_eui_vals.mean():.1f}" if not site_eui_vals.empty else "N/A", help="Energy use intensity: energy used per square foot of floor area per year (kBtu/sqft/yr). Lower means more efficient.")
            e2.metric("LEED Certified", f"{leed_count:,}", help="LEED is a certification for environmentally friendly buildings.")

        st.divider()

        st.markdown("### Meter Readings (2016–2017)")
        active_meters = [
            m
            for m in METER_TYPES
            if m in filtered_meta.columns
            and filtered_meta[m].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "1.0"]).any()
        ]

        if active_meters:
            chosen_meter = st.radio(
                "Meter type:",
                options=active_meters,
                format_func=lambda x: x.capitalize(),
                horizontal=True,
            )
            try:
                with st.spinner(f"Loading {chosen_meter.capitalize()} readings for {len(available_building_ids):,} buildings..."):
                    df_meter_sub = load_meter_buildings(chosen_meter, tuple(available_building_ids))
                if not df_meter_sub.empty:
                    mean_series = df_meter_sub.mean(axis=1)
                    stats = compute_series_stats(mean_series)

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Buildings with Meter", f"{df_meter_sub.shape[1]:,}")
                    m2.metric("Peak (Highest Hour)", f"{stats['peak']:,.1f}")
                    m3.metric("Average per Hour", f"{stats['mean']:,.1f}")
                    m4.metric("Load Factor", f"{stats['load_factor']:.1f}%", help="Average use divided by peak use. A high value means steady use; a low value means short, high peaks.")
                    m5.metric("Missing Readings", f"{stats['missing_pct']:.1f}%")
                    st.caption("These numbers are for the average building in the group.")

                    st.plotly_chart(
                        timeseries_line(
                            mean_series.to_frame(name="Average Building"),
                            columns=["Average Building"],
                            title=f"Average Hourly {chosen_meter.capitalize()} Use per Building — All Matching Buildings ({df_meter_sub.shape[1]:,})",
                            y_label=f"{chosen_meter.capitalize()} Reading",
                        )
                    )
                else:
                    st.info(f"None of these buildings appear in the {chosen_meter} data.")
            except Exception as e:
                st.error(f"Error loading {chosen_meter}: {e}")
        else:
            st.info("No meter readings found for these buildings.")

        st.divider()

        st.markdown("### Size and Efficiency of the Group")
        peers = filtered_meta.dropna(subset=["sqm"])
        st.caption(f"Based on **{len(peers):,}** buildings ({filter_site} | {usage_label}).")

        col_bench1, col_bench2 = st.columns(2)
        with col_bench1:
            st.plotly_chart(
                peer_benchmark_histogram(
                    peers,
                    col="sqm",
                    building_val=None,
                    building_id="All Buildings",
                    usage=filter_usage,
                    title=f"Floor Area ({filter_site} | {usage_label})",
                    x_label="Floor Area (m²)",
                    color_hex="#8da0cb",
                )
            )

        with col_bench2:
            peers_eui = peers.dropna(subset=["eui"]) if "eui" in peers.columns else pd.DataFrame()
            if not peers_eui.empty:
                st.plotly_chart(
                    peer_benchmark_histogram(
                        peers_eui,
                        col="eui",
                        building_val=None,
                        building_id="All Buildings",
                        usage=filter_usage,
                        title=f"Energy Use Intensity (EUI) ({filter_site} | {usage_label})",
                        x_label="EUI (kBtu/sqft/yr)",
                        color_hex="#fc8d62",
                    )
                )
            else:
                st.info("Not enough buildings in this group have an EUI value to compare.")
    else:
        b_info = get_building_info(meta, selected_building)

        st.subheader(f"Building: {selected_building}")

        col_spec, col_energy = st.columns(2)

        with col_spec:
            st.markdown("#### Building Details")
            c1, c2 = st.columns(2)
            c1.markdown(f"**Site:** {b_info.get('site_id', 'N/A')}")
            c1.markdown(f"**Building Type:** {b_info.get('primaryspaceusage', 'N/A')}")
            c1.markdown(f"**Sub-type:** {b_info.get('sub_primaryspaceusage', 'N/A')}")
            c1.markdown(f"**Floor Area (m²):** {b_info.get('sqm', 0):,.1f}")

            c2.markdown(f"**Year Built:** {b_info.get('yearbuilt', 'N/A')}")
            c2.markdown(f"**Number of Floors:** {b_info.get('numberoffloors', 'N/A')}")
            c2.markdown(f"**Occupants:** {b_info.get('occupants', 'N/A')}")
            c2.markdown(f"**Time Zone:** {b_info.get('timezone', 'N/A')}")

        with col_energy:
            st.markdown("#### Energy and Efficiency Ratings")
            e1, e2 = st.columns(2)
            es_score = b_info.get("energystarscore")
            site_eui = b_info.get("site_eui")
            leed = b_info.get("leed_level")

            e1.metric("ENERGY STAR Score", f"{es_score}" if pd.notna(es_score) else "Unrated", help="ENERGY STAR score from 1 to 100. Higher means more efficient than similar buildings.")
            rating = b_info.get("rating")
            e1.metric("Energy Rating", f"{rating}" if pd.notna(rating) else "Unrated")
            e2.metric("Site EUI", f"{site_eui:.1f}" if pd.notna(site_eui) and isinstance(site_eui, (int, float)) else "N/A", help="Energy use intensity: energy used per square foot of floor area per year (kBtu/sqft/yr). Lower means more efficient.")
            e2.metric("LEED Certification", f"{leed}" if pd.notna(leed) and str(leed) != "nan" else "None", help="LEED is a certification for environmentally friendly buildings.")

        st.divider()

        st.markdown("### Meter Readings (2016–2017)")

        active_meters = get_active_meters_for_building(meta, selected_building)

        if active_meters:
            meter_tabs = st.tabs([m.capitalize() for m in active_meters])
            for tab, meter_name in zip(meter_tabs, active_meters):
                with tab:
                    try:
                        b_series = load_meter_series(meter_name, selected_building)
                        if b_series is not None and not b_series.empty:
                            stats = compute_series_stats(b_series)

                            m1, m2, m3, m4, m5 = st.columns(5)
                            m1.metric("Total Reading", f"{stats['total']:,.0f}")
                            m2.metric("Peak (Highest Hour)", f"{stats['peak']:,.1f}")
                            m3.metric("Average per Hour", f"{stats['mean']:,.1f}")
                            m4.metric("Load Factor", f"{stats['load_factor']:.1f}%", help="Average use divided by peak use. A high value means steady use; a low value means short, high peaks.")
                            m5.metric("Missing Readings", f"{stats['missing_pct']:.1f}%")

                            st.plotly_chart(
                                timeseries_line(
                                    b_series.to_frame(),
                                    columns=[selected_building],
                                    title=f"Hourly {meter_name.capitalize()} Readings — {selected_building}",
                                    y_label=f"{meter_name.capitalize()} Reading",
                                )
                            )
                        else:
                            st.info(f"This building does not appear in the {meter_name} data.")
                    except Exception as e:
                        st.error(f"Error loading {meter_name}: {e}")
        else:
            st.info("No meter readings found for this building.")

        st.divider()

        st.markdown("### Comparison with Similar Buildings")
        curr_usage = b_info.get("primaryspaceusage")

        if pd.notna(curr_usage) and str(curr_usage).strip():
            peers = meta[meta["primaryspaceusage"] == curr_usage].dropna(subset=["sqm"])
            st.caption(f"Compared with all **{len(peers):,}** buildings of type **{curr_usage}**. The red dashed line shows this building.")

            col_bench1, col_bench2 = st.columns(2)
            with col_bench1:
                st.plotly_chart(
                    peer_benchmark_histogram(
                        peers,
                        col="sqm",
                        building_val=b_info.get("sqm"),
                        building_id=selected_building,
                        usage=curr_usage,
                        title=f"Floor Area Compared with Other {curr_usage} Buildings",
                        x_label="Floor Area (m²)",
                        color_hex="#8da0cb",
                    )
                )

            with col_bench2:
                peers_eui = peers.dropna(subset=["eui"])
                if not peers_eui.empty:
                    st.plotly_chart(
                        peer_benchmark_histogram(
                            peers_eui,
                            col="eui",
                            building_val=b_info.get("eui") if isinstance(b_info.get("eui"), (int, float)) else None,
                            building_id=selected_building,
                            usage=curr_usage,
                            title=f"EUI Compared with Other {curr_usage} Buildings",
                            x_label="EUI (kBtu/sqft/yr)",
                            color_hex="#fc8d62",
                        )
                    )
                else:
                    st.info("Not enough similar buildings have an EUI value to compare.")


def page_data_audit():
    """Page: Data Quality and Cleaning."""
    render_page_header(
        title="Data Quality and Cleaning",
        subtitle="What was wrong with the raw data, what the cleaning changed, and what each metadata column contains.",
    )

    meta_clean = load_metadata(cleaned=True)
    meta_raw = load_metadata(cleaned=False)
    report = load_cleaning_report()
    if not report:
        st.warning("No cleaning report found. Run `python streamlit/app_cleaning.py` to create it.")
        st.stop()

    dead_meters = report.get("dead_meters", {})
    total_dead = sum(len(buildings) for buildings in dead_meters.values())
    meter_types_with_dead = sum(1 for buildings in dead_meters.values() if buildings)

    st.markdown("### Cleaning at a Glance")

    c1, c2, c3, c4 = st.columns(4)
    raw_meta_cols = len(meta_raw.columns)
    clean_meta_cols = len(meta_clean.columns)
    cols_pruned = raw_meta_cols - clean_meta_cols

    c1.metric("Metadata Columns", f"{clean_meta_cols}", f"-{cols_pruned} unneeded columns" if cols_pruned > 0 else "0")
    c2.metric("Total Buildings", f"{len(meta_clean):,}")
    c3.metric("Sites", f"{meta_clean['site_id'].nunique()}")
    c4.metric(
        "Dead Meters Removed",
        f"{total_dead}",
        help=(
            "Meter columns where every reading was 0 or every reading was missing. "
            f"They came from {meter_types_with_dead} of the {len(METER_TYPES)} meter types."
        ),
    )

    st.divider()

    st.markdown("### Meter Data Before and After Cleaning")
    st.caption(
        "Short gaps of up to 6 hours were filled in. Longer gaps were left missing, "
        "so that the data does not contain long stretches of guessed readings."
    )

    audit_df = pd.DataFrame(report.get("meters", []))
    audit_df["meter"] = audit_df["meter"].map(METER_LABELS)
    audit_df = audit_df.rename(columns={
        "meter": "Meter Type",
        "raw_buildings": "Buildings Before",
        "clean_buildings": "Buildings After",
        "dead_removed": "Dead Meters Removed",
        "raw_missing": "Missing Before Cleaning",
        "clean_missing": "Missing After Cleaning",
        "gaps_filled": "Gaps Filled",
        "spikes_capped": "Spikes Capped",
    })
    st.dataframe(audit_df, hide_index=True)

    st.plotly_chart(missing_comparison_bar(audit_df))

    st.divider()

    st.markdown("### What Each Metadata Column Contains")

    schema_rows = []
    for c in meta_clean.columns:
        s = meta_clean[c]
        sample_val = str(s.dropna().iloc[0]) if s.notna().any() else "None"
        schema_rows.append({
            "Column": c,
            "Type": str(s.dtype),
            "Filled In": int(s.notna().sum()),
            "Missing": int(s.isna().sum()),
            "Missing %": f"{(s.isna().mean() * 100):.1f}%",
            "Different Values": int(s.nunique()),
            "Example": sample_val[:30],
        })

    schema_df = pd.DataFrame(schema_rows)
    st.dataframe(schema_df, hide_index=True)

    st.divider()

    st.markdown("### Dead Meters That Were Removed")
    st.caption(
        "These meter columns had no useful readings (every value was 0, or every value was missing), "
        "so they were removed to stop them pulling totals and averages down."
    )

    with st.expander("Show removed meters by meter type"):
        for meter in METER_TYPES:
            buildings = dead_meters.get(meter, [])
            if not buildings:
                continue
            label = "meter" if len(buildings) == 1 else "meters"
            st.markdown(f"**{METER_LABELS[meter]} ({len(buildings)} {label}):**")
            for item in buildings:
                st.markdown(f"- `{item['building']}` ({item['reason']})")

    check_notes = report.get("check_notes", [])
    if check_notes:
        st.markdown("#### Notes from the Final Checks")
        st.caption(
            "Some meters only had zeros and missing values in the raw data. They were not caught as dead, "
            "and became all zero once the short gaps were filled. They are still in the cleaned data."
        )
        for note in check_notes:
            st.markdown(f"- {note}")


PAGES = [
    st.Page(page_overview, title="General Overview", url_path="overview", default=True),
    st.Page(page_energy_analysis, title="Energy Use and Trends", url_path="energy"),
    st.Page(page_meter_explorer, title="Meter Readings Over Time", url_path="meters"),
    st.Page(page_weather_climate, title="Weather and Climate", url_path="weather"),
    st.Page(page_building_profiles, title="Building Profiles", url_path="buildings"),
    st.Page(page_data_audit, title="Data Quality and Cleaning", url_path="data-quality"),
]

st.navigation(PAGES).run()
