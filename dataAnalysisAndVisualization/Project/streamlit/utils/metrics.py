from __future__ import annotations

import numpy as np
import pandas as pd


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