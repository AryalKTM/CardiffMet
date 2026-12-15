from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT_DIR / "data" / "raw"
DEFAULT_CLEAN_DIR = ROOT_DIR / "data" / "clean"
DEFAULT_SUMMARY_FILE = Path(__file__).resolve().parent / "utils" / "precomputed_summary.json"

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

TEXT_NUMBER_COLUMNS = ["energystarscore", "eui", "site_eui", "source_eui"]
NUMBER_COLUMNS = ["yearbuilt", "numberoffloors", "occupants", "sqm", "sqft", "lat", "lng"]

SMOOTH_WEATHER_COLUMNS = ["airTemperature", "dewTemperature", "seaLvlPressure", "windSpeed", "windDirection"]

ALL_HOURS = pd.date_range("2016-01-01 00:00:00", "2017-12-31 23:00:00", freq="h")

WEATHER_GAP_LIMIT_HOURS = 24
METER_GAP_LIMIT_HOURS = 6
OUTLIER_IQR_MULTIPLIER = 3


def clean_metadata(meta_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean the building metadata. Returns the cleaned table and the columns removed."""
    meta = meta_raw.copy()

    cols_to_drop = [
        col for col in meta.columns
        if col.startswith("Unnamed") or col.strip() == "" or col == "building_id.1"
    ]
    meta = meta.drop(columns=cols_to_drop)
    meta = meta.loc[:, ~meta.columns.duplicated(keep="first")]

    for col in meta.select_dtypes(exclude="number").columns:
        meta[col] = meta[col].astype(str).str.strip()
        meta[col] = meta[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})

    for col in TEXT_NUMBER_COLUMNS:
        if col in meta.columns:
            meta[col] = meta[col].astype(str).str.replace(",", "", regex=False).replace("-", np.nan)
            meta[col] = pd.to_numeric(meta[col], errors="coerce")

    for col in NUMBER_COLUMNS:
        if col in meta.columns:
            meta[col] = pd.to_numeric(meta[col], errors="coerce")

    for meter in METER_TYPES:
        if meter in meta.columns:
            meta[meter] = meta[meter].fillna("No")
            meta[meter] = meta[meter].apply(lambda x: "Yes" if str(x).strip().lower() == "yes" else "No")

    return meta, cols_to_drop


def mark_removed_meters(meta: pd.DataFrame, dead_meters: dict[str, list[str]]) -> pd.DataFrame:
    """Set a meter to 'No' for buildings whose meter column was removed as dead."""
    meta = meta.copy()
    for meter, buildings in dead_meters.items():
        if buildings and meter in meta.columns:
            meta.loc[meta["building_id"].isin(buildings), meter] = "No"
    return meta


def clean_weather(weather_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the weather data so every site has a row for every hour."""
    weather = weather_raw.copy()

    weather["precipDepth1HR"] = weather["precipDepth1HR"].clip(lower=0.0)
    weather["precipDepth6HR"] = weather["precipDepth6HR"].clip(lower=0.0)

    cleaned_sites = []
    for site, site_df in weather.groupby("site_id"):
        site_df = site_df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        site_df = site_df.set_index("timestamp").reindex(ALL_HOURS)
        site_df["site_id"] = site

        site_df[SMOOTH_WEATHER_COLUMNS] = site_df[SMOOTH_WEATHER_COLUMNS].interpolate(
            method="linear", limit=WEATHER_GAP_LIMIT_HOURS
        )
        site_df[SMOOTH_WEATHER_COLUMNS] = site_df[SMOOTH_WEATHER_COLUMNS].bfill().ffill()

        site_df["precipDepth1HR"] = site_df["precipDepth1HR"].fillna(0.0)
        site_df["precipDepth6HR"] = site_df["precipDepth6HR"].fillna(0.0)

        site_df["cloudCoverage"] = site_df["cloudCoverage"].ffill(limit=6)

        cleaned_sites.append(site_df.reset_index().rename(columns={"index": "timestamp"}))

    weather_clean = pd.concat(cleaned_sites, ignore_index=True)
    return weather_clean.sort_values(["site_id", "timestamp"])


def find_dead_columns(df: pd.DataFrame) -> dict[str, str]:
    """Find meter columns with no useful readings. Returns {building: reason}."""
    dead = {}
    for col in df.columns:
        if (df[col] == 0).all():
            dead[col] = "all zero"
        elif df[col].isna().all():
            dead[col] = "all missing"
    return dict(sorted(dead.items()))


def clean_meter(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Clean one meter file.

    Returns the cleaned table, the dead columns that were removed ({building: reason})
    and the number of readings that were capped.
    """
    dead = find_dead_columns(df_raw)
    df = df_raw.drop(columns=list(dead))

    df = df.clip(lower=0.0)

    df = df.ffill(limit=METER_GAP_LIMIT_HOURS)
    df = df.interpolate(method="linear", limit=METER_GAP_LIMIT_HOURS)

    capped = 0
    for col in df.columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        upper = q3 + OUTLIER_IQR_MULTIPLIER * iqr
        if iqr > 0 and upper > 0:
            capped += int((df[col] > upper).sum())
            df[col] = df[col].clip(upper=upper)

    return df, dead, capped


def read_meter(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")


def check_cleaned_data(clean_dir: Path) -> list[str]:
    """Check the cleaned files and return a list of problems found (empty if none)."""
    problems = []

    meta = pd.read_csv(clean_dir / "metadata" / "metadata.csv")
    if meta["building_id"].duplicated().any():
        problems.append("metadata: duplicate building ids")
    if any(col.startswith("Unnamed") for col in meta.columns):
        problems.append("metadata: 'Unnamed' columns left")

    weather = pd.read_csv(clean_dir / "weather" / "weather.csv")
    expected_rows = weather["site_id"].nunique() * len(ALL_HOURS)
    if len(weather) != expected_rows:
        problems.append(f"weather: {len(weather)} rows, expected {expected_rows}")
    if weather["airTemperature"].isna().any():
        problems.append("weather: missing air temperature")
    if (weather[["precipDepth1HR", "precipDepth6HR"]] < 0).any().any():
        problems.append("weather: negative rainfall")

    for meter in METER_TYPES:
        df = read_meter(clean_dir / "meters" / f"{meter}.csv")
        if (df < 0).any().any():
            problems.append(f"{meter}: negative readings")
        all_missing = [col for col in df.columns if df[col].isna().all()]
        if all_missing:
            problems.append(f"{meter}: all-missing columns {all_missing}")
        all_zero = [col for col in df.columns if (df[col] == 0).all()]
        if all_zero:
            problems.append(f"{meter}: all-zero columns after filling gaps {all_zero}")

    return problems


def to_builtin(value):
    """Turn numpy numbers into plain Python numbers so they can be saved as JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def run(raw_dir: Path, clean_dir: Path, summary_file: Path) -> None:
    for folder in ["metadata", "weather", "meters"]:
        (clean_dir / folder).mkdir(parents=True, exist_ok=True)

    meta_raw = pd.read_csv(raw_dir / "metadata" / "metadata.csv")
    meta_clean, dropped_columns = clean_metadata(meta_raw)
    print(f"Metadata: {meta_raw.shape} -> {meta_clean.shape}, removed columns {dropped_columns}")

    weather_raw = pd.read_csv(raw_dir / "weather" / "weather.csv", parse_dates=["timestamp"])
    weather_clean = clean_weather(weather_raw)
    weather_clean.to_csv(clean_dir / "weather" / "weather.csv", index=False)
    print(f"Weather: {len(weather_raw):,} rows -> {len(weather_clean):,} rows")

    meter_report = []
    dead_meters = {}
    totals = {"raw": {}, "clean": {}}
    counts = {"raw": {}, "clean": {}}

    for meter in METER_TYPES:
        df_raw = read_meter(raw_dir / "meters" / f"{meter}.csv")
        df_clean, dead, capped = clean_meter(df_raw)
        df_clean.to_csv(clean_dir / "meters" / f"{meter}.csv")

        raw_missing = int(df_raw.isna().sum().sum())
        clean_missing = int(df_clean.isna().sum().sum())
        meter_report.append({
            "meter": meter,
            "raw_buildings": df_raw.shape[1],
            "clean_buildings": df_clean.shape[1],
            "dead_removed": len(dead),
            "raw_missing": raw_missing,
            "clean_missing": clean_missing,
            "gaps_filled": raw_missing - clean_missing,
            "spikes_capped": capped,
        })
        dead_meters[meter] = dead
        totals["raw"][meter] = float(df_raw.sum().sum())
        totals["clean"][meter] = float(df_clean.sum().sum())
        counts["raw"][meter] = df_raw.shape[1]
        counts["clean"][meter] = df_clean.shape[1]

        print(
            f"{meter:13s} buildings {df_raw.shape[1]:5d} -> {df_clean.shape[1]:5d} | "
            f"dead removed {len(dead):3d} | gaps filled {raw_missing - clean_missing:8,d} | "
            f"spikes capped {capped:8,d}"
        )

    meta_clean = mark_removed_meters(meta_clean, {m: list(d) for m, d in dead_meters.items()})
    meta_clean.to_csv(clean_dir / "metadata" / "metadata.csv", index=False)

    problems = check_cleaned_data(clean_dir)
    if problems:
        print("\nThings to look at in the cleaned data:")
        for problem in problems:
            print("  -", problem)
    else:
        print("\nAll checks passed.")

    summary = {
        key: {"totals": totals[key], "counts": counts[key]} for key in ["clean", "raw"]
    }
    summary["cleaning"] = {
        "metadata_columns_removed": dropped_columns,
        "meters": [{k: to_builtin(v) for k, v in row.items()} for row in meter_report],
        "dead_meters": {
            meter: [{"building": b, "reason": reason} for b, reason in dead.items()]
            for meter, dead in dead_meters.items()
        },
        "check_notes": problems,
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2))
    print(f"Summary saved to {summary_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the BDG2 data and build the dashboard summary.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--summary-file", type=Path, default=DEFAULT_SUMMARY_FILE)
    args = parser.parse_args()
    run(args.raw_dir, args.clean_dir, args.summary_file)


if __name__ == "__main__":
    main()
