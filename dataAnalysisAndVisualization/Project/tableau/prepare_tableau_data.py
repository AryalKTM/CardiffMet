"""Aggregate the cleaned hourly BDG2 data into compact, Tableau-friendly CSVs.

The clean meter files are wide (one column per building, 17,544 hourly rows),
~370 MB in total. Tableau works best with long, pre-aggregated tables, so this
script produces four small tables in ``tableau/data``:

* buildings.csv      one row per building (metadata + electricity intensity)
* building_meters.csv one row per building x meter (coverage, completeness,
                      annualised consumption, intensity)
* site_daily.csv     one row per site x meter x day (avg hourly reading per
                      building, seasonal index, daily weather)
* load_profile.csv   one row per meter x space usage x weekday x hour
                      (building-normalised load index)

Run from the project root:  python tableau/prepare_tableau_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = Path(__file__).resolve().parent / "data"

METERS = {
    "electricity": "Electricity",
    "chilledwater": "Chilled water",
    "hotwater": "Hot water",
    "steam": "Steam",
    "gas": "Gas",
    "water": "Water",
    "irrigation": "Irrigation",
    "solar": "Solar",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_metadata() -> pd.DataFrame:
    meta = pd.read_csv(CLEAN / "metadata" / "metadata.csv")
    meta["primaryspaceusage"] = meta["primaryspaceusage"].fillna("Unknown")
    # Site "Wolf" is listed with timezone Europe/Dublin but lng=+6.26 (which is
    # in the North Sea / Germany border region). Dublin is at -6.26, so the
    # sign was dropped in the source metadata. Fix it for the map only.
    wolf = (meta["site_id"] == "Wolf") & (meta["lng"] > 0)
    meta.loc[wolf, "lng"] = -meta.loc[wolf, "lng"]
    return meta


def daily_weather() -> pd.DataFrame:
    w = pd.read_csv(
        CLEAN / "weather" / "weather.csv",
        usecols=["timestamp", "site_id", "airTemperature", "precipDepth1HR"],
        parse_dates=["timestamp"],
    )
    w["date"] = w["timestamp"].dt.normalize()
    return (
        w.groupby(["site_id", "date"])
        .agg(
            avg_temp_c=("airTemperature", "mean"),
            min_temp_c=("airTemperature", "min"),
            max_temp_c=("airTemperature", "max"),
            precip_mm=("precipDepth1HR", lambda s: s.clip(lower=0).sum(min_count=1)),
        )
        .reset_index()
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    usage = meta.set_index("building_id")["primaryspaceusage"]
    site = meta.set_index("building_id")["site_id"]
    sqm = meta.set_index("building_id")["sqm"]

    building_meter_rows: list[pd.DataFrame] = []
    site_daily_rows: list[pd.DataFrame] = []
    profile_rows: list[pd.DataFrame] = []

    for key, label in METERS.items():
        print(f"processing {key} ...", flush=True)
        df = pd.read_csv(CLEAN / "meters" / f"{key}.csv", index_col="timestamp", parse_dates=["timestamp"])
        df = df.astype(np.float32)
        cols = [c for c in df.columns if c in site.index]
        df = df[cols]

        # ---- building x meter summary --------------------------------------
        mean_hourly = df.mean()
        bm = pd.DataFrame(
            {
                "building_id": cols,
                "meter": label,
                "completeness": df.notna().mean().values,
                "avg_hourly_reading": mean_hourly.values,
                "annual_consumption": (mean_hourly * 8760).values,
            }
        )
        bm["site_id"] = bm["building_id"].map(site)
        bm["primaryspaceusage"] = bm["building_id"].map(usage)
        bm["sqm"] = bm["building_id"].map(sqm)
        bm["intensity_per_sqm"] = bm["annual_consumption"] / bm["sqm"]
        building_meter_rows.append(bm)

        # ---- site x day ------------------------------------------------------
        daily = df.resample("D").mean()  # avg hourly reading per building-day
        long = daily.stack().rename("avg_hourly").reset_index()
        long.columns = ["date", "building_id", "avg_hourly"]
        long["site_id"] = long["building_id"].map(site)
        sd = (
            long.groupby(["site_id", "date"])
            .agg(avg_hourly_per_building=("avg_hourly", "mean"), buildings_reporting=("building_id", "nunique"))
            .reset_index()
        )
        sd["meter"] = label
        site_mean = sd.groupby("site_id")["avg_hourly_per_building"].transform("mean")
        sd["seasonal_index"] = np.where(site_mean > 0, sd["avg_hourly_per_building"] / site_mean, np.nan)
        site_daily_rows.append(sd)

        # ---- weekday x hour load profile (building normalised) --------------
        bmean = df.mean()
        valid = bmean[bmean > 0].index
        norm = df[valid] / bmean[valid]
        prof = norm.groupby([norm.index.day_of_week, norm.index.hour]).mean()
        prof.index.names = ["weekday_num", "hour"]
        pl = prof.stack().rename("load_index").reset_index()
        pl.columns = ["weekday_num", "hour", "building_id", "load_index"]
        pl["primaryspaceusage"] = pl["building_id"].map(usage)
        agg = (
            pl.groupby(["primaryspaceusage", "weekday_num", "hour"])
            .agg(load_index=("load_index", "mean"), n_buildings=("building_id", "nunique"))
            .reset_index()
        )
        agg["meter"] = label
        profile_rows.append(agg)

    # ---------------------------------------------------------------- outputs
    building_meters = pd.concat(building_meter_rows, ignore_index=True)
    building_meters.to_csv(OUT / "building_meters.csv", index=False, float_format="%.6g")

    elec = building_meters[building_meters["meter"] == "Electricity"].set_index("building_id")
    buildings = meta[
        ["building_id", "site_id", "primaryspaceusage", "sub_primaryspaceusage", "sqm", "lat", "lng",
         "timezone", "yearbuilt", "numberoffloors"]
    ].copy()
    buildings["n_meters"] = buildings["building_id"].map(building_meters.groupby("building_id").size()).fillna(0).astype(int)
    buildings["elec_annual_kwh"] = buildings["building_id"].map(elec["annual_consumption"])
    buildings["elec_completeness"] = buildings["building_id"].map(elec["completeness"])
    eui = buildings["elec_annual_kwh"] / buildings["sqm"]
    # Intensity is only meaningful with a real floor area and reasonable coverage.
    ok = (buildings["sqm"] >= 100) & (buildings["elec_completeness"] >= 0.5) & (eui > 0)
    buildings["elec_eui"] = eui.where(ok)
    buildings["elec_eui_rank"] = buildings["elec_eui"].rank(ascending=False, method="first")
    # Helper dimensions so Tableau only needs simple categorical filters.
    buildings["elec_top15"] = np.where(buildings["elec_eui_rank"] <= 15, "Yes", "No")
    buildings["eui_band"] = np.select(
        [buildings["elec_eui"].isna(), buildings["elec_eui"] > 1000],
        ["No valid intensity", "Outlier (>1,000)"],
        default="Typical (<=1,000)",
    )
    group_sizes = buildings.loc[buildings["elec_eui"].notna(), "primaryspaceusage"].value_counts()
    big_groups = group_sizes[group_sizes >= 20].index
    buildings["usage_group"] = np.where(
        buildings["primaryspaceusage"].isin(big_groups), buildings["primaryspaceusage"], "Smaller categories (<20 bldgs)"
    )
    buildings.to_csv(OUT / "buildings.csv", index=False, float_format="%.6g")

    weather = daily_weather()
    site_daily = pd.concat(site_daily_rows, ignore_index=True).merge(weather, on=["site_id", "date"], how="left")
    site_daily["temp_bin_c"] = np.floor(site_daily["avg_temp_c"] / 2) * 2  # 2 degC bins
    site_daily["date"] = site_daily["date"].dt.strftime("%Y-%m-%d")
    site_daily = site_daily[
        ["date", "site_id", "meter", "avg_hourly_per_building", "buildings_reporting", "seasonal_index",
         "avg_temp_c", "min_temp_c", "max_temp_c", "precip_mm", "temp_bin_c"]
    ]
    site_daily.to_csv(OUT / "site_daily.csv", index=False, float_format="%.6g")

    profile = pd.concat(profile_rows, ignore_index=True)
    profile["weekday"] = profile["weekday_num"].map(dict(enumerate(WEEKDAYS)))
    profile["weekday_num"] += 1
    profile["is_weekend"] = np.where(profile["weekday_num"] >= 6, "Weekend", "Weekday")
    profile["load_index_x_n"] = profile["load_index"] * profile["n_buildings"]
    profile = profile[
        ["meter", "primaryspaceusage", "weekday_num", "weekday", "is_weekend", "hour", "load_index",
         "n_buildings", "load_index_x_n"]
    ]
    profile.to_csv(OUT / "load_profile.csv", index=False, float_format="%.6g")

    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.name}: {sum(1 for _ in open(f)) - 1} rows, {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
