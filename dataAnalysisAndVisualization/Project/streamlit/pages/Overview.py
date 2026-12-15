import pandas as pd
import streamlit as st
from utils.charts import (
    distribution_histogram,
    site_map,
    space_usage_bar,
    utility_totals_bar,
)
from utils.data_loader import (
    METER_TYPES,
    load_all_meter_totals,
    load_metadata,
    load_meter,
    load_meter_building_counts,
)
from utils.metrics import compute_portfolio_kpis
from utils.ui import render_page_header

render_page_header(
    title="Overview",
    subtitle="A summary of all 1,636 buildings in the dataset across 19 sites: where they are, what they are used for, and how much each meter type recorded in 2016 and 2017.",
)

# Load metadata
meta = load_metadata()
kpis = compute_portfolio_kpis(meta)

# --- Section 1: Headline numbers ---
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

# --- Section 2: Map ---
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

# --- Section 3: Building types, size, age and height ---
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

# --- Section 4: Totals by meter type ---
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
            except Exception:  # noqa: BLE001
                col_count = 0
        table_rows.append({
            "Meter Type": m.capitalize(),
            "Buildings with Meter": col_count,
            "Total Reading": f"{meter_totals.get(m, 0):,.0f}",
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True)
