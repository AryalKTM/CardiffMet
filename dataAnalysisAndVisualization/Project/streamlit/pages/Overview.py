import pandas as pd
from utils.charts import (
    distribution_histogram,
    site_map,
    space_usage_bar,
    utility_totals_bar,
)
from utils.data_loader import (
    METER_TYPES,
    load_all_meter_totals,
    load_meter_building_counts,
    load_metadata,
    load_meter,
)
from utils.metrics import compute_portfolio_kpis
from utils.ui import render_page_header, render_sidebar_dataset_selector

import streamlit as st

# Sidebar data version toggle
cleaned = render_sidebar_dataset_selector()

render_page_header(
    title="Portfolio Overview",
    subtitle="Global summary and architectural distribution of the 1,636 buildings across 19 campus and municipal sites.",
)

# Load metadata
meta = load_metadata(cleaned=cleaned)
kpis = compute_portfolio_kpis(meta)

# --- Section 1: Portfolio KPIs ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Buildings", f"{kpis['total_buildings']:,}")
k2.metric("Campuses / Sites", f"{kpis['total_sites']}")
k3.metric("Gross Floor Area", f"{kpis['total_area_sqm'] / 1e6:.2f}M m²")
k4.metric("Monitored Utilities", f"{len(METER_TYPES)}")
k5.metric(
    "Median Year Built",
    f"{kpis['median_year']:.0f}" if pd.notna(kpis["median_year"]) else "N/A",
)

st.divider()

# --- Section 2: Geographic Portfolio Map ---
st.markdown("### Geographic Distribution")
col_map_opt, _ = st.columns([1, 2])
with col_map_opt:
    map_color_choice = st.radio(
        "Color Markers By:",
        options=["site_id", "primaryspaceusage"],
        format_func=lambda x: "Campus Site" if x == "site_id" else "Space Usage Category",
        horizontal=True,
    )

st.plotly_chart(site_map(meta, color_by=map_color_choice))

st.divider()

# --- Section 3: Portfolio Usage & Building Distribution ---
st.markdown("### Portfolio Composition and Architectural Characteristics")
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
                title="Gross Floor Area Distribution (m²)",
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
                title="Construction Era Distribution (Year Built)",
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
                title="Building Height Distribution (Floors)",
                nbins=20,
                color_idx=3,
                x_label="Number of Floors",
            )
        )

st.divider()

# --- Section 4: Total Energy Footprint Summary ---
st.markdown("### Global Utility Consumption Breakdown")

with st.spinner("Aggregating multi-utility totals across portfolio..."):
    meter_totals = load_all_meter_totals(cleaned=cleaned)

col_chart, col_table = st.columns([3, 2])

with col_chart:
    totals_df = (
        pd.DataFrame([{"Utility": k.capitalize(), "Total Consumption": v} for k, v in meter_totals.items()])
        .sort_values("Total Consumption", ascending=True)
    )
    st.plotly_chart(utility_totals_bar(totals_df))

with col_table:
    st.markdown("#### Utility Portfolio Summary")
    building_counts = load_meter_building_counts(cleaned=cleaned)
    table_rows = []
    for m in METER_TYPES:
        col_count = building_counts.get(m)
        if col_count is None:
            try:
                df_m = load_meter(m, nrows=5, cleaned=cleaned)
                col_count = len(df_m.columns)
            except Exception:  # noqa: BLE001
                col_count = 0
        table_rows.append({
            "Utility": m.capitalize(),
            "Buildings Equipped": col_count,
            "Total Recorded": f"{meter_totals.get(m, 0):,.0f}",
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True)
