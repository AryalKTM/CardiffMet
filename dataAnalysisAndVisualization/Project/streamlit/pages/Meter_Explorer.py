import streamlit as st
import pandas as pd
from utils.data_loader import (
    load_metadata,
    load_site_meter,
    get_sites,
    get_meter_columns_for_site,
    METER_TYPES,
)
from utils.metrics import (
    compute_series_stats,
    compute_diurnal_profile,
    compute_weekday_weekend_profile,
    compute_heatmap_matrix,
)
from utils.charts import (
    timeseries_line,
    diurnal_profile_chart,
    weekday_vs_weekend_chart,
    hour_dow_heatmap,
)
from utils.ui import render_page_header, render_sidebar_dataset_selector

cleaned = render_sidebar_dataset_selector()

render_page_header(
    title="Meter Time-Series Explorer",
    subtitle="High-resolution exploration of hourly load profiles, diurnal curves, and weekly scheduling rhythms.",
)

meta = load_metadata(cleaned=cleaned)
sites = get_sites(meta)

# --- Sidebar Filters ---
st.sidebar.markdown("### Meter Filters")
selected_meter = st.sidebar.selectbox("Meter Utility:", METER_TYPES, index=0, format_func=lambda x: x.capitalize())
selected_site = st.sidebar.selectbox("Campus Site:", sites, index=0)

# Load site-specific meter data (lightweight column filtering)
with st.spinner(f"Loading {selected_meter.capitalize()} records for {selected_site}..."):
    df_full = load_site_meter(selected_meter, selected_site, cleaned=cleaned)

site_buildings = list(df_full.columns)
if not site_buildings:
    st.warning(f"No {selected_meter.capitalize()} meter records available for site **{selected_site}**.")
    st.stop()

st.sidebar.markdown(f"**{len(site_buildings)}** buildings available at this site.")

# Building multi-selector
default_selection = site_buildings[: min(3, len(site_buildings))]
selected_buildings = st.sidebar.multiselect(
    "Select Buildings to Inspect:",
    options=site_buildings,
    default=default_selection,
    max_selections=10,
)

if not selected_buildings:
    st.info("Please select at least one building from the sidebar to visualize.")
    st.stop()

# Date range picker
min_date = df_full.index.min().date()
max_date = df_full.index.max().date()
date_range = st.sidebar.date_input(
    "Timeline Window:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Resampling frequency
resample_freq = st.sidebar.selectbox(
    "Aggregation Granularity:",
    options=["Raw Hourly", "Daily Sum", "Weekly Sum", "Monthly Sum"],
    index=0,
)

# Filter by date range
if len(date_range) == 2:
    start_d, end_d = date_range
    df_slice = df_full.loc[str(start_d):str(end_d)]
else:
    df_slice = df_full

# --- Section 1: Operational KPIs Row ---
subset = df_slice[selected_buildings]
agg_series = subset.mean(axis=1) if len(selected_buildings) > 1 else subset[selected_buildings[0]]
stats = compute_series_stats(agg_series)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Inspected Buildings", len(selected_buildings))
k2.metric("Total Consumption", f"{stats['total']:,.0f}")
k3.metric("Peak Demand", f"{stats['peak']:,.1f}")
k4.metric("Average Load", f"{stats['mean']:,.1f}")
k5.metric("Load Factor", f"{stats['load_factor']:.1f}%")

st.divider()

# --- Section 2: Main Time-Series Trajectory ---
st.markdown("### Time-Series Trajectory")

freq_map = {
    "Raw Hourly": None,
    "Daily Sum": "D",
    "Weekly Sum": "W",
    "Monthly Sum": "ME",
}
target_freq = freq_map[resample_freq]

if target_freq:
    plot_df = subset.resample(target_freq).sum()
else:
    plot_df = subset

st.plotly_chart(
    timeseries_line(
        plot_df,
        columns=selected_buildings,
        title=f"{selected_meter.capitalize()} Trajectory ({resample_freq}) — {selected_site}",
        y_label=f"{selected_meter.capitalize()} Reading",
    )
)

st.divider()

# --- Section 3: Diurnal & Weekly Operating Rhythms ---
st.markdown("### Daily and Weekly Operating Rhythms")

col_diurnal, col_weekday = st.columns(2)

with col_diurnal:
    profile_data = compute_diurnal_profile(subset, selected_buildings)
    st.plotly_chart(
        diurnal_profile_chart(
            profile_data,
            title=f"24-Hour Diurnal Load Profile ({selected_meter.capitalize()})",
        )
    )

with col_weekday:
    s_weekday, s_weekend = compute_weekday_weekend_profile(subset, selected_buildings)
    st.plotly_chart(
        weekday_vs_weekend_chart(
            s_weekday,
            s_weekend,
            title=f"Weekday vs Weekend Load Curve ({selected_meter.capitalize()})",
        )
    )

st.divider()

# --- Section 4: Operational Intensity Heatmap ---
st.markdown("### Operational Intensity Heatmap")
heatmap_matrix = compute_heatmap_matrix(subset, selected_buildings)
st.plotly_chart(
    hour_dow_heatmap(
        heatmap_matrix,
        title=f"Average {selected_meter.capitalize()} Intensity (Hour of Day × Day of Week) — {selected_site}",
    )
)

st.divider()

# --- Section 5: Tabular Data Export ---
with st.expander("View and Export Tabular Data"):
    st.dataframe(plot_df.tail(100))
    csv_bytes = plot_df.to_csv().encode("utf-8")
    st.download_button(
        label="Download Filtered Time-Series (CSV)",
        data=csv_bytes,
        file_name=f"{selected_site}_{selected_meter}_export.csv",
        mime="text/csv",
    )
