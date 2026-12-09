import pandas as pd
import streamlit as st
from utils.charts import (
    diurnal_profile_chart,
    hour_dow_heatmap,
    timeseries_line,
    weekday_vs_weekend_chart,
)
from utils.data_loader import (
    METER_TYPES,
    get_sites,
    load_metadata,
    load_meter,
    load_site_meter,
)
from utils.metrics import (
    compute_diurnal_profile,
    compute_heatmap_matrix,
    compute_series_stats,
    compute_weekday_weekend_profile,
)
from utils.ui import render_page_header

render_page_header(
    title="Meter Time-Series Explorer",
    subtitle="High-resolution exploration of hourly load profiles, diurnal curves, and weekly scheduling rhythms.",
)

meta = load_metadata()
sites = get_sites(meta)

# --- Sidebar Filters ---
st.sidebar.markdown("### Meter Filters")
selected_meter = st.sidebar.selectbox("Meter Utility:", METER_TYPES, index=0, format_func=lambda x: x.capitalize())
selected_site = st.sidebar.selectbox("Campus Site:", ["All Sites"] + sites, index=0)

# Load site-specific or portfolio-wide meter data
spinner_scope = "all sites" if selected_site == "All Sites" else selected_site
with st.spinner(f"Loading {selected_meter.capitalize()} records for {spinner_scope}..."):
    if selected_site == "All Sites":
        df_full = load_meter(selected_meter)
    else:
        df_full = load_site_meter(selected_meter, selected_site)

site_buildings = list(df_full.columns)
if not site_buildings:
    scope_msg = "all sites" if selected_site == "All Sites" else f"site **{selected_site}**"
    st.warning(f"No {selected_meter.capitalize()} meter records available for {scope_msg}.")
    st.stop()

availability_msg = "across all sites" if selected_site == "All Sites" else "at this site"
st.sidebar.markdown(f"**{len(site_buildings)}** buildings available {availability_msg}.")

# Building multi-selector
building_options = ["All Buildings"] + site_buildings
selected_buildings = st.sidebar.multiselect(
    "Select Buildings to Inspect:",
    options=building_options,
    default=["All Buildings"],
    max_selections=10,
)

if not selected_buildings:
    st.info("Please select at least one building from the sidebar to visualize.")
    st.stop()

use_all_buildings = "All Buildings" in selected_buildings
inspected_buildings = site_buildings if use_all_buildings else selected_buildings
extra_buildings = [b for b in selected_buildings if b != "All Buildings"] if use_all_buildings else []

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
subset = df_slice[inspected_buildings]
agg_series = subset.mean(axis=1) if len(inspected_buildings) > 1 else subset[inspected_buildings[0]]
stats = compute_series_stats(agg_series)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Inspected Buildings", len(inspected_buildings))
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

if use_all_buildings:
    mean_hourly = subset.mean(axis=1)
    total_hourly = subset.sum(axis=1)
    agg_plot_series = mean_hourly.resample(target_freq).sum() if target_freq else mean_hourly
    total_plot_series = total_hourly.resample(target_freq).sum() if target_freq else total_hourly

    chart_df = agg_plot_series.to_frame(name="All Buildings (Mean)")
    for extra_b in extra_buildings:
        chart_df[extra_b] = subset[extra_b].resample(target_freq).sum() if target_freq else subset[extra_b]
    chart_columns = list(chart_df.columns)
    export_df = pd.DataFrame(
        {
            "All Buildings (Mean)": agg_plot_series,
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
        title=f"{selected_meter.capitalize()} Trajectory ({resample_freq}) — {selected_site}",
        y_label=f"{selected_meter.capitalize()} Reading",
    )
)

st.divider()

# --- Section 3: Diurnal & Weekly Operating Rhythms ---
st.markdown("### Daily and Weekly Operating Rhythms")

col_diurnal, col_weekday = st.columns(2)

with col_diurnal:
    profile_data = compute_diurnal_profile(subset, inspected_buildings)
    st.plotly_chart(
        diurnal_profile_chart(
            profile_data,
            title=f"24-Hour Diurnal Load Profile ({selected_meter.capitalize()})",
        )
    )

with col_weekday:
    s_weekday, s_weekend = compute_weekday_weekend_profile(subset, inspected_buildings)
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
heatmap_matrix = compute_heatmap_matrix(subset, inspected_buildings)
st.plotly_chart(
    hour_dow_heatmap(
        heatmap_matrix,
        title=f"Average {selected_meter.capitalize()} Intensity (Hour of Day × Day of Week) — {selected_site}",
    )
)

st.divider()

# --- Section 5: Tabular Data Export ---
with st.expander("View and Export Tabular Data"):
    st.dataframe(export_df.tail(100))
    csv_bytes = export_df.to_csv().encode("utf-8")
    st.download_button(
        label="Download Filtered Time-Series (CSV)",
        data=csv_bytes,
        file_name=f"{selected_site.lower().replace(' ', '_')}_{selected_meter}_export.csv",
        mime="text/csv",
    )
