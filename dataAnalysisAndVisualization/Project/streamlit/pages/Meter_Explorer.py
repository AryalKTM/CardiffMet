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
    title="Meter Readings Over Time",
    subtitle="Look at hourly meter readings in detail, and see how use changes through the day and across the week.",
)

meta = load_metadata()
sites = get_sites(meta)

# --- Sidebar Filters ---
st.sidebar.markdown("### Filters")
selected_meter = st.sidebar.selectbox("Meter type:", METER_TYPES, index=0, format_func=lambda x: x.capitalize())
selected_site = st.sidebar.selectbox("Site:", ["All Sites"] + sites, index=0)

# Load site-specific or portfolio-wide meter data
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

# Building multi-selector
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

# Date range picker
min_date = df_full.index.min().date()
max_date = df_full.index.max().date()
date_range = st.sidebar.date_input(
    "Date range:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Resampling frequency
resample_freq = st.sidebar.selectbox(
    "Show readings as:",
    options=["Hourly", "Daily total", "Weekly total", "Monthly total"],
    index=0,
)

# Filter by date range
if len(date_range) == 2:
    start_d, end_d = date_range
    df_slice = df_full.loc[str(start_d):str(end_d)]
else:
    df_slice = df_full

# --- Section 1: Key numbers ---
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

# --- Section 2: Readings over time ---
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

# --- Section 3: Daily and weekly patterns ---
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

# --- Section 4: Hour and day heatmap ---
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

# --- Section 5: Data table and download ---
with st.expander("View and download the data"):
    st.dataframe(export_df.tail(100))
    csv_bytes = export_df.to_csv().encode("utf-8")
    st.download_button(
        label="Download as CSV",
        data=csv_bytes,
        file_name=f"{selected_site.lower().replace(' ', '_')}_{selected_meter}_export.csv",
        mime="text/csv",
    )
