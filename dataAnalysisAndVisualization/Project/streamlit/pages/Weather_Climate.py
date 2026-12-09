import streamlit as st
from utils.charts import (
    energy_vs_temperature_scatter,
    weather_correlation_heatmap,
    weather_month_hour_heatmap,
    weather_timeseries_line,
)
from utils.data_loader import (
    METER_TYPES,
    get_meter_columns_for_site,
    get_sites,
    load_metadata,
    load_meter,
    load_weather,
)
from utils.metrics import align_energy_and_weather, compute_weather_kpis
from utils.ui import render_page_header

render_page_header(
    title="Weather & Climate Dynamics",
    subtitle="Atmospheric observations across the 19 sites and empirical correlation between ambient weather and facility energy demand.",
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

# --- Sidebar Site Selector ---
selected_site = st.sidebar.selectbox("Select Campus Site:", ["All Sites"] + sites, index=0)
if selected_site == "All Sites":
    site_weather = weather.sort_values("timestamp")
else:
    site_weather = weather[weather["site_id"] == selected_site].sort_values("timestamp")

if site_weather.empty:
    scope_msg = "all sites" if selected_site == "All Sites" else f"site **{selected_site}**"
    st.warning(f"No weather observations recorded for {scope_msg}.")
    st.stop()

# --- Section 1: Climate KPIs ---
w_kpis = compute_weather_kpis(site_weather)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Station Records", f"{w_kpis['records']:,}")
k2.metric("Mean Air Temp", f"{w_kpis['mean_temp']:.1f} °C")
k3.metric("Temp Extreme Range", f"{w_kpis['min_temp']:.1f} to {w_kpis['max_temp']:.1f} °C")
k4.metric("Avg Wind Speed", f"{w_kpis['mean_wind']:.1f} m/s")
k5.metric("Total Recorded Precip", f"{w_kpis['total_precip']:.0f} mm")

st.divider()

# --- Section 2: Weather Time-Series Trajectory ---
st.markdown("### Meteorological Trajectory")

col_var1, _ = st.columns([1, 2])
with col_var1:
    var_labels = {
        "airTemperature": "Air Temperature (°C)",
        "dewTemperature": "Dew Point Temperature (°C)",
        "windSpeed": "Wind Speed (m/s)",
        "windDirection": "Wind Direction (degrees)",
        "seaLvlPressure": "Sea Level Pressure (hPa)",
        "precipDepth1HR": "Precipitation 1-Hr (mm)",
        "cloudCoverage": "Cloud Coverage (oktas)",
    }
    chosen_var = st.selectbox(
        "Primary Weather Variable to Display:",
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

# --- Section 3: Atmospheric Patterns & Correlation ---
st.markdown("### Atmospheric Patterns and Correlation")

col_heat, col_corr = st.columns(2)

with col_heat:
    # Month by Hour Heatmap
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

# --- Section 4: Weather vs Energy Demand Response ---
st.markdown("### Thermal Energy Response: Demand vs Outdoor Temperature")
st.caption(
    "Analyze how ambient outdoor temperature impacts daily utility demand (identifying weather sensitivity, cooling balance points, and heating baseloads)."
)

col_meter_sel, _ = st.columns([1, 2])
with col_meter_sel:
    energy_meter_choice = st.selectbox(
        "Correlate With Meter Utility:",
        options=METER_TYPES,
        index=0,
        format_func=lambda x: x.capitalize(),
    )

with st.spinner("Aligning daily energy with weather..."):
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
            st.info(f"Insufficient overlapping time-series data between {energy_meter_choice} and weather for {scope_msg}.")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not correlate {energy_meter_choice} with weather: {e}")
