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

# --- Sidebar Site Selector ---
selected_site = st.sidebar.selectbox("Site:", ["All Sites"] + sites, index=0)
if selected_site == "All Sites":
    site_weather = weather.sort_values("timestamp")
else:
    site_weather = weather[weather["site_id"] == selected_site].sort_values("timestamp")

if site_weather.empty:
    scope_msg = "all sites" if selected_site == "All Sites" else f"site **{selected_site}**"
    st.warning(f"No weather observations recorded for {scope_msg}.")
    st.stop()

# --- Section 1: Key numbers ---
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

# --- Section 2: Weather over time ---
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

# --- Section 3: Temperature patterns and correlation ---
st.markdown("### Temperature Patterns and Links Between Measurements")
st.caption(
    "Left: average temperature for each month and hour of the day. "
    "Right: correlation runs from -1 to 1. Close to 1 means two measurements rise together, "
    "close to -1 means one rises as the other falls, and close to 0 means there is no clear straight-line link."
)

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

# --- Section 4: Energy use vs temperature ---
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
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not compare {energy_meter_choice} with the weather: {e}")
