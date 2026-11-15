import streamlit as st
import pandas as pd
from utils.data_loader import (
    load_metadata,
    load_meter,
    get_sites,
    get_usage_types,
    get_active_meters_for_building,
    get_building_info,
    METER_TYPES,
)
from utils.metrics import compute_series_stats
from utils.charts import timeseries_line, peer_benchmark_histogram
from utils.ui import render_page_header, render_sidebar_dataset_selector

cleaned = render_sidebar_dataset_selector()

render_page_header(
    title="Individual Building Dossier",
    subtitle="Detailed building profile, architectural specifications, multi-utility telemetry, and peer benchmarking.",
)

meta = load_metadata(cleaned=cleaned)
all_sites = get_sites(meta)
all_usages = get_usage_types(meta)

# --- Sidebar Building Selector ---
st.sidebar.markdown("### Find Building")
filter_site = st.sidebar.selectbox("Filter by Campus / Site:", ["All Sites"] + all_sites, index=0)
filter_usage = st.sidebar.selectbox("Filter by Usage Category:", ["All Usages"] + all_usages, index=0)

filtered_meta = meta.copy()
if filter_site != "All Sites":
    filtered_meta = filtered_meta[filtered_meta["site_id"] == filter_site]
if filter_usage != "All Usages":
    filtered_meta = filtered_meta[filtered_meta["primaryspaceusage"] == filter_usage]

available_building_ids = sorted(filtered_meta["building_id"].dropna().unique().tolist())
if not available_building_ids:
    st.warning("No buildings match the selected site and usage filters.")
    st.stop()

selected_building = st.sidebar.selectbox(
    "Select Building:",
    options=available_building_ids,
    index=0,
)

# Fetch building metadata
b_info = get_building_info(meta, selected_building)

# --- Section 1: Building Identification & Specifications ---
st.subheader(f"Building: {selected_building}")

col_spec, col_energy = st.columns(2)

with col_spec:
    st.markdown("#### Architectural Specifications")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Campus Site:** {b_info.get('site_id', 'N/A')}")
    c1.markdown(f"**Primary Usage:** {b_info.get('primaryspaceusage', 'N/A')}")
    c1.markdown(f"**Subtype:** {b_info.get('sub_primaryspaceusage', 'N/A')}")
    c1.markdown(f"**Floor Area (m²):** {b_info.get('sqm', 0):,.1f}")
    
    c2.markdown(f"**Year Built:** {b_info.get('yearbuilt', 'N/A')}")
    c2.markdown(f"**Number of Floors:** {b_info.get('numberoffloors', 'N/A')}")
    c2.markdown(f"**Occupants:** {b_info.get('occupants', 'N/A')}")
    c2.markdown(f"**Timezone:** {b_info.get('timezone', 'N/A')}")

with col_energy:
    st.markdown("#### Energy and Efficiency Ratings")
    e1, e2 = st.columns(2)
    es_score = b_info.get("energystarscore")
    site_eui = b_info.get("site_eui")
    leed = b_info.get("leed_level")
    
    e1.metric("Energy Star Score", f"{es_score}" if pd.notna(es_score) else "Unrated")
    e1.metric("Energy Rating", f"{b_info.get('rating', 'Unrated')}")
    e2.metric("Site EUI", f"{site_eui:.1f}" if pd.notna(site_eui) and isinstance(site_eui, (int, float)) else "N/A")
    e2.metric("LEED Certification", f"{leed}" if pd.notna(leed) and str(leed) != "nan" else "None")

st.divider()

# --- Section 2: Multi-Utility Meter Time-Series ---
st.markdown("### Active Meter Readings (2016–2017)")

# Detect active meters
active_meters = []
for m in METER_TYPES:
    try:
        df_check = load_meter(m, nrows=5, cleaned=cleaned)
        if selected_building in df_check.columns:
            active_meters.append(m)
    except Exception:
        pass

if not active_meters:
    active_meters = get_active_meters_for_building(meta, selected_building)

if active_meters:
    meter_tabs = st.tabs([m.capitalize() for m in active_meters])
    for tab, meter_name in zip(meter_tabs, active_meters):
        with tab:
            try:
                df_b_meter = load_meter(meter_name, cleaned=cleaned)
                if selected_building in df_b_meter.columns:
                    b_series = df_b_meter[selected_building]
                    stats = compute_series_stats(b_series)
                    
                    # KPIs
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Cumulative Reading", f"{stats['total']:,.0f}")
                    m2.metric("Peak Demand", f"{stats['peak']:,.1f}")
                    m3.metric("Average Load", f"{stats['mean']:,.1f}")
                    m4.metric("Load Factor", f"{stats['load_factor']:.1f}%")
                    m5.metric("Missing Rate", f"{stats['missing_pct']:.1f}%")
                    
                    # Timeseries line chart
                    st.plotly_chart(
                        timeseries_line(
                            b_series.to_frame(),
                            columns=[selected_building],
                            title=f"{meter_name.capitalize()} Hourly Demand — {selected_building}",
                            y_label=f"{meter_name.capitalize()} Reading",
                        )
                    )
                else:
                    st.info(f"Building column not found in {meter_name}.csv.")
            except Exception as e:
                st.error(f"Error loading {meter_name}: {e}")
else:
    st.info("No recorded meter readings found for this building.")

st.divider()

# --- Section 3: Peer Group Benchmarking ---
st.markdown("### Peer Group Benchmarking")
curr_usage = b_info.get("primaryspaceusage")

if pd.notna(curr_usage) and str(curr_usage).strip():
    peers = meta[meta["primaryspaceusage"] == curr_usage].dropna(subset=["sqm"])
    st.caption(f"Comparing against **{len(peers):,}** peer buildings in the **{curr_usage}** category.")
    
    col_bench1, col_bench2 = st.columns(2)
    with col_bench1:
        st.plotly_chart(
            peer_benchmark_histogram(
                peers,
                col="sqm",
                building_val=b_info.get("sqm"),
                building_id=selected_building,
                usage=curr_usage,
                title=f"Gross Floor Area Benchmark ({curr_usage})",
                x_label="Floor Area (m²)",
                color_hex="#8da0cb",
            )
        )
        
    with col_bench2:
        peers_eui = peers.dropna(subset=["eui"])
        if not peers_eui.empty:
            st.plotly_chart(
                peer_benchmark_histogram(
                    peers_eui,
                    col="eui",
                    building_val=b_info.get("eui") if isinstance(b_info.get("eui"), (int, float)) else None,
                    building_id=selected_building,
                    usage=curr_usage,
                    title=f"Energy Use Intensity (EUI) Benchmark ({curr_usage})",
                    x_label="EUI (kBtu/sqft/yr)",
                    color_hex="#fc8d62",
                )
            )
        else:
            st.info("Insufficient EUI records in peer group for comparison.")
