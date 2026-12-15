import pandas as pd
import streamlit as st
from utils.charts import peer_benchmark_histogram, timeseries_line
from utils.data_loader import (
    METER_TYPES,
    get_active_meters_for_building,
    get_building_info,
    get_sites,
    get_usage_types,
    load_metadata,
    load_meter_buildings,
    load_meter_series,
)
from utils.metrics import compute_series_stats
from utils.ui import render_page_header

render_page_header(
    title="Building Profiles",
    subtitle="Details for one building or a group of buildings: size, age, ratings, meter readings, and how they compare with similar buildings.",
)

meta = load_metadata()
all_sites = get_sites(meta)
all_usages = get_usage_types(meta)

# --- Sidebar Building Selector ---
st.sidebar.markdown("### Find a Building")
filter_site = st.sidebar.selectbox("Site:", ["All Sites"] + all_sites, index=0)
filter_usage = st.sidebar.selectbox("Building type:", ["All Usages"] + all_usages, index=0, format_func=lambda x: "All Types" if x == "All Usages" else x)

filtered_meta = meta.copy()
if filter_site != "All Sites":
    filtered_meta = filtered_meta[filtered_meta["site_id"] == filter_site]
if filter_usage != "All Usages":
    filtered_meta = filtered_meta[filtered_meta["primaryspaceusage"] == filter_usage]

available_building_ids = sorted(filtered_meta["building_id"].dropna().unique().tolist())
if not available_building_ids:
    st.warning("No buildings match the selected site and building type.")
    st.stop()

selected_building = st.sidebar.selectbox(
    "Building:",
    options=["All Buildings"] + available_building_ids,
    index=0,
)

is_all_buildings = selected_building == "All Buildings"

if is_all_buildings:
    # --- Section 1: Aggregate Building Identification & Specifications ---
    usage_label = "All Types" if filter_usage == "All Usages" else filter_usage
    st.subheader(f"All Matching Buildings ({len(filtered_meta):,} buildings)")
    st.caption(f"Site: **{filter_site}** | Building type: **{usage_label}**")

    col_spec, col_energy = st.columns(2)

    with col_spec:
        st.markdown("#### Building Details")
        c1, c2 = st.columns(2)
        site_summary = filter_site if filter_site != "All Sites" else f"{filtered_meta['site_id'].nunique()} sites"
        usage_summary = (
            filter_usage
            if filter_usage != "All Usages"
            else f"{filtered_meta['primaryspaceusage'].nunique()} types"
        )
        total_sqm = filtered_meta["sqm"].sum() if "sqm" in filtered_meta.columns else 0.0
        median_year = (
            f"{filtered_meta['yearbuilt'].median():.0f}"
            if "yearbuilt" in filtered_meta.columns and filtered_meta["yearbuilt"].notna().any()
            else "N/A"
        )
        median_floors = (
            f"{filtered_meta['numberoffloors'].median():.1f}"
            if "numberoffloors" in filtered_meta.columns and filtered_meta["numberoffloors"].notna().any()
            else "N/A"
        )
        total_occ = (
            f"{filtered_meta['occupants'].sum():,.0f}"
            if "occupants" in filtered_meta.columns and filtered_meta["occupants"].notna().any()
            else "N/A"
        )
        tz_vals = filtered_meta["timezone"].dropna().unique() if "timezone" in filtered_meta.columns else []
        tz_summary = tz_vals[0] if len(tz_vals) == 1 else f"{len(tz_vals)} timezones"

        c1.markdown(f"**Site:** {site_summary}")
        c1.markdown(f"**Building Type:** {usage_summary}")
        c1.markdown(f"**Total Buildings:** {len(filtered_meta):,}")
        c1.markdown(f"**Total Floor Area (m²):** {total_sqm:,.1f}")

        c2.markdown(f"**Median Year Built:** {median_year}")
        c2.markdown(f"**Median Number of Floors:** {median_floors}")
        c2.markdown(f"**Total Occupants:** {total_occ}")
        c2.markdown(f"**Time Zone:** {tz_summary}")

    with col_energy:
        st.markdown("#### Energy and Efficiency Ratings")
        e1, e2 = st.columns(2)
        es_vals = filtered_meta["energystarscore"].dropna() if "energystarscore" in filtered_meta.columns else pd.Series(dtype=float)
        site_eui_vals = filtered_meta["site_eui"].dropna() if "site_eui" in filtered_meta.columns else pd.Series(dtype=float)
        rated_count = int(filtered_meta["rating"].notna().sum()) if "rating" in filtered_meta.columns else 0
        leed_count = int(filtered_meta["leed_level"].notna().sum()) if "leed_level" in filtered_meta.columns else 0

        e1.metric("Average ENERGY STAR Score", f"{es_vals.mean():.1f}" if not es_vals.empty else "Unrated", help="ENERGY STAR score from 1 to 100. Higher means more efficient than similar buildings.")
        e1.metric("Buildings with a Rating", f"{rated_count:,}")
        e2.metric("Average Site EUI", f"{site_eui_vals.mean():.1f}" if not site_eui_vals.empty else "N/A", help="Energy use intensity: energy used per square foot of floor area per year (kBtu/sqft/yr). Lower means more efficient.")
        e2.metric("LEED Certified", f"{leed_count:,}", help="LEED is a certification for environmentally friendly buildings.")

    st.divider()

    # --- Section 2: Meter readings ---
    st.markdown("### Meter Readings (2016–2017)")
    active_meters = [
        m
        for m in METER_TYPES
        if m in filtered_meta.columns
        and filtered_meta[m].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "1.0"]).any()
    ]

    if active_meters:
        chosen_meter = st.radio(
            "Meter type:",
            options=active_meters,
            format_func=lambda x: x.capitalize(),
            horizontal=True,
        )
        try:
            with st.spinner(f"Loading {chosen_meter.capitalize()} readings for {len(available_building_ids):,} buildings..."):
                df_meter_sub = load_meter_buildings(chosen_meter, tuple(available_building_ids))
            if not df_meter_sub.empty:
                mean_series = df_meter_sub.mean(axis=1)
                stats = compute_series_stats(mean_series)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Buildings with Meter", f"{df_meter_sub.shape[1]:,}")
                m2.metric("Peak (Highest Hour)", f"{stats['peak']:,.1f}")
                m3.metric("Average per Hour", f"{stats['mean']:,.1f}")
                m4.metric("Load Factor", f"{stats['load_factor']:.1f}%", help="Average use divided by peak use. A high value means steady use; a low value means short, high peaks.")
                m5.metric("Missing Readings", f"{stats['missing_pct']:.1f}%")
                st.caption("These numbers are for the average building in the group.")

                st.plotly_chart(
                    timeseries_line(
                        mean_series.to_frame(name="Average Building"),
                        columns=["Average Building"],
                        title=f"Average Hourly {chosen_meter.capitalize()} Use per Building — All Matching Buildings ({df_meter_sub.shape[1]:,})",
                        y_label=f"{chosen_meter.capitalize()} Reading",
                    )
                )
            else:
                st.info(f"None of these buildings appear in the {chosen_meter} data.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Error loading {chosen_meter}: {e}")
    else:
        st.info("No meter readings found for these buildings.")

    st.divider()

    # --- Section 3: Group size and efficiency ---
    st.markdown("### Size and Efficiency of the Group")
    peers = filtered_meta.dropna(subset=["sqm"])
    st.caption(f"Based on **{len(peers):,}** buildings ({filter_site} | {usage_label}).")

    col_bench1, col_bench2 = st.columns(2)
    with col_bench1:
        st.plotly_chart(
            peer_benchmark_histogram(
                peers,
                col="sqm",
                building_val=None,
                building_id="All Buildings",
                usage=filter_usage,
                title=f"Floor Area ({filter_site} | {usage_label})",
                x_label="Floor Area (m²)",
                color_hex="#8da0cb",
            )
        )

    with col_bench2:
        peers_eui = peers.dropna(subset=["eui"]) if "eui" in peers.columns else pd.DataFrame()
        if not peers_eui.empty:
            st.plotly_chart(
                peer_benchmark_histogram(
                    peers_eui,
                    col="eui",
                    building_val=None,
                    building_id="All Buildings",
                    usage=filter_usage,
                    title=f"Energy Use Intensity (EUI) ({filter_site} | {usage_label})",
                    x_label="EUI (kBtu/sqft/yr)",
                    color_hex="#fc8d62",
                )
            )
        else:
            st.info("Not enough buildings in this group have an EUI value to compare.")
else:
    # Fetch building metadata
    b_info = get_building_info(meta, selected_building)

    # --- Section 1: Building Identification & Specifications ---
    st.subheader(f"Building: {selected_building}")

    col_spec, col_energy = st.columns(2)

    with col_spec:
        st.markdown("#### Building Details")
        c1, c2 = st.columns(2)
        c1.markdown(f"**Site:** {b_info.get('site_id', 'N/A')}")
        c1.markdown(f"**Building Type:** {b_info.get('primaryspaceusage', 'N/A')}")
        c1.markdown(f"**Sub-type:** {b_info.get('sub_primaryspaceusage', 'N/A')}")
        c1.markdown(f"**Floor Area (m²):** {b_info.get('sqm', 0):,.1f}")

        c2.markdown(f"**Year Built:** {b_info.get('yearbuilt', 'N/A')}")
        c2.markdown(f"**Number of Floors:** {b_info.get('numberoffloors', 'N/A')}")
        c2.markdown(f"**Occupants:** {b_info.get('occupants', 'N/A')}")
        c2.markdown(f"**Time Zone:** {b_info.get('timezone', 'N/A')}")

    with col_energy:
        st.markdown("#### Energy and Efficiency Ratings")
        e1, e2 = st.columns(2)
        es_score = b_info.get("energystarscore")
        site_eui = b_info.get("site_eui")
        leed = b_info.get("leed_level")

        e1.metric("ENERGY STAR Score", f"{es_score}" if pd.notna(es_score) else "Unrated", help="ENERGY STAR score from 1 to 100. Higher means more efficient than similar buildings.")
        rating = b_info.get("rating")
        e1.metric("Energy Rating", f"{rating}" if pd.notna(rating) else "Unrated")
        e2.metric("Site EUI", f"{site_eui:.1f}" if pd.notna(site_eui) and isinstance(site_eui, (int, float)) else "N/A", help="Energy use intensity: energy used per square foot of floor area per year (kBtu/sqft/yr). Lower means more efficient.")
        e2.metric("LEED Certification", f"{leed}" if pd.notna(leed) and str(leed) != "nan" else "None", help="LEED is a certification for environmentally friendly buildings.")

    st.divider()

    # --- Section 2: Meter readings ---
    st.markdown("### Meter Readings (2016–2017)")

    # Detect active meters
    active_meters = get_active_meters_for_building(meta, selected_building)

    if active_meters:
        meter_tabs = st.tabs([m.capitalize() for m in active_meters])
        for tab, meter_name in zip(meter_tabs, active_meters):
            with tab:
                try:
                    b_series = load_meter_series(meter_name, selected_building)
                    if b_series is not None and not b_series.empty:
                        stats = compute_series_stats(b_series)

                        # KPIs
                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("Total Reading", f"{stats['total']:,.0f}")
                        m2.metric("Peak (Highest Hour)", f"{stats['peak']:,.1f}")
                        m3.metric("Average per Hour", f"{stats['mean']:,.1f}")
                        m4.metric("Load Factor", f"{stats['load_factor']:.1f}%", help="Average use divided by peak use. A high value means steady use; a low value means short, high peaks.")
                        m5.metric("Missing Readings", f"{stats['missing_pct']:.1f}%")

                        # Timeseries line chart
                        st.plotly_chart(
                            timeseries_line(
                                b_series.to_frame(),
                                columns=[selected_building],
                                title=f"Hourly {meter_name.capitalize()} Readings — {selected_building}",
                                y_label=f"{meter_name.capitalize()} Reading",
                            )
                        )
                    else:
                        st.info(f"This building does not appear in the {meter_name} data.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Error loading {meter_name}: {e}")
    else:
        st.info("No meter readings found for this building.")

    st.divider()

    # --- Section 3: Comparison with similar buildings ---
    st.markdown("### Comparison with Similar Buildings")
    curr_usage = b_info.get("primaryspaceusage")

    if pd.notna(curr_usage) and str(curr_usage).strip():
        peers = meta[meta["primaryspaceusage"] == curr_usage].dropna(subset=["sqm"])
        st.caption(f"Compared with all **{len(peers):,}** buildings of type **{curr_usage}**. The red dashed line shows this building.")

        col_bench1, col_bench2 = st.columns(2)
        with col_bench1:
            st.plotly_chart(
                peer_benchmark_histogram(
                    peers,
                    col="sqm",
                    building_val=b_info.get("sqm"),
                    building_id=selected_building,
                    usage=curr_usage,
                    title=f"Floor Area Compared with Other {curr_usage} Buildings",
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
                        title=f"EUI Compared with Other {curr_usage} Buildings",
                        x_label="EUI (kBtu/sqft/yr)",
                        color_hex="#fc8d62",
                    )
                )
            else:
                st.info("Not enough similar buildings have an EUI value to compare.")
