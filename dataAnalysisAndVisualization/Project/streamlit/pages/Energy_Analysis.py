import pandas as pd
import streamlit as st
from utils.charts import (
    box_by_group,
    monthly_trend_chart,
    seasonal_bar_chart,
    site_consumption_bar,
    top_consumers_bar,
)
from utils.data_loader import (
    METER_TYPES,
    get_meter_columns_for_site,
    get_sites,
    load_metadata,
    load_meter,
)
from utils.metrics import (
    compute_monthly_aggregates,
    compute_site_totals,
    compute_top_consumers,
)
from utils.ui import render_page_header

render_page_header(
    title="Energy Use and Trends",
    subtitle="Compare use between sites, individual buildings and building types, and see how it changes across the months and seasons.",
)

meta = load_metadata()
all_sites = get_sites(meta)

# --- Filters ---
c_filter1, c_filter2 = st.columns(2)
with c_filter1:
    selected_utility = st.selectbox(
        "Meter type:",
        options=METER_TYPES,
        index=0,
        format_func=lambda x: x.capitalize(),
    )
with c_filter2:
    selected_site_filter = st.selectbox(
        "Site:",
        options=["All Sites"] + all_sites,
        index=0,
    )

st.divider()

# Load the chosen meter dataset
with st.spinner(f"Loading {selected_utility.capitalize()} readings..."):
    df_meter = load_meter(selected_utility)

# --- Section 1: Totals by site ---
st.markdown("### Total Use by Site")
st.caption("Sites with more buildings usually have higher totals, so this shows the size of each site as well as how much it uses.")

site_totals_df = compute_site_totals(df_meter, all_sites)

if not site_totals_df.empty:
    st.plotly_chart(site_consumption_bar(site_totals_df, selected_utility))
else:
    st.info("No readings for this meter type at any site.")

st.divider()

# --- Section 2: Top buildings ---
st.markdown("### Buildings That Use the Most")
col_top_opts, _ = st.columns([1, 2])
with col_top_opts:
    top_n = st.slider("Number of buildings to show:", min_value=5, max_value=30, value=15, step=5)

top_df = compute_top_consumers(df_meter, site=selected_site_filter, n=top_n)

if not top_df.empty:
    t1, t2 = st.columns([3, 1])
    with t1:
        st.plotly_chart(
            top_consumers_bar(
                top_df,
                title=f"Top {top_n} Buildings by {selected_utility.capitalize()} Use ({selected_site_filter})",
            )
        )
    with t2:
        st.markdown("#### Share of Total")
        top_share = top_df["share_pct"].sum()
        st.metric(
            f"Top {top_n} Buildings' Share",
            f"{top_share:.1f}%",
            help="The share of the total use that comes from these buildings.",
        )
        highest_bld = top_df.iloc[0]["building"]
        highest_val = top_df.iloc[0]["total_consumption"]
        st.metric("Highest User", highest_bld, f"{highest_val:,.0f}")
        st.dataframe(
            top_df[["building", "total_consumption"]]
            .head(10)
            .rename(columns={"building": "Building", "total_consumption": "Total Use"}),
            hide_index=True,
        )
else:
    st.warning("No buildings match this filter.")

st.divider()

# --- Section 3: Use by building type ---
st.markdown("### Use by Building Type")
st.caption(
    "Each box shows the middle half of the buildings in that group, and the line inside it is the median. "
    "Dots are buildings that are much higher or lower than the rest. Building size is not taken into account."
)

building_sums = df_meter.sum()
usage_rows = []
for bld, total_val in building_sums.items():
    match = meta[meta["building_id"] == bld]
    if not match.empty:
        usage = match.iloc[0].get("primaryspaceusage")
        site_id = match.iloc[0].get("site_id")
        if pd.notna(usage) and str(usage).strip():  # noqa: SIM102
            if selected_site_filter == "All Sites" or site_id == selected_site_filter:
                usage_rows.append({
                    "building": bld,
                    "primaryspaceusage": str(usage).strip(),
                    "total_consumption": float(total_val),
                })

usage_df = pd.DataFrame(usage_rows)
if not usage_df.empty:
    st.plotly_chart(
        box_by_group(
            usage_df,
            x_col="primaryspaceusage",
            y_col="total_consumption",
            title=f"Total {selected_utility.capitalize()} Use per Building, by Building Type ({selected_site_filter})",
            x_label="Building Type",
            y_label="Total Use per Building",
        )
    )
else:
    st.info("No building type information for these buildings.")

st.divider()

# --- Section 4: Monthly and seasonal patterns ---
st.markdown("### Monthly and Seasonal Patterns")
st.caption("Seasons are for the northern hemisphere, where all of the sites are.")

if selected_site_filter != "All Sites":
    site_meter_cols = get_meter_columns_for_site(df_meter, selected_site_filter)
    trend_data = df_meter[site_meter_cols] if site_meter_cols else df_meter
else:
    trend_data = df_meter

monthly_agg = compute_monthly_aggregates(trend_data)
monthly_total = monthly_agg.sum(axis=1).to_frame(name=f"{selected_utility.capitalize()} Total")

col_trend_chart, col_season_chart = st.columns([2, 1])

with col_trend_chart:
    st.plotly_chart(
        monthly_trend_chart(
            monthly_total,
            title=f"Monthly Total {selected_utility.capitalize()} Use ({selected_site_filter})",
        )
    )

with col_season_chart:
    monthly_total["month"] = monthly_total.index.month
    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    monthly_total["Season"] = monthly_total["month"].map(season_map)
    season_agg = (
        monthly_total.groupby("Season")[f"{selected_utility.capitalize()} Total"]
        .mean()
        .reindex(["Winter", "Spring", "Summer", "Autumn"])
        .reset_index()
    )
    st.plotly_chart(seasonal_bar_chart(season_agg, selected_utility))
