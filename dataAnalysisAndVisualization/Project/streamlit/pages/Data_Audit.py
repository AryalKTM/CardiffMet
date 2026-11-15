import streamlit as st
import pandas as pd
from utils.data_loader import (
    load_metadata,
)
from utils.charts import missing_comparison_bar
from utils.ui import render_page_header

render_page_header(
    title="Data Quality & Preprocessing Audit",
    subtitle="Audit of sensor anomalies, dead telemetry series, missingness distributions, and comparative impact of preprocessing.",
)

# Load both raw and cleaned metadata for comparison
meta_clean = load_metadata(cleaned=True)
meta_raw = load_metadata(cleaned=False)

# --- Section 1: Preprocessing Impact Summary ---
st.markdown("### Preprocessing Impact Summary")

c1, c2, c3, c4 = st.columns(4)
raw_meta_cols = len(meta_raw.columns)
clean_meta_cols = len(meta_clean.columns)
cols_pruned = raw_meta_cols - clean_meta_cols

c1.metric("Metadata Attributes", f"{clean_meta_cols}", f"-{cols_pruned} artifact cols" if cols_pruned > 0 else "0")
c2.metric("Total Buildings", f"{len(meta_clean):,}")
c3.metric("Sites Monitored", f"{meta_clean['site_id'].nunique()}")
c4.metric("Dead Meter Series Dropped", "37 series across 8 utilities")

st.divider()

# --- Section 2: Meter Quality Audit Table & Chart ---
st.markdown("### Multi-Utility Audit: Raw vs Cleaned Series")

audit_records = [
    {"Utility": "Chilled Water", "Raw Buildings": 555, "Cleaned Buildings": 548, "Dead Dropped": 7, "Raw Missing": 676512, "Cleaned Missing": 554869, "Gaps Filled": 121643},
    {"Utility": "Electricity",   "Raw Buildings": 1578, "Cleaned Buildings": 1572, "Dead Dropped": 6, "Raw Missing": 1312095, "Cleaned Missing": 1211918, "Gaps Filled": 100177},
    {"Utility": "Gas",           "Raw Buildings": 177, "Cleaned Buildings": 177, "Dead Dropped": 0, "Raw Missing": 103630, "Cleaned Missing": 93470, "Gaps Filled": 10160},
    {"Utility": "Hot Water",     "Raw Buildings": 185, "Cleaned Buildings": 184, "Dead Dropped": 1, "Raw Missing": 201260, "Cleaned Missing": 192414, "Gaps Filled": 8846},
    {"Utility": "Irrigation",    "Raw Buildings": 37,  "Cleaned Buildings": 37,  "Dead Dropped": 0, "Raw Missing": 69435,  "Cleaned Missing": 51164,  "Gaps Filled": 18271},
    {"Utility": "Solar",         "Raw Buildings": 5,   "Cleaned Buildings": 4,   "Dead Dropped": 1, "Raw Missing": 17656,  "Cleaned Missing": 8,      "Gaps Filled": 17648},
    {"Utility": "Steam",         "Raw Buildings": 370, "Cleaned Buildings": 350, "Dead Dropped": 20, "Raw Missing": 730865, "Cleaned Missing": 364282, "Gaps Filled": 366583},
    {"Utility": "Water",         "Raw Buildings": 146, "Cleaned Buildings": 144, "Dead Dropped": 2, "Raw Missing": 148128, "Cleaned Missing": 96872,  "Gaps Filled": 51256},
]
audit_df = pd.DataFrame(audit_records)
st.dataframe(audit_df, hide_index=True)

# Missing values comparison bar chart
st.plotly_chart(missing_comparison_bar(audit_df))

st.divider()

# --- Section 3: Metadata Schema & Data Dictionary ---
st.markdown("### Metadata Schema and Data Dictionary")

schema_rows = []
for c in meta_clean.columns:
    s = meta_clean[c]
    sample_val = str(s.dropna().iloc[0]) if s.notna().any() else "None"
    schema_rows.append({
        "Attribute": c,
        "Data Type": str(s.dtype),
        "Non-Null Count": int(s.notna().sum()),
        "Missing Count": int(s.isna().sum()),
        "Missing %": f"{(s.isna().mean() * 100):.1f}%",
        "Unique Values": int(s.nunique()),
        "Sample Value": sample_val[:30],
    })

schema_df = pd.DataFrame(schema_rows)
st.dataframe(schema_df, hide_index=True)

st.divider()

# --- Section 4: Detailed Pruned Dead Series Reference ---
st.markdown("### Dead Series Catalog (100% Zero / 100% NaN)")
st.caption("These meter columns contained no energy signal and were pruned to avoid corrupting model baselines and aggregations:")

with st.expander("View Pruned Dead Meter Series by Utility"):
    dead_catalog = {
        "Chilled Water (7 series)": [
            "Hog_assembly_Arlie (100% 0.0)",
            "Eagle_lodging_Blake (100% 0.0)",
            "Peacock_office_Dara (100% NaN)",
            "Bobcat_assembly_Franklin (100% NaN)",
            "Cockatoo_lodging_Jarrod (100% NaN)",
            "Cockatoo_education_Maynard (100% NaN)",
            "Cockatoo_education_Evangeline (100% NaN)",
        ],
        "Electricity (6 series)": [
            "Hog_assembly_Marilynn (100% 0.0)",
            "Hog_assembly_Una (100% 0.0)",
            "Hog_assembly_Arlie (100% 0.0)",
            "Eagle_assembly_Noel (100% 0.0)",
            "Rat_public_Ulysses (100% NaN)",
            "Eagle_lodging_Garland (100% NaN)",
        ],
        "Steam (20 series)": [
            "Hog_assembly_Arlie (100% 0.0)",
            "19 series across Cockatoo and Peacock with 100% unrecorded NaN data",
        ],
        "Hot Water (1 series)": ["Eagle_lodging_Blake (100% 0.0)"],
        "Solar (1 series)": ["Bobcat_office_Justine (100% NaN)"],
        "Water (2 series)": ["Bobcat_office_Melody (100% NaN)", "Bobcat_education_Alissa (100% NaN)"],
    }
    for meter_name, b_list in dead_catalog.items():
        st.markdown(f"**{meter_name}:**")
        for b in b_list:
            st.markdown(f"- `{b}`")
