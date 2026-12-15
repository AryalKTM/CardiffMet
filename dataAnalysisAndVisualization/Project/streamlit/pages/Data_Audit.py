import pandas as pd
import streamlit as st
from utils.charts import missing_comparison_bar
from utils.data_loader import (
    load_metadata,
)
from utils.ui import render_page_header

render_page_header(
    title="Data Quality and Cleaning",
    subtitle="What was wrong with the raw data, what the cleaning changed, and what each metadata column contains.",
)

# Load both raw and cleaned metadata for comparison
meta_clean = load_metadata(cleaned=True)
meta_raw = load_metadata(cleaned=False)

# --- Section 1: Cleaning at a glance ---
st.markdown("### Cleaning at a Glance")

c1, c2, c3, c4 = st.columns(4)
raw_meta_cols = len(meta_raw.columns)
clean_meta_cols = len(meta_clean.columns)
cols_pruned = raw_meta_cols - clean_meta_cols

c1.metric("Metadata Columns", f"{clean_meta_cols}", f"-{cols_pruned} unneeded columns" if cols_pruned > 0 else "0")
c2.metric("Total Buildings", f"{len(meta_clean):,}")
c3.metric("Sites", f"{meta_clean['site_id'].nunique()}")
c4.metric(
    "Dead Meters Removed",
    "37",
    help="Meter columns where every reading was 0 or every reading was missing. They came from 6 of the 8 meter types.",
)

st.divider()

# --- Section 2: Meter data before and after cleaning ---
st.markdown("### Meter Data Before and After Cleaning")
st.caption(
    "Short gaps of up to 6 hours were filled in. Longer gaps were left missing, "
    "so that the data does not contain long stretches of guessed readings."
)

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
audit_df = pd.DataFrame(audit_records).rename(columns={
    "Utility": "Meter Type",
    "Raw Buildings": "Buildings Before",
    "Cleaned Buildings": "Buildings After",
    "Dead Dropped": "Dead Meters Removed",
    "Raw Missing": "Missing Before Cleaning",
    "Cleaned Missing": "Missing After Cleaning",
})
st.dataframe(audit_df, hide_index=True)

# Missing values comparison bar chart
st.plotly_chart(missing_comparison_bar(audit_df))

st.divider()

# --- Section 3: Metadata columns ---
st.markdown("### What Each Metadata Column Contains")

schema_rows = []
for c in meta_clean.columns:
    s = meta_clean[c]
    sample_val = str(s.dropna().iloc[0]) if s.notna().any() else "None"
    schema_rows.append({
        "Column": c,
        "Type": str(s.dtype),
        "Filled In": int(s.notna().sum()),
        "Missing": int(s.isna().sum()),
        "Missing %": f"{(s.isna().mean() * 100):.1f}%",
        "Different Values": int(s.nunique()),
        "Example": sample_val[:30],
    })

schema_df = pd.DataFrame(schema_rows)
st.dataframe(schema_df, hide_index=True)

st.divider()

# --- Section 4: Removed dead meters ---
st.markdown("### Dead Meters That Were Removed")
st.caption(
    "These meter columns had no useful readings (every value was 0, or every value was missing), "
    "so they were removed to stop them pulling totals and averages down."
)

with st.expander("Show removed meters by meter type"):
    dead_catalog = {
        "Chilled Water (7 meters)": [
            "Hog_assembly_Arlie (all zero)",
            "Eagle_lodging_Blake (all zero)",
            "Peacock_office_Dara (all missing)",
            "Bobcat_assembly_Franklin (all missing)",
            "Cockatoo_lodging_Jarrod (all missing)",
            "Cockatoo_education_Maynard (all missing)",
            "Cockatoo_education_Evangeline (all missing)",
        ],
        "Electricity (6 meters)": [
            "Hog_assembly_Marilynn (all zero)",
            "Hog_assembly_Una (all zero)",
            "Hog_assembly_Arlie (all zero)",
            "Eagle_assembly_Noel (all zero)",
            "Rat_public_Ulysses (all missing)",
            "Eagle_lodging_Garland (all missing)",
        ],
        "Steam (20 meters)": [
            "Hog_assembly_Arlie (all zero)",
            "19 meters at the Cockatoo and Peacock sites with every reading missing",
        ],
        "Hot Water (1 meter)": ["Eagle_lodging_Blake (all zero)"],
        "Solar (1 meter)": ["Bobcat_office_Justine (all missing)"],
        "Water (2 meters)": ["Bobcat_office_Melody (all missing)", "Bobcat_education_Alissa (all missing)"],
    }
    for meter_name, b_list in dead_catalog.items():
        st.markdown(f"**{meter_name}:**")
        for b in b_list:
            st.markdown(f"- `{b}`")
