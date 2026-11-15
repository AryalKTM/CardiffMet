import sys
from pathlib import Path

import streamlit as st

# Ensure streamlit folder is in python path
STREAMLIT_DIR = Path(__file__).resolve().parent
if str(STREAMLIT_DIR) not in sys.path:
    sys.path.insert(0, str(STREAMLIT_DIR))

st.set_page_config(
    page_title="BDG2 Building Energy Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(str(STREAMLIT_DIR / "pages" / "Overview.py"), title="General Overview", default=True),
    st.Page(str(STREAMLIT_DIR / "pages" / "Energy_Analysis.py"), title="Energy Analytics and Trends"),
    st.Page(str(STREAMLIT_DIR / "pages" / "Meter_Explorer.py"), title="Meter Time-Series Data"),
    st.Page(str(STREAMLIT_DIR / "pages" / "Weather_Climate.py"), title="Weather and Climate Dynamics"),
    st.Page(str(STREAMLIT_DIR / "pages" / "Building_Profiles.py"), title="Building Profiles"),
    st.Page(str(STREAMLIT_DIR / "pages" / "Data_Audit.py"), title="Data Quality and Cleanup"),
]

nav = st.navigation(pages)

st.sidebar.markdown("## **Energy Intelligence**")
st.sidebar.caption("Building Data Genome Project 2 | 1,636 Buildings | 19 Sites")

nav.run()
