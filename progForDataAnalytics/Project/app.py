import streamlit as st
from utils.data_loader import get_variables, load_data
from utils.eda import show_eda
from utils.exploration import show_exploration
from utils.overview import show_overview

st.set_page_config(
    page_title="Bipashree Aryal - CMP7005",layout="wide"
)

df = load_data()

categorical_variables, numerical_variables = get_variables(df)

selected_numerical = [
    "Age",
    "BMI",
    "Waist_Circumference_cm",
    "Sleep_Hours",
    "Creatinine_mg_dL",
    "Fasting_Glucose_mg_dL",
    "Cholesterol_mg_dL",
    "Pulse_Pressure",
    "Mean_Arterial_Pressure",
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
]
selected_categorical = [
    "Gender",
    "Salt_Intake",
    "Physical_Activity",
    "Smoking_Status",
    "Alcohol_Consumption",
    "Stress_Level",
    "Family_History_HTN",
    "Age_Group",
    "BMI_Group",
    "BP_Category",
]

@st.dialog("Notice")
def show_educational_notice():
    st.info(
        "This app is for educational purposes only. It must not be used for clinical "
        "diagnosis or medical decision-making."
    )
    if st.button("I Understand", type="primary"):
        st.rerun()


if "notice_shown" not in st.session_state:
    st.session_state["notice_shown"] = True
    show_educational_notice()

st.sidebar.header("ST20371880 - CMP7005 - PROJ-1")

st.sidebar.subheader("Filter Population")

# --- Age Range Slider (Dual Slider) ---
min_age = int(df["Age"].min())
max_age = int(df["Age"].max())
age_range = st.sidebar.slider(
    "Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age)
)

# --- Gender Checkbox ---
st.sidebar.write("**Gender**")
include_female = st.sidebar.checkbox("Female", value=True)
include_male = st.sidebar.checkbox("Male", value=True)

selected_genders = []
if include_female:
    selected_genders.append("Female")
if include_male:
    selected_genders.append("Male")

# --- Hypertension Status ---
htn_options = df["Hypertension"].dropna().unique().tolist()
selected_htn = st.sidebar.multiselect(
    "Hypertension Status",
    options=htn_options,
    default=htn_options,
)

# --- BP Category ---
bp_options = df["BP_Category"].dropna().unique().tolist()
selected_bp = st.sidebar.multiselect(
    "Blood Pressure Category",
    options=bp_options,
    default=bp_options,
)

# --- Smoking Status ---
smoking_options = df["Smoking_Status"].dropna().unique().tolist()
selected_smoking = st.sidebar.multiselect(
    "Smoking Status",
    options=smoking_options,
    default=smoking_options,
)

# --- Apply Filters Button ---
filtered_df = df[
    (df["Age"] >= age_range[0])
    & (df["Age"] <= age_range[1])
    & (df["Gender"].isin(selected_genders))
    & (df["Hypertension"].isin(selected_htn))
    & (df["BP_Category"].isin(selected_bp))
    & (df["Smoking_Status"].isin(selected_smoking))
]

st.sidebar.markdown("---")
st.sidebar.write(f"**Matching patients:** {len(filtered_df):,} of {len(df):,}")

if filtered_df.empty:
    st.warning(
        "No patients match these filters. Please adjust the filters in the sidebar."
    )
    st.stop()

if (
    st.query_params.get("eda_q") in ("q1", "q2", "q3", "q4")
    and "section" not in st.query_params
    and "section" not in st.session_state
):
    st.session_state["section"] = "EDA"

tab_overview, tab_exploration, tab_eda = st.tabs(
    ["Data Overview", "Interactive Exploration", "EDA"],
    key="section",
    bind="query-params",
)

with tab_overview:
    if tab_overview.open is not False:
        show_overview(filtered_df)

with tab_exploration:
    if tab_exploration.open is not False:
        show_exploration(filtered_df, selected_numerical, selected_categorical)

with tab_eda:
    if tab_eda.open is not False:
        show_eda(filtered_df)
