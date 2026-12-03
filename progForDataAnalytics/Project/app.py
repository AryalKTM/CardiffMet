import streamlit as st
from utils.data_loader import get_variables, load_data
from utils.eda import show_eda
from utils.exploration import show_exploration
from utils.overview import show_overview
from utils.stats import get_category_order

st.set_page_config(
    page_title="Hypertension Risk Analytics - CMP7005",
    layout="wide",
)

# Small custom CSS for clean spacing and modern cards
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        padding: 8px 16px;
    }
    [data-testid="stExpander"] {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


@st.dialog("Educational Notice")
def show_educational_notice():
    st.info(
        "This app is only for educational use and shall not be used for "
        "clinical or diagnostic reasons."
    )
    if st.button("I Understand", type="primary"):
        st.rerun()


if "notice_shown" not in st.session_state:
    st.session_state["notice_shown"] = True
    show_educational_notice()

st.sidebar.header("Filter Patients")
st.sidebar.caption("CMP7005 PRAC1 | ST20371880")

min_age = int(df["Age"].min())
max_age = int(df["Age"].max())
age_range = st.sidebar.slider(
    "Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age)
)

gender_options = get_category_order("Gender", df["Gender"].dropna().unique())
selected_genders = st.sidebar.multiselect(
    "Gender",
    options=gender_options,
    default=gender_options,
)

bp_options = get_category_order("BP_Category", df["BP_Category"].dropna().unique())
selected_bp = st.sidebar.multiselect(
    "Blood Pressure Category",
    options=bp_options,
    default=bp_options,
)

smoking_options = get_category_order("Smoking_Status", df["Smoking_Status"].dropna().unique())
selected_smoking = st.sidebar.multiselect(
    "Smoking Status",
    options=smoking_options,
    default=smoking_options,
)

filtered_df = df[
    (df["Age"] >= age_range[0])
    & (df["Age"] <= age_range[1])
    & (df["Gender"].isin(selected_genders))
    & (df["BP_Category"].isin(selected_bp))
    & (df["Smoking_Status"].isin(selected_smoking))
]

st.sidebar.markdown("---")
st.sidebar.metric("Matching Patients", f"{len(filtered_df):,} / {len(df):,}")

if filtered_df.empty:
    st.warning("No patients match these filters. Please adjust the sidebar filters.")
    st.stop()

st.title("Hypertension Risk Analytics")
st.info(
    "This app is only for educational use and shall not be used for "
    "clinical or diagnostic reasons."
)

tab_overview, tab_explore, tab_eda = st.tabs(["Data Overview", "Explore Patterns", "EDA"])

with tab_overview:
    show_overview(filtered_df)

with tab_explore:
    show_exploration(filtered_df, selected_numerical, selected_categorical)

with tab_eda:
    show_eda(filtered_df)
