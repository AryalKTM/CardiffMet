import streamlit as st
from utils.data_loader import get_variables, load_data
from utils.exploration import show_exploration
from utils.overview import show_overview

st.set_page_config(page_title="Bipashree Aryal - CMP7005", page_icon="🩺", layout="wide")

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
]

st.info(
    "This is an app for Educational purposes only, diagnostic use is strictly prohibited."
)
st.sidebar.header("Hypertension Data")

page = st.sidebar.radio("Select Section", ["Data Overview", "Interactive Exploration"])

st.sidebar.subheader("Filter Population")

min_age = int(df["Age"].min())
max_age = int(df["Age"].max())
age_range = st.sidebar.slider(
    "Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age)
)

st.sidebar.write("**Gender**")
include_female = st.sidebar.checkbox("Female", value=True)
include_male = st.sidebar.checkbox("Male", value=True)

selected_genders = []
if include_female:
    selected_genders.append("Female")
if include_male:
    selected_genders.append("Male")

filtered_df = df[
    (df["Age"] >= age_range[0])
    & (df["Age"] <= age_range[1])
    & (df["Gender"].isin(selected_genders))
]

if filtered_df.empty:
    st.warning(
        "No patients match these filters. Please adjust the filters in the sidebar."
    )
    st.stop()

if page == "Data Overview":
    show_overview(filtered_df)
elif page == "Interactive Exploration":
    show_exploration(filtered_df, selected_numerical, selected_categorical)
