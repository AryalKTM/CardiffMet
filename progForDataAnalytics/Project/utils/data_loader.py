import streamlit as st

from utils.cleaning import load_cleaned_data


@st.cache_data
def load_data():
    return load_cleaned_data()


def get_variables(df):
    categorical_variables = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_variables = df.select_dtypes(
        include="number"
    ).columns.tolist()

    return categorical_variables, numerical_variables
