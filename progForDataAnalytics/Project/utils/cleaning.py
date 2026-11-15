import os

import pandas as pd

DATA_FILE = "data/hypertension_dataset_5000.csv"
CLEANED_DATA_FILE = "data/cleaned_hypertension_data.csv"

number_columns = [
    "Waist_Circumference_cm",
    "Sleep_Hours",
    "Creatinine_mg_dL",
    "Fasting_Glucose_mg_dL",
    "Cholesterol_mg_dL",
]

text_columns = ["Salt_Intake", "Stress_Level"]


def load_data(file_path=DATA_FILE):
    candidate_paths = [
        file_path,
        os.path.join("data", os.path.basename(file_path)),
        os.path.join("..", file_path),
        os.path.join("..", "data", os.path.basename(file_path)),
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return pd.read_csv(p)
    return pd.read_csv(file_path)


def load_cleaned_data(file_path=CLEANED_DATA_FILE):
    candidate_paths = [
        file_path,
        os.path.join("data", os.path.basename(file_path)),
        os.path.join("..", file_path),
        os.path.join("..", "data", os.path.basename(file_path)),
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return pd.read_csv(p)
    return clean_data()


def fill_missing(df):
    df["Alcohol_Consumption"] = df["Alcohol_Consumption"].fillna("None")

    for col in number_columns:
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)

    for col in text_columns:
        most_common = df[col].mode()[0]
        df[col] = df[col].fillna(most_common)

    return df


def make_age_group(age):
    if age < 40:
        return "18-39"
    elif age < 60:
        return "40-59"
    else:
        return "60+"


def make_bmi_group(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Healthy"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def add_new_features(df):
    df["Pulse_Pressure"] = df["Systolic_BP_mmHg"] - df["Diastolic_BP_mmHg"]

    df["Mean_Arterial_Pressure"] = (
        df["Systolic_BP_mmHg"] + 2 * df["Diastolic_BP_mmHg"]
    ) / 3
    df["Mean_Arterial_Pressure"] = df["Mean_Arterial_Pressure"].round(1)

    df["Age_Group"] = df["Age"].apply(make_age_group)
    df["BMI_Group"] = df["BMI"].apply(make_bmi_group)

    df["HTN"] = (df["Hypertension"] == "Yes").astype(int)

    return df


def clean_data(file_path=DATA_FILE):
    df = load_data(file_path)
    df = df.drop_duplicates()
    df = fill_missing(df)
    df = add_new_features(df)
    return df
