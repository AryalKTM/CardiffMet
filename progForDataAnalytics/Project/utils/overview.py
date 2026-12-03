import pandas as pd
import plotly.express as px
import streamlit as st
from utils.stats import get_category_order

BP_COLORS = {
    "Normal": "#2a9d8f",
    "Elevated": "#e9c46a",
    "Stage 1 Hypertension": "#f4a261",
    "Stage 2 Hypertension": "#e76f51",
}


def show_overview(df):
    """Render Section 1: Data Overview."""
    st.subheader("Patient Population Overview")
    st.write("A snapshot of the selected patient group, baseline blood pressure levels, and key demographics.")

    total = len(df)
    htn_rate = df["HTN"].mean() * 100
    avg_age = df["Age"].mean()
    female_pct = (df["Gender"] == "Female").mean() * 100
    avg_bmi = df["BMI"].mean()
    avg_sbp = df["Systolic_BP_mmHg"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", f"{total:,}")
    col2.metric("Hypertension Rate", f"{htn_rate:.1f}%")
    col3.metric("Average Age", f"{avg_age:.1f} years")

    col4, col5, col6 = st.columns(3)
    col4.metric("Female Patients", f"{female_pct:.1f}%")
    col5.metric("Average BMI", f"{avg_bmi:.1f}")
    col6.metric("Avg Systolic BP", f"{avg_sbp:.1f} mmHg")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        bp_order = get_category_order("BP_Category", df["BP_Category"].unique())
        bp_counts = df["BP_Category"].value_counts().reindex(bp_order).fillna(0).reset_index()
        bp_counts.columns = ["BP_Category", "Count"]
        bp_counts["Share (%)"] = (bp_counts["Count"] / total * 100).round(1)
        bp_counts["Label"] = [
            f"{int(cnt):,} ({pct:.1f}%)"
            for cnt, pct in zip(bp_counts["Count"], bp_counts["Share (%)"])
        ]

        fig1 = px.bar(
            bp_counts,
            x="BP_Category",
            y="Count",
            color="BP_Category",
            color_discrete_map=BP_COLORS,
            text="Label",
            title="Blood Pressure Category Distribution",
        )
        fig1.update_traces(textposition="outside")
        fig1.update_layout(
            showlegend=False,
            xaxis_title="Blood Pressure Category",
            yaxis_title="Number of Patients",
            yaxis_range=[0, bp_counts["Count"].max() * 1.18 if not bp_counts.empty else 10],
        )
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        age_order = get_category_order("Age_Group", df["Age_Group"].unique())
        age_rates = (
            df.groupby("Age_Group")["HTN"]
            .agg(Rate="mean", Patients="count")
            .reindex(age_order)
            .dropna()
            .reset_index()
        )
        age_rates["Rate (%)"] = (age_rates["Rate"] * 100).round(1)

        fig2 = px.bar(
            age_rates,
            x="Age_Group",
            y="Rate (%)",
            text="Rate (%)",
            hover_data=["Patients"],
            title="Hypertension Rate by Age Group",
            color_discrete_sequence=["#264653"],
        )
        fig2.add_hline(
            y=htn_rate,
            line_dash="dash",
            line_color="#e76f51",
            annotation_text=f"Overall: {htn_rate:.1f}%",
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(
            xaxis_title="Age Group (years)",
            yaxis_title="Hypertension Rate (%)",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        bmi_order = get_category_order("BMI_Group", df["BMI_Group"].unique())
        bmi_rates = (
            df.groupby("BMI_Group")["HTN"]
            .agg(Rate="mean", Patients="count")
            .reindex(bmi_order)
            .dropna()
            .reset_index()
        )
        bmi_rates["Rate (%)"] = (bmi_rates["Rate"] * 100).round(1)

        fig3 = px.bar(
            bmi_rates,
            x="BMI_Group",
            y="Rate (%)",
            text="Rate (%)",
            hover_data=["Patients"],
            title="Hypertension Rate by BMI Group",
            color="Rate (%)",
            color_continuous_scale="OrRd",
        )
        fig3.add_hline(
            y=htn_rate,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"Overall: {htn_rate:.1f}%",
        )
        fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig3.update_layout(
            coloraxis_showscale=False,
            xaxis_title="BMI Category",
            yaxis_title="Hypertension Rate (%)",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        bp_order = get_category_order("BP_Category", df["BP_Category"].unique())
        gender_bp = (
            pd.crosstab(df["BP_Category"], df["Gender"], normalize="columns")
            .mul(100)
            .round(1)
            .reindex(bp_order)
            .reset_index()
            .melt(id_vars="BP_Category", var_name="Gender", value_name="Percentage (%)")
        )

        fig4 = px.bar(
            gender_bp,
            x="BP_Category",
            y="Percentage (%)",
            color="Gender",
            barmode="group",
            text="Percentage (%)",
            title="Blood Pressure Profile by Gender (% Within Gender)",
            color_discrete_map={"Female": "#6d597a", "Male": "#2a9d8f"},
        )
        fig4.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig4.update_layout(
            xaxis_title="Blood Pressure Category",
            yaxis_title="Share of Gender (%)",
            yaxis_range=[0, 80],
        )
        st.plotly_chart(fig4, use_container_width=True)

    with st.expander("Data Quality Decisions & Summary Statistics"):
        st.markdown(
            "**How the dataset was prepared:**\n"
            "- Duplicate rows were removed and missing numeric/text fields were filled with the median/mode.\n"
            "- Missing `Alcohol_Consumption` entries (27% of raw records) were coded as `'None'`.\n"
            "- New clinical features were created: `Pulse_Pressure` (`Systolic - Diastolic`), "
            "`Mean_Arterial_Pressure`, `Age_Group`, and `BMI_Group`.\n"
            "- Original measurement units were kept (no scaling) so figures remain easy to read clinically.\n"
            "- Blood pressure variables directly define hypertension, so they are kept separate from risk factors."
        )
        num_cols = [
            "Age", "BMI", "Waist_Circumference_cm", "Sleep_Hours",
            "Systolic_BP_mmHg", "Diastolic_BP_mmHg", "Pulse_Pressure",
            "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Creatinine_mg_dL",
        ]
        available_cols = [c for c in num_cols if c in df.columns]
        st.dataframe(df[available_cols].describe().round(2).T, use_container_width=True)
