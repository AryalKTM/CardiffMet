import io

import plotly.express as px
import streamlit as st


def show_overview(df):
    st.subheader("Data Overview")

    total = df.shape[0]
    htn_rate = (df["Hypertension"] == "Yes").mean() * 100
    avg_age = df["Age"].mean()
    female_pct = (df["Gender"] == "Female").mean() * 100
    avg_bmi = df["BMI"].mean()
    avg_sbp = df["Systolic_BP_mmHg"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", f"{total:,}")
    col2.metric("Hypertension Rate", f"{htn_rate:.1f}%")
    col3.metric("Average Age", f"{avg_age:.1f} years")

    col4, col5, col6 = st.columns(3)
    col4.metric("Female", f"{female_pct:.1f}%")
    col5.metric("Average BMI", f"{avg_bmi:.1f}")
    col6.metric("Avg Systolic BP", f"{avg_sbp:.1f} mmHg")

    st.write("")

    st.subheader("Dataframe Preview")
    rows_to_show = st.selectbox(
        "Number of rows to display", [5, 10, 20, 50, 100], index=1
    )
    st.dataframe(df.head(rows_to_show), use_container_width=True)

    st.subheader("Dataset Structure")
    col1, col2 = st.columns(2)
    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])

    with st.expander("View Column Names"):
        st.write(df.columns.tolist())

    categorical_variables = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numerical_variables = df.select_dtypes(include="number").columns.tolist()

    c1, c2 = st.columns(2)
    c1.write(f"**Categorical variables ({len(categorical_variables)}):**")
    c1.write(", ".join(categorical_variables))
    c2.write(f"**Numerical variables ({len(numerical_variables)}):**")
    c2.write(", ".join(numerical_variables))

    with st.expander("View Dataset Information"):
        buffer = io.StringIO()
        df.info(buf=buffer)
        info_text = buffer.getvalue()
        st.text(info_text)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Missing Value Summary")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = (
        missing_pct[missing_pct > 0]
        .reset_index()
        .rename(columns={"index": "Column", 0: "Missing (%)"})
    )
    missing_df.columns = ["Column", "Missing (%)"]

    if missing_df.empty:
        st.success("No missing values detected in the current filtered dataset.")
    else:
        fig_missing = px.bar(
            missing_df,
            x="Column",
            y="Missing (%)",
            title="Percentage of Missing Values per Column",
            color="Missing (%)",
            color_continuous_scale="Reds",
            text="Missing (%)",
        )
        fig_missing.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_missing.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_missing, use_container_width=True)
        st.write(
            "Columns with missing values are shown above. "
            "These are imputed during the data cleaning step."
        )

    st.subheader("Baseline Visualisations")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        bp_counts = df["BP_Category"].value_counts().reset_index()
        bp_counts.columns = ["BP_Category", "Count"]
        fig1 = px.bar(
            bp_counts,
            x="BP_Category",
            y="Count",
            title="Blood Pressure Category Distribution",
            color="BP_Category",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig1.update_layout(showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
        st.write(
            "This bar chart shows the distribution of patients across blood pressure "
            "categories. The largest group indicates the most prevalent BP profile in "
            "the filtered population."
        )

    with chart_col2:
        fig2 = px.histogram(
            df,
            x="Age",
            color="Hypertension",
            nbins=20,
            barmode="overlay",
            opacity=0.75,
            title="Age Distribution by Hypertension Status",
            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
        )
        fig2.update_layout(
            legend_title_text="Hypertension",
            xaxis_title="Age (years)",
            yaxis_title="Patient Count",
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.write(
            "This histogram compares the age distribution of patients with and without "
            "hypertension. Overlapping bars reveal at which age ranges hypertension "
            "becomes more prevalent."
        )

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        bmi_htn = (
            df.groupby("BMI_Group")["HTN"]
            .mean()
            .mul(100)
            .reset_index()
            .rename(columns={"HTN": "Hypertension Rate (%)"})
        )
        order = ["Underweight", "Healthy", "Overweight", "Obese"]
        bmi_htn["BMI_Group"] = (
            bmi_htn["BMI_Group"]
            .astype("category")
            .cat.set_categories(order, ordered=True)
        )
        bmi_htn = bmi_htn.sort_values("BMI_Group")

        fig3 = px.bar(
            bmi_htn,
            x="BMI_Group",
            y="Hypertension Rate (%)",
            title="Hypertension Rate by BMI Group",
            color="Hypertension Rate (%)",
            color_continuous_scale="OrRd",
            text="Hypertension Rate (%)",
        )
        fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)
        st.write(
            "Hypertension rates generally rise with BMI group, illustrating the "
            "clinical association between excess body weight and elevated blood pressure."
        )

    with chart_col4:
        gender_bp = (
            df.groupby(["Gender", "BP_Category"]).size().reset_index(name="Count")
        )
        fig4 = px.bar(
            gender_bp,
            x="BP_Category",
            y="Count",
            color="Gender",
            barmode="group",
            title="BP Category by Gender",
            color_discrete_map={"Female": "#AB63FA", "Male": "#19D3F3"},
        )
        fig4.update_layout(
            xaxis_title="Blood Pressure Category", legend_title_text="Gender"
        )
        st.plotly_chart(fig4, use_container_width=True)
        st.write(
            "Grouped bars allow a direct comparison of blood pressure category "
            "frequencies between male and female patients."
        )
