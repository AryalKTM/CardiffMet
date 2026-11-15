import io

import plotly.express as px
import streamlit as st


def show_overview(df):
    st.subheader("Data Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Patients", f"{df.shape[0]:,}")
    htn_rate = (df["Hypertension"] == "Yes").mean() * 100
    col2.metric("Hypertension Rate", f"{htn_rate:.1f}%")
    col3.metric("Average Age", f"{df['Age'].mean():.1f} years")
    female_pct = (df["Gender"] == "Female").mean() * 100
    col4.metric("Female", f"{female_pct:.1f}%")

    st.write("")

    st.subheader("Dataframe Preview")
    rows_to_show = st.selectbox(
        "Number of rows to display",
        [5, 10, 20, 50, 100],
        index=1
    )
    st.dataframe(
        df.head(rows_to_show),
        use_container_width=True
    )

    st.subheader("Dataset Structure")
    col1, col2 = st.columns(2)
    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])

    with st.expander("View Column Names"):
        st.write(df.columns.tolist())

    categorical_variables = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numerical_variables = df.select_dtypes(
        include="number"
    ).columns.tolist()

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
    st.dataframe(
        df.describe().T,
        use_container_width=True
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
            title="Blood Pressure Category Distribution"
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.write("This bar chart shows the distribution of patients across blood pressure categories.")

    with chart_col2:
        fig2 = px.histogram(
            df,
            x="Age",
            color="Hypertension",
            nbins=20,
            title="Age Distribution by Hypertension Status"
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.write("This histogram shows how patient age is distributed, comparing those with and without hypertension.")
