"""
Streamlit page: Data Quality Assessment.

Renders completeness, duplicate, outlier, and cardinality reports
for the currently filtered dataset.
"""

import plotly.express as px
import streamlit as st
from utils.quality import (
    cardinality_report,
    completeness_report,
    duplicate_count,
    outlier_summary,
)


def show_quality(df, numerical_variables, categorical_variables):
    st.subheader("Data Quality Assessment")
    st.write(
        "This section evaluates the quality of the filtered dataset across four "
        "dimensions: completeness, duplicates, outliers, and categorical cardinality."
    )

    # ----- Completeness -----
    st.markdown("### Completeness")
    comp = completeness_report(df)
    all_complete = (comp["Missing"] == 0).all()

    if all_complete:
        st.success(
            "All columns are fully populated in the current filtered dataset. "
            "No missing values detected."
        )
    else:
        incomplete = comp[comp["Missing"] > 0].sort_values(
            "Missing (%)", ascending=False
        )
        fig = px.bar(
            incomplete,
            x="Column",
            y="Missing (%)",
            title="Missing Value Rate per Column",
            color="Missing (%)",
            color_continuous_scale="Reds",
            text="Missing (%)",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Full completeness table"):
        st.dataframe(comp, use_container_width=True)

    # ----- Duplicates -----
    st.markdown("### Duplicate Rows")
    n_dupes = duplicate_count(df)
    if n_dupes == 0:
        st.success("No exact duplicate rows found in the filtered dataset.")
    else:
        st.warning(
            f"**{n_dupes}** exact duplicate row(s) detected. "
            "These are removed during the cleaning step."
        )

    # ----- Outliers -----
    st.markdown("### Outlier Summary (IQR method, k = 1.5)")
    out_df = outlier_summary(df, numerical_variables)
    out_df_nonzero = out_df[out_df["Outlier Count"] > 0].sort_values(
        "Outlier (%)", ascending=False
    )

    if out_df_nonzero.empty:
        st.success("No IQR-based outliers detected in any numerical column.")
    else:
        fig2 = px.bar(
            out_df_nonzero,
            x="Column",
            y="Outlier (%)",
            title="Outlier Percentage per Numerical Column",
            color="Outlier (%)",
            color_continuous_scale="Oranges",
            text="Outlier (%)",
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Full outlier table"):
        st.dataframe(out_df, use_container_width=True)
        st.write(
            "Outliers are identified using Tukey fences: "
            "values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR."
        )

    # ----- Cardinality -----
    st.markdown("### Categorical Cardinality")
    card = cardinality_report(df, categorical_variables)
    fig3 = px.bar(
        card,
        x="Column",
        y="Distinct Values",
        title="Distinct Category Count per Categorical Column",
        color="Distinct Values",
        color_continuous_scale="Blues",
        text="Distinct Values",
    )
    fig3.update_traces(textposition="outside")
    fig3.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("Full cardinality table"):
        st.dataframe(card, use_container_width=True)
        st.write(
            "High-cardinality columns may need grouping before modelling. "
            "Low-cardinality columns are well-suited for group comparisons."
        )
