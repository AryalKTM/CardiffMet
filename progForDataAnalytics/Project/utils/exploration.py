import pandas as pd
import plotly.express as px
import streamlit as st
from utils.stats import (
    describe_correlation,
    format_label,
    get_category_order,
    top_correlated_pairs,
)

HTN_COLORS = {"No": "#2a9d8f", "Yes": "#e76f51"}
BP_COLUMNS = {
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
    "Pulse_Pressure",
    "Mean_Arterial_Pressure",
}


def _show_risk_factor_rates(df, categorical_variables):
    choices = [
        c for c in categorical_variables
        if c not in ("Hypertension", "BP_Category")
    ]
    default_idx = choices.index("Salt_Intake") if "Salt_Intake" in choices else 0

    col1, col2 = st.columns([2, 1])
    factor = col1.selectbox(
        "Select a Risk Factor",
        choices,
        index=default_idx,
        format_func=format_label,
        key="exp_factor",
    )
    view_mode = col2.radio(
        "Show",
        ["Hypertension Rate (%)", "Patient Counts"],
        horizontal=True,
        key="exp_rate_mode",
    )

    label = format_label(factor)
    order = get_category_order(factor, df[factor].unique())
    overall_rate = df["HTN"].mean() * 100

    summary = (
        df.groupby(factor)
        .agg(Patients=("HTN", "count"), HTN_Cases=("HTN", "sum"), Rate=("HTN", "mean"))
        .reindex(order)
        .dropna()
        .reset_index()
    )
    summary["Hypertension Rate (%)"] = (summary["Rate"] * 100).round(1)
    summary["Patients"] = summary["Patients"].astype(int)
    summary["HTN_Cases"] = summary["HTN_Cases"].astype(int)

    if view_mode == "Hypertension Rate (%)":
        fig = px.bar(
            summary,
            x=factor,
            y="Hypertension Rate (%)",
            text="Hypertension Rate (%)",
            hover_data=["Patients", "HTN_Cases"],
            color="Hypertension Rate (%)",
            color_continuous_scale="OrRd",
            title=f"Hypertension Rate by {label}",
        )
        fig.add_hline(
            y=overall_rate,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"Overall: {overall_rate:.1f}%",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(
            coloraxis_showscale=False,
            xaxis_title=label,
            yaxis_title="Hypertension Rate (%)",
            yaxis_range=[0, 100],
        )
    else:
        counts = (
            df.groupby([factor, "Hypertension"])
            .size()
            .reset_index(name="Patients")
        )
        fig = px.bar(
            counts,
            x=factor,
            y="Patients",
            color="Hypertension",
            barmode="group",
            category_orders={factor: order, "Hypertension": ["No", "Yes"]},
            color_discrete_map=HTN_COLORS,
            title=f"Patient Counts by {label} and Hypertension Status",
        )
        fig.update_layout(xaxis_title=label, yaxis_title="Number of Patients")

    st.plotly_chart(fig, use_container_width=True)

    if not summary.empty:
        highest = summary.sort_values("Hypertension Rate (%)", ascending=False).iloc[0]
        lowest = summary.sort_values("Hypertension Rate (%)", ascending=True).iloc[0]
        st.write(
            f"In this group, **{highest[factor]}** has the highest rate "
            f"(**{highest['Hypertension Rate (%)']:.1f}%**, n={highest['Patients']:,}) and "
            f"**{lowest[factor]}** has the lowest (**{lowest['Hypertension Rate (%)']:.1f}%**, "
            f"n={lowest['Patients']:,})."
        )

    with st.expander("View Data Table"):
        table = summary[[factor, "Patients", "HTN_Cases", "Hypertension Rate (%)"]].rename(
            columns={factor: label, "HTN_Cases": "HTN Cases"}
        )
        st.dataframe(table, use_container_width=True, hide_index=True)


def _show_clinical_measurements(df, numerical_variables):
    default_idx = numerical_variables.index("BMI") if "BMI" in numerical_variables else 0
    col_name = st.selectbox(
        "Select Measurement or Blood Test",
        numerical_variables,
        index=default_idx,
        format_func=format_label,
        key="exp_num_col",
    )
    label = format_label(col_name)

    fig = px.box(
        df,
        x="Hypertension",
        y=col_name,
        color="Hypertension",
        category_orders={"Hypertension": ["No", "Yes"]},
        color_discrete_map=HTN_COLORS,
        title=f"{label}: Patients With vs Without Hypertension",
    )
    fig.update_layout(showlegend=False, xaxis_title="Hypertension Status", yaxis_title=label)
    st.plotly_chart(fig, use_container_width=True)

    stats_table = (
        df.groupby("Hypertension")[col_name]
        .agg(Patients="count", Median="median", Mean="mean", Min="min", Max="max")
        .reindex(["No", "Yes"])
        .round(2)
        .reset_index()
    )
    st.dataframe(stats_table, use_container_width=True, hide_index=True)

    if col_name in BP_COLUMNS:
        st.caption(
            "Note: Blood pressure values directly define hypertension, so this reflects the "
            "clinical cut-offs rather than an independent risk factor."
        )


def _show_compare_two_factors(df, numerical_variables, categorical_variables):
    compare_type = st.radio(
        "Comparison Type",
        ["Two Patient Groups (e.g. Salt × Activity)", "Numeric Correlations"],
        horizontal=True,
        key="exp_two_type",
    )

    if compare_type == "Two Patient Groups (e.g. Salt × Activity)":
        cat_choices = [
            c for c in categorical_variables
            if c not in ("Hypertension", "BP_Category")
        ]
        c1, c2, c3 = st.columns([2, 2, 1])
        factor_x = c1.selectbox(
            "Main Factor (X-axis)",
            cat_choices,
            index=cat_choices.index("Salt_Intake") if "Salt_Intake" in cat_choices else 0,
            format_func=format_label,
            key="exp_fx",
        )
        group_options = [c for c in cat_choices if c != factor_x]
        default_grp = (
            group_options.index("Physical_Activity")
            if "Physical_Activity" in group_options
            else 0
        )
        factor_color = c2.selectbox(
            "Split / Group By",
            group_options,
            index=default_grp,
            format_func=format_label,
            key="exp_fc",
        )
        chart_style = c3.radio("Chart", ["Grouped Bars", "Heatmap"], key="exp_two_style")

        order_x = get_category_order(factor_x, df[factor_x].unique())
        order_c = get_category_order(factor_color, df[factor_color].unique())

        grouped = (
            df.groupby([factor_x, factor_color])
            .agg(Rate=("HTN", "mean"), Patients=("HTN", "count"))
            .reset_index()
        )
        grouped["Hypertension Rate (%)"] = (grouped["Rate"] * 100).round(1)

        if chart_style == "Grouped Bars":
            fig = px.bar(
                grouped,
                x=factor_x,
                y="Hypertension Rate (%)",
                color=factor_color,
                barmode="group",
                text="Hypertension Rate (%)",
                hover_data=["Patients"],
                category_orders={factor_x: order_x, factor_color: order_c},
                color_discrete_sequence=px.colors.qualitative.Set2,
                title=f"Hypertension Rate by {format_label(factor_x)} and {format_label(factor_color)}",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(
                xaxis_title=format_label(factor_x),
                yaxis_title="Hypertension Rate (%)",
                yaxis_range=[0, 100],
                legend_title_text=format_label(factor_color),
            )
        else:
            pivot = (
                grouped.pivot(index=factor_color, columns=factor_x, values="Hypertension Rate (%)")
                .reindex(index=order_c, columns=order_x)
            )
            fig = px.imshow(
                pivot,
                text_auto=".1f",
                color_continuous_scale="OrRd",
                zmin=0,
                zmax=80,
                title=f"Hypertension Rate (%) — {format_label(factor_x)} vs {format_label(factor_color)}",
            )
            fig.update_layout(
                xaxis_title=format_label(factor_x),
                yaxis_title=format_label(factor_color),
                coloraxis_colorbar_title="Rate (%)",
            )

        st.plotly_chart(fig, use_container_width=True)

        small_groups = grouped[grouped["Patients"] < 30]
        if not small_groups.empty:
            st.caption(
                f"Note: {len(small_groups)} subgroup(s) have fewer than 30 patients — "
                "hover over bars to check group sizes."
            )

    else:
        non_bp_nums = [c for c in numerical_variables if c not in BP_COLUMNS]
        selected_cols = st.multiselect(
            "Select Numeric Measurements",
            numerical_variables,
            default=non_bp_nums,
            format_func=format_label,
            key="exp_corr_select",
        )
        if len(selected_cols) < 2:
            st.info("Select at least two numeric columns to view correlations.")
            return

        corr = df[selected_cols].corr().round(2)
        corr.index = [format_label(c) for c in corr.index]
        corr.columns = [format_label(c) for c in corr.columns]

        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Between Numeric Measurements (Pearson r)",
        )
        fig.update_layout(coloraxis_colorbar_title="r")
        st.plotly_chart(fig, use_container_width=True)

        top_pairs = top_correlated_pairs(df, selected_cols, n=5)
        if not top_pairs.empty:
            best = top_pairs.iloc[0]
            r_val = best["Pearson r"]
            st.write(
                f"Strongest link in this selection: **{format_label(best['Variable A'])}** and "
                f"**{format_label(best['Variable B'])}** (r = **{r_val:.2f}**, "
                f"{describe_correlation(r_val)})."
            )


def show_exploration(filtered_df, numerical_variables, categorical_variables):
    """Render Section 2: Explore Patterns."""
    st.subheader("Explore Hypertension Patterns")
    st.write("Choose a view below to examine risk factors, clinical measurements, or two-factor comparisons.")

    mode = st.radio(
        "What would you like to explore?",
        ["Risk Factor Rates", "Clinical Measurements", "Compare Two Factors"],
        horizontal=True,
        key="exp_mode",
    )

    st.markdown("---")
    if mode == "Risk Factor Rates":
        _show_risk_factor_rates(filtered_df, categorical_variables)
    elif mode == "Clinical Measurements":
        _show_clinical_measurements(filtered_df, numerical_variables)
    else:
        _show_compare_two_factors(filtered_df, numerical_variables, categorical_variables)
