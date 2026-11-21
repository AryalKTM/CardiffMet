import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.stats import (
    describe_correlation,
    pearson_r,
    summary_stats,
    top_correlated_pairs,
)


def _kde_line(series, n_points=300):
    """
    Compute a Gaussian KDE curve using only numpy.

    Returns x and y arrays suitable for a Plotly line trace.
    """
    data = series.dropna().to_numpy(dtype=float)
    n = len(data)
    if n < 2:
        return np.array([]), np.array([])

    # Silverman's rule-of-thumb bandwidth
    std = data.std(ddof=1)
    bw = 1.06 * std * n ** (-1 / 5)

    x = np.linspace(data.min(), data.max(), n_points)
    # Vectorised Gaussian kernel: shape (n_points, n)
    z = (x[:, None] - data[None, :]) / bw
    y = np.exp(-0.5 * z**2).mean(axis=1) / (bw * np.sqrt(2 * np.pi))
    return x, y


def _descriptive_stats_panel(series, label):
    """Render a full descriptive statistics panel beneath a numerical chart."""
    stats = summary_stats(series.dropna())

    with st.expander(f"Descriptive statistics for {label}"):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", stats["mean"])
        col2.metric("Median", stats["median"])
        col3.metric("Std Dev", stats["std"])
        col4.metric("IQR", stats["iqr"])

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Min", stats["min"])
        col6.metric("Max", stats["max"])
        col7.metric("Skewness", stats["skewness"])
        col8.metric("Kurtosis", stats["kurtosis"])

        st.write(
            f"IQR-based outlier count (Tukey fences): **{stats['n_outliers']}** observation(s)"
        )


def _show_univariate(filtered_df, numerical_variables, categorical_variables):
    st.subheader("Univariate Exploration")

    var_type = st.radio(
        "Select Variable Type", ["Numerical Variable", "Categorical Variable"]
    )

    if var_type == "Numerical Variable":
        variable = st.selectbox("Select Numerical Variable", numerical_variables)

        col_opt1, col_opt2 = st.columns(2)
        nbins = col_opt1.slider(
            "Number of bins", min_value=5, max_value=100, value=20, step=5
        )
        show_kde = col_opt2.checkbox("Overlay KDE curve", value=False)

        series = filtered_df[variable].dropna()

        if show_kde:
            x_kde, y_kde = _kde_line(series)

            # Histogram (count-based, converted to density for overlay)
            fig = go.Figure()
            fig.add_trace(
                go.Histogram(
                    x=series,
                    nbinsx=nbins,
                    histnorm="probability density",
                    name=variable,
                    marker_color="#636EFA",
                    opacity=0.65,
                )
            )
            if len(x_kde) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=x_kde,
                        y=y_kde,
                        mode="lines",
                        name="KDE",
                        line=dict(color="#EF553B", width=2),
                    )
                )
            fig.update_layout(
                title=f"Distribution of {variable} with KDE",
                xaxis_title=variable,
                yaxis_title="Density",
                bargap=0.05,
                legend_title_text="",
            )
        else:
            fig = px.histogram(
                filtered_df,
                x=variable,
                nbins=nbins,
                title=f"Distribution of {variable}",
                color_discrete_sequence=["#636EFA"],
            )
            fig.update_layout(
                xaxis_title=variable,
                yaxis_title="Patient Count",
                bargap=0.05,
            )

        st.plotly_chart(fig, use_container_width=True)
        _descriptive_stats_panel(filtered_df[variable], variable)
        st.write(
            f"The histogram above shows the frequency distribution of **{variable}** "
            "across the filtered patient group. Adjust the bin count to reveal finer "
            "or coarser patterns. The KDE overlay adds a smoothed density estimate."
        )

    else:
        variable = st.selectbox("Select Categorical Variable", categorical_variables)

        chart_type = st.radio(
            "Chart type",
            ["Bar chart", "Pie chart"],
            horizontal=True,
        )

        counts = filtered_df[variable].value_counts().reset_index()
        counts.columns = [variable, "Count"]

        if chart_type == "Bar chart":
            fig = px.bar(
                counts,
                x=variable,
                y="Count",
                title=f"Distribution of {variable}",
                color=variable,
                color_discrete_sequence=px.colors.qualitative.Safe,
                text="Count",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, yaxis_title="Patient Count")
        else:
            fig = px.pie(
                counts,
                names=variable,
                values="Count",
                title=f"Distribution of {variable}",
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig.update_traces(textinfo="percent+label")

        st.plotly_chart(fig, use_container_width=True)
        total_cats = counts["Count"].sum()
        st.write(
            f"**{variable}** has **{len(counts)}** distinct categories across "
            f"**{total_cats:,}** patients in the filtered group."
        )
        st.write(
            f"This chart displays the count of patients in each **{variable}** category. "
            "Switch to a pie chart for a proportional view."
        )


def _show_bivariate(filtered_df, numerical_variables, categorical_variables):
    st.subheader("Bivariate Exploration")

    bivariate_type = st.radio(
        "Select Bivariate Comparison",
        [
            "Numerical vs Numerical",
            "Population Group vs Hypertension Outcome",
        ],
    )

    if bivariate_type == "Numerical vs Numerical":
        col1, col2 = st.columns(2)
        x_variable = col1.selectbox("Select X Variable", numerical_variables, index=0)
        y_variable = col2.selectbox(
            "Select Y Variable",
            numerical_variables,
            index=1 if len(numerical_variables) > 1 else 0,
        )

        col3, col4 = st.columns(2)
        trendline = col3.selectbox(
            "Trendline",
            ["None", "OLS (linear)", "LOWESS (smoothed)"],
        )
        colour_by = col4.selectbox(
            "Colour by",
            ["None", "Hypertension", "Gender", "Age_Group", "BMI_Group"],
        )

        trendline_map = {
            "None": None,
            "OLS (linear)": "ols",
            "LOWESS (smoothed)": "lowess",
        }

        fig = px.scatter(
            filtered_df,
            x=x_variable,
            y=y_variable,
            color=colour_by if colour_by != "None" else None,
            trendline=trendline_map[trendline],
            title=f"{x_variable} vs {y_variable}",
            opacity=0.6,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(
            xaxis_title=x_variable,
            yaxis_title=y_variable,
        )
        st.plotly_chart(fig, use_container_width=True)

        r = pearson_r(filtered_df, x_variable, y_variable)
        c1, c2 = st.columns(2)
        c1.metric("Pearson Correlation", f"{r:.3f}")
        c2.metric("Patients Plotted", f"{len(filtered_df):,}")
        st.write(
            f"This scatter plot shows the relationship between **{x_variable}** and "
            f"**{y_variable}**. The Pearson r is **{r:.3f}**, indicating a "
            f"**{describe_correlation(r)}** linear association."
        )

    else:
        category = st.selectbox("Select Categorical Variable", categorical_variables)

        display_mode = st.radio(
            "Display mode",
            ["Percentage with hypertension", "Raw counts by outcome"],
            horizontal=True,
        )

        if display_mode == "Percentage with hypertension":
            percentage_table = (
                pd.crosstab(
                    filtered_df[category],
                    filtered_df["Hypertension"],
                    normalize="index",
                )
                * 100
            )
            percentage_df = percentage_table.reset_index()

            if "Yes" not in percentage_df.columns:
                percentage_df["Yes"] = 0.0

            fig = px.bar(
                percentage_df,
                x=category,
                y="Yes",
                title=f"Hypertension Percentage by {category}",
                color="Yes",
                color_continuous_scale="Reds",
                text="Yes",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(
                yaxis_title="Hypertension (%)",
                coloraxis_showscale=False,
            )
        else:
            grouped = (
                filtered_df.groupby([category, "Hypertension"])
                .size()
                .reset_index(name="Count")
            )
            fig = px.bar(
                grouped,
                x=category,
                y="Count",
                color="Hypertension",
                barmode="group",
                title=f"Patient Count by {category} and Hypertension Status",
                color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
            )
            fig.update_layout(legend_title_text="Hypertension")

        st.plotly_chart(fig, use_container_width=True)
        st.write(
            f"This chart compares hypertension outcomes across **{category}** groups. "
            "Switch between percentage and raw count modes to adjust the perspective."
        )


def _show_multivariate(filtered_df, numerical_variables, categorical_variables):
    st.subheader("Multivariate Exploration")

    multi_type = st.radio(
        "Select Multivariate View",
        ["Scatter with colour and size", "Correlation heatmap"],
    )

    if multi_type == "Scatter with colour and size":
        col1, col2 = st.columns(2)
        x_variable = col1.selectbox(
            "Select X Variable",
            numerical_variables,
            index=0,
            key="mv_x",
        )
        y_variable = col2.selectbox(
            "Select Y Variable",
            numerical_variables,
            index=1 if len(numerical_variables) > 1 else 0,
            key="mv_y",
        )

        col3, col4 = st.columns(2)
        colour_by = col3.selectbox(
            "Colour by",
            ["Hypertension", "Gender", "Age_Group", "BMI_Group"],
            key="mv_colour",
        )
        size_by_options = ["None"] + numerical_variables
        size_by = col4.selectbox(
            "Size by",
            size_by_options,
            key="mv_size",
        )

        fig = px.scatter(
            filtered_df,
            x=x_variable,
            y=y_variable,
            color=colour_by,
            size=size_by if size_by != "None" else None,
            title=f"{x_variable} vs {y_variable} coloured by {colour_by}",
            opacity=0.65,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(
            xaxis_title=x_variable,
            yaxis_title=y_variable,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.write(
            f"Each point represents one patient, coloured by **{colour_by}**"
            + (f" and sized by **{size_by}**" if size_by != "None" else "")
            + f". This reveals how {x_variable} and {y_variable} interact "
            "across different patient subgroups."
        )

    else:
        selected_cols = st.multiselect(
            "Select variables for correlation heatmap",
            numerical_variables,
            default=numerical_variables[:6]
            if len(numerical_variables) >= 6
            else numerical_variables,
        )

        if len(selected_cols) < 2:
            st.info("Please select at least two variables to compute correlations.")
        else:
            corr = filtered_df[selected_cols].corr().round(2)
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pearson Correlation Heatmap",
            )
            fig.update_layout(
                xaxis_title="",
                yaxis_title="",
                coloraxis_colorbar_title="r",
            )
            st.plotly_chart(fig, use_container_width=True)

            top_pairs = top_correlated_pairs(filtered_df, selected_cols, n=5)
            with st.expander("Top correlated variable pairs"):
                st.dataframe(top_pairs, use_container_width=True)
                if not top_pairs.empty:
                    best = top_pairs.iloc[0]
                    st.write(
                        f"The strongest pairwise correlation is between "
                        f"**{best['Variable A']}** and **{best['Variable B']}** "
                        f"(r = **{best['Pearson r']:.3f}**)."
                    )
            st.write(
                "Values near +1 indicate a strong positive relationship, near -1 a strong "
                "negative relationship, and near 0 little to no linear association."
            )


def show_exploration(filtered_df, numerical_variables, categorical_variables):
    st.subheader("Interactive Exploration")

    analysis_type = st.radio(
        "Choose Analysis Type",
        [
            "Univariate",
            "Bivariate",
            "Multivariate",
        ],
    )

    st.write("")

    if analysis_type == "Univariate":
        _show_univariate(filtered_df, numerical_variables, categorical_variables)
    elif analysis_type == "Bivariate":
        _show_bivariate(filtered_df, numerical_variables, categorical_variables)
    elif analysis_type == "Multivariate":
        _show_multivariate(filtered_df, numerical_variables, categorical_variables)
