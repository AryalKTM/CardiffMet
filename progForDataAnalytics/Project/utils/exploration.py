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


def _ols_line(x_vals, y_vals, n_points=200):
    """Return (x, y) for an OLS trendline computed with numpy.polyfit."""
    mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
    x_clean, y_clean = x_vals[mask], y_vals[mask]
    if len(x_clean) < 2:
        return np.array([]), np.array([])
    coeffs = np.polyfit(x_clean, y_clean, 1)
    x_line = np.linspace(x_clean.min(), x_clean.max(), n_points)
    y_line = np.polyval(coeffs, x_line)
    return x_line, y_line


def _lowess_line(x_vals, y_vals, frac=0.3, n_points=200):
    """
    Pure-numpy LOWESS smoother (no statsmodels required).

    Uses a tricube kernel with a fraction-based bandwidth.
    """
    mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
    x_clean, y_clean = x_vals[mask], y_vals[mask]
    if len(x_clean) < 4:
        return np.array([]), np.array([])

    sort_idx = np.argsort(x_clean)
    x_s, y_s = x_clean[sort_idx], y_clean[sort_idx]
    n = len(x_s)
    half_window = max(int(np.ceil(frac * n / 2)), 2)

    smoothed = np.empty(n)
    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        x_w, y_w = x_s[lo:hi], y_s[lo:hi]
        d = np.abs(x_w - x_s[i])
        max_d = d.max() if d.max() > 0 else 1.0
        u = d / max_d
        weights = (1 - u**3) ** 3  # tricube
        weights = np.maximum(weights, 0)
        w_sum = weights.sum()
        if w_sum == 0:
            smoothed[i] = y_s[i]
            continue
        # Weighted linear fit
        wx = (weights * x_w).sum() / w_sum
        wy = (weights * y_w).sum() / w_sum
        num = (weights * (x_w - wx) * (y_w - wy)).sum()
        den = (weights * (x_w - wx) ** 2).sum()
        slope = num / den if den != 0 else 0.0
        smoothed[i] = wy + slope * (x_s[i] - wx)

    # Interpolate to a fixed number of output points
    x_out = np.linspace(x_s.min(), x_s.max(), n_points)
    y_out = np.interp(x_out, x_s, smoothed)
    return x_out, y_out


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
                        line={"color": "#EF553B", "width": 2},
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

        # Build the base scatter using px (handles colour grouping cleanly)
        fig = px.scatter(
            filtered_df,
            x=x_variable,
            y=y_variable,
            color=colour_by if colour_by != "None" else None,
            title=f"{x_variable} vs {y_variable}",
            opacity=0.6,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(
            xaxis_title=x_variable,
            yaxis_title=y_variable,
        )

        # Add trendline manually — no statsmodels dependency
        if trendline != "None":
            x_vals = filtered_df[x_variable].to_numpy(dtype=float)
            y_vals = filtered_df[y_variable].to_numpy(dtype=float)

            if trendline == "OLS (linear)":
                x_line, y_line = _ols_line(x_vals, y_vals)
                line_name = "OLS"
            else:
                x_line, y_line = _lowess_line(x_vals, y_vals)
                line_name = "LOWESS"

            if len(x_line) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name=line_name,
                        line={"color": "#000000", "width": 2, "dash": "dash"},
                    )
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
