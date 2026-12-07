import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils.eda_helpers import (
    BMI_GROUP_ORDER,
    EXPLANATORY_CONTINUOUS_COLS,
    PALETTE_GENDER,
    PALETTE_PRIMARY,
    format_n_label,
    prepare_eda_dataframe,
    render_cleaning_note,
    render_interpretation_and_limitations,
    render_summary_table,
    summarize_rates,
)

WAIST_TERTILE_ORDER = [
    "Low Waist (T1)",
    "Mid Waist (T2)",
    "High Waist (T3)",
]


def _pearson_and_spearman(x, y):
    """Return (pearson_r, spearman_rho) for two numeric Series."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2 or valid["x"].std() == 0 or valid["y"].std() == 0:
        return np.nan, np.nan
    r = float(valid["x"].corr(valid["y"]))
    rho = float(valid["x"].rank().corr(valid["y"].rank()))
    return r, rho


def _compute_vif_table(df, cols):
    """Compute multivariable VIF for each column using numpy OLS."""
    clean = df[cols].dropna().astype(float)
    rows = []
    if len(clean) <= len(cols):
        for col in cols:
            rows.append({"Variable": col, "R^2 with Others": np.nan, "VIF": np.nan})
        return pd.DataFrame(rows)

    for target in cols:
        others = [c for c in cols if c != target]
        y = clean[target].to_numpy()
        X = clean[others].to_numpy()
        X_design = np.column_stack([np.ones(len(clean)), X])
        coeffs, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
        y_hat = X_design @ coeffs
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        r2 = max(0.0, min(r2, 0.999999))
        vif = 1.0 / (1.0 - r2)
        rows.append(
            {
                "Variable": target,
                "R^2 with Others": round(r2, 3),
                "VIF": round(vif, 2),
            }
        )
    return pd.DataFrame(rows)


def _assign_gender_waist_tertiles(df):
    """Assign sex-specific Waist_Circumference_cm tertiles within each Gender."""
    work = df.copy()

    def _tertile_group(series):
        if series.nunique() < 3 or len(series) < 3:
            return pd.Series(["Mid Waist (T2)"] * len(series), index=series.index)
        ranked = series.rank(method="first")
        return pd.qcut(ranked, q=3, labels=WAIST_TERTILE_ORDER)

    tertiles = work.groupby("Gender", observed=True)["Waist_Circumference_cm"].transform(
        _tertile_group
    )
    work["Waist_Tertile"] = pd.Categorical(
        tertiles, categories=WAIST_TERTILE_ORDER, ordered=True
    )
    return work


def _make_hex_joint_plot(df):
    """
    Build an aggregated 2D hexbin-style joint density plot of BMI vs
    Waist_Circumference_cm faceted by Gender, overlaid with OLS regression lines
    and Pearson/Spearman correlation annotations.
    """
    genders = [g for g in ["Female", "Male"] if g in df["Gender"].unique()]
    if not genders:
        genders = df["Gender"].dropna().unique().tolist()

    fig = make_subplots(
        rows=1,
        cols=max(1, len(genders)),
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=[f"{g} (n={int((df['Gender'] == g).sum()):,})" for g in genders],
        horizontal_spacing=0.07,
    )

    x_all = df["BMI"].to_numpy(dtype=float)
    y_all = df["Waist_Circumference_cm"].to_numpy(dtype=float)
    x_min, x_max = float(np.nanmin(x_all)), float(np.nanmax(x_all))
    y_min, y_max = float(np.nanmin(y_all)), float(np.nanmax(y_all))
    nx, ny = 20, 20

    for idx, gender in enumerate(genders, start=1):
        sub = df[df["Gender"] == gender]
        x = sub["BMI"].to_numpy(dtype=float)
        y = sub["Waist_Circumference_cm"].to_numpy(dtype=float)
        color = PALETTE_GENDER.get(gender, PALETTE_PRIMARY)

        # Aggregate into 2D grid bins (no individual points plotted)
        counts, x_edges, y_edges = np.histogram2d(
            x, y, bins=[nx, ny], range=[[x_min, x_max], [y_min, y_max]]
        )
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        bx, by, bcount = [], [], []
        for i in range(nx):
            for j in range(ny):
                c = int(counts[i, j])
                if c > 0:
                    bx.append(x_centers[i])
                    by.append(y_centers[j])
                    bcount.append(c)

        max_c = max(bcount) if bcount else 1
        marker_sizes = [6 + 16 * np.sqrt(c / max_c) for c in bcount]

        fig.add_trace(
            go.Scatter(
                x=bx,
                y=by,
                mode="markers",
                name=f"{gender} density",
                showlegend=False,
                marker={
                    "symbol": "hexagon",
                    "size": marker_sizes,
                    "color": bcount,
                    "colorscale": "Blues" if gender == "Male" else "Purples",
                    "showscale": (idx == len(genders)),
                    "colorbar": {"title": "Bin n"} if idx == len(genders) else None,
                    "opacity": 0.85,
                    "line": {"width": 0.5, "color": "#444444"},
                },
                customdata=bcount,
                hovertemplate=(
                    f"{gender} bin<br>BMI ~ %{{x:.1f}}<br>"
                    "Waist ~ %{y:.1f} cm<br>Count: %{customdata}<extra></extra>"
                ),
            ),
            row=1,
            col=idx,
        )

        if len(x) >= 2 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(float(x.min()), float(x.max()), 100)
            y_line = slope * x_line + intercept
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"{gender} OLS",
                    line={"color": color if gender != "Female" else "#4b0082", "width": 2.5},
                    showlegend=False,
                ),
                row=1,
                col=idx,
            )

        r, rho = _pearson_and_spearman(sub["BMI"], sub["Waist_Circumference_cm"])
        fig.add_annotation(
            x=0.04,
            y=0.96,
            xref=f"x{'' if idx == 1 else idx} domain",
            yref=f"y{'' if idx == 1 else idx} domain",
            text=f"Pearson r = {r:.3f}<br>Spearman rho = {rho:.3f}",
            showarrow=False,
            align="left",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cccccc",
            borderwidth=1,
        )
        fig.update_xaxes(title_text="BMI (kg/m^2)", row=1, col=idx)

    fig.update_yaxes(title_text="Waist Circumference (cm)", row=1, col=1)
    fig.update_layout(
        title="Aggregated 2D Hexbin Joint Distribution: BMI vs Waist Circumference by Gender",
        height=440,
        margin={"t": 75, "b": 55},
    )
    return fig


def _make_bmi_waist_heatmap(work_df):
    """Build annotated BMI_Group x sex-specific Waist_Tertile hypertension heatmap."""
    summary = summarize_rates(work_df, ["BMI_Group", "Waist_Tertile"], drop_empty=False)
    lookup = {
        (str(row["BMI_Group"]), str(row["Waist_Tertile"])): row
        for _, row in summary.iterrows()
    }

    z_mat = np.full((len(BMI_GROUP_ORDER), len(WAIST_TERTILE_ORDER)), np.nan)
    text_mat = [["" for _ in WAIST_TERTILE_ORDER] for _ in BMI_GROUP_ORDER]
    hover_mat = [["" for _ in WAIST_TERTILE_ORDER] for _ in BMI_GROUP_ORDER]

    for r_i, bg in enumerate(BMI_GROUP_ORDER):
        for c_i, wt in enumerate(WAIST_TERTILE_ORDER):
            row = lookup.get((bg, wt))
            if row is None or int(row["n"]) == 0:
                text_mat[r_i][c_i] = "n=0"
                hover_mat[r_i][c_i] = f"{bg} | {wt}<br>n = 0"
                continue
            z_mat[r_i][c_i] = row["rate_pct"]
            flag = " [n<30]" if not row["reliable"] else ""
            text_mat[r_i][c_i] = f"{row['rate_pct']:.1f}%<br>({format_n_label(row['n'])}{flag})"
            hover_mat[r_i][c_i] = (
                f"BMI: {bg} | {wt}<br>"
                f"Rate: {row['rate_pct']:.1f}% (95% CI: {row['ci_low_pct']:.1f}% - "
                f"{row['ci_high_pct']:.1f}%)<br>"
                f"Cases: {int(row['htn_count'])} / {int(row['n'])}"
            )

    max_z = float(np.nanmax(z_mat)) if not np.all(np.isnan(z_mat)) else 60.0
    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=WAIST_TERTILE_ORDER,
            y=BMI_GROUP_ORDER,
            colorscale="YlOrRd",
            zmin=0,
            zmax=max(65.0, max_z + 5.0),
            colorbar={"title": "HTN Rate (%)"},
            text=text_mat,
            texttemplate="%{text}",
            hovertext=hover_mat,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="Hypertension Rate Across BMI Group and Sex-Specific Waist Tertiles",
        xaxis_title="Waist Circumference Tertile (Computed Within Gender)",
        yaxis_title="BMI Group",
        height=420,
        margin={"t": 70, "b": 60},
    )
    non_empty_summary = summary[summary["n"] > 0].reset_index(drop=True)
    return fig, non_empty_summary


def _make_corr_heatmap(df):
    """Build Pearson correlation heatmap for continuous non-outcome variables."""
    cols = [c for c in EXPLANATORY_CONTINUOUS_COLS if c in df.columns]
    corr = df[cols].corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(),
            x=cols,
            y=cols,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=corr.to_numpy(),
            texttemplate="%{text:.2f}",
            colorbar={"title": "Pearson r"},
        )
    )
    fig.update_layout(
        title="Correlation Matrix of Continuous Non-Outcome Variables",
        height=460,
        margin={"t": 70, "b": 90},
    )
    return fig, cols


def show_q2_page(df):
    """Render Q2: BMI vs Waist Circumference analysis."""
    eda_df, report = prepare_eda_dataframe(df)
    render_cleaning_note(report)

    work_df = _assign_gender_waist_tertiles(eda_df)

    overall_r, overall_rho = _pearson_and_spearman(
        work_df["BMI"], work_df["Waist_Circumference_cm"]
    )
    vif_cols = [c for c in EXPLANATORY_CONTINUOUS_COLS if c in work_df.columns]
    vif_df = _compute_vif_table(work_df, vif_cols)
    bmi_vif = float(vif_df.loc[vif_df["Variable"] == "BMI", "VIF"].iloc[0])
    waist_vif = float(
        vif_df.loc[vif_df["Variable"] == "Waist_Circumference_cm", "VIF"].iloc[0]
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Pearson r", f"{overall_r:.3f}" if not np.isnan(overall_r) else "N/A")
    m2.metric("Overall Spearman rho", f"{overall_rho:.3f}" if not np.isnan(overall_rho) else "N/A")
    m3.metric("BMI VIF", f"{bmi_vif:.2f}" if not np.isnan(bmi_vif) else "N/A")
    m4.metric("Waist VIF", f"{waist_vif:.2f}" if not np.isnan(waist_vif) else "N/A")

    fig_joint = _make_hex_joint_plot(work_df)
    st.plotly_chart(fig_joint, use_container_width=True)
    st.caption(
        "Joint distribution is displayed as aggregated 2D hexagonal density bins "
        "by Gender with OLS regression lines (no individual participant rows plotted)."
    )

    st.markdown("---")
    fig_heat, heat_summary = _make_bmi_waist_heatmap(work_df)
    st.plotly_chart(fig_heat, use_container_width=True)
    render_summary_table(
        heat_summary,
        ["BMI_Group", "Waist_Tertile"],
        title="Hypertension Rate by BMI Group and Sex-Specific Waist Tertile",
    )

    st.markdown("---")
    fig_corr, _ = _make_corr_heatmap(work_df)
    st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("Variance Inflation Factors (continuous non-outcome variables)"):
        st.dataframe(vif_df, use_container_width=True, hide_index=True)

    # Dynamic interpretation logic
    bullets = [
        f"BMI and Waist Circumference show a strong linear and monotonic relationship "
        f"(Pearson r = **{overall_r:.3f}**, Spearman rho = **{overall_rho:.3f}**; "
        f"multivariable VIF = **{bmi_vif:.2f}** for BMI and **{waist_vif:.2f}** for Waist)."
    ]

    within_diffs = []
    for bg in ["Healthy", "Overweight", "Obese"]:
        sub = heat_summary[(heat_summary["BMI_Group"].astype(str) == bg) & (heat_summary["reliable"])]
        t1 = sub[sub["Waist_Tertile"].astype(str) == "Low Waist (T1)"]
        t3 = sub[sub["Waist_Tertile"].astype(str) == "High Waist (T3)"]
        if not t1.empty and not t3.empty:
            diff = float(t3.iloc[0]["rate_pct"] - t1.iloc[0]["rate_pct"])
            within_diffs.append((bg, float(t1.iloc[0]["rate_pct"]), float(t3.iloc[0]["rate_pct"]), diff))

    if within_diffs:
        detail = "; ".join(
            f"{bg}: {r1:.1f}% (T1) vs {r3:.1f}% (T3, {d:+.1f} pp)"
            for bg, r1, r3, d in within_diffs
        )
        rising_count = sum(1 for _, _, _, d in within_diffs if d >= 3.0)
        if rising_count >= 2:
            conclusion = (
                "Hypertension rates continue to rise across waist tertiles within multiple "
                "BMI categories, suggesting waist circumference adds information beyond BMI alone."
            )
        else:
            conclusion = (
                "Within BMI categories, rates change modestly or inconsistently across waist "
                "tertiles, indicating substantial redundancy alongside high collinearity."
            )
        bullets.append(f"{conclusion} ({detail}).")

    render_interpretation_and_limitations(
        bullets,
        extra_limitation=(
            "Waist tertiles are sample-specific cut-offs computed within Gender rather than "
            "clinical waist thresholds, and collinearity (high VIF) means regression models "
            "including both variables simultaneously may have inflated standard errors."
        ),
    )
