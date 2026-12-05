import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils.eda_helpers import (
    AGE_GROUP_ORDER,
    LOW_N_THRESHOLD,
    PALETTE_AGE_GROUP,
    PALETTE_PRIMARY,
    PALETTE_UNRELIABLE,
    format_n_label,
    make_rate_point_plot,
    prepare_eda_dataframe,
    render_cleaning_note,
    render_interpretation_and_limitations,
    render_summary_table,
    summarize_rates,
)


def _make_faceted_age_plot(age_summary):
    """Render risk_count rate curves faceted across Age_Group panels."""
    age_groups = [ag for ag in AGE_GROUP_ORDER if ag in age_summary["Age_Group"].astype(str).unique()]
    if not age_groups:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=len(age_groups),
        shared_yaxes=True,
        subplot_titles=[f"Age {ag}" for ag in age_groups],
        horizontal_spacing=0.06,
    )

    showed_reliable_legend = False
    showed_unreliable_legend = False

    for idx, ag in enumerate(age_groups, start=1):
        sub_ag = age_summary[age_summary["Age_Group"].astype(str) == ag].sort_values("risk_count")
        color = PALETTE_AGE_GROUP.get(ag, PALETTE_PRIMARY)
        fig.add_trace(
            go.Scatter(
                x=sub_ag["risk_count"].astype(str).tolist(),
                y=sub_ag["rate_pct"].tolist(),
                mode="lines",
                line={"color": color, "width": 2},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=idx,
        )

        for is_rel, label, m_color, symbol in [
            (True, "n >= 30", color, "circle"),
            (False, "n < 30 (unreliable)", PALETTE_UNRELIABLE, "diamond-open"),
        ]:
            part = sub_ag[sub_ag["reliable"] == is_rel]
            if part.empty:
                continue
            show_leg = (is_rel and not showed_reliable_legend) or (
                not is_rel and not showed_unreliable_legend
            )
            if is_rel:
                showed_reliable_legend = True
            else:
                showed_unreliable_legend = True

            fig.add_trace(
                go.Scatter(
                    x=part["risk_count"].astype(str).tolist(),
                    y=part["rate_pct"].tolist(),
                    mode="markers+text",
                    name=label if is_rel else "n < 30 (unreliable)",
                    legendgroup="rel" if is_rel else "unrel",
                    showlegend=show_leg,
                    marker={"size": 9, "color": m_color, "symbol": symbol, "line": {"width": 2}},
                    text=[f"{r:.1f}%<br>({nl})" for r, nl in zip(part["rate_pct"], part["n_label"])],
                    textposition="top center",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": part["err_high_pct"].tolist(),
                        "arrayminus": part["err_low_pct"].tolist(),
                        "color": m_color,
                        "thickness": 1.5,
                        "width": 4,
                    },
                    customdata=np.stack(
                        [part["n"], part["htn_count"], part["ci_low_pct"], part["ci_high_pct"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        f"Age {ag} | Risk Count: %{{x}}<br>"
                        "Rate: %{y:.1f}% (95% CI: %{customdata[2]:.1f}% - %{customdata[3]:.1f}%)<br>"
                        "Cases: %{customdata[1]} / %{customdata[0]}<extra></extra>"
                    ),
                ),
                row=1,
                col=idx,
            )
        fig.update_xaxes(title_text="Risk Factor Count", row=1, col=idx)

    max_hi = float(age_summary["ci_high_pct"].max()) if not age_summary.empty else 70.0
    fig.update_yaxes(title_text="Hypertension Rate (%)", row=1, col=1)
    fig.update_yaxes(range=[0, min(105.0, max(max_hi + 18.0, 30.0))])
    fig.update_layout(
        title="Hypertension Rate by Lifestyle Risk Factor Count, Faceted by Age Group",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.08, "xanchor": "right", "x": 1},
        margin={"t": 90, "b": 50},
    )
    return fig


def _make_combination_heatmap(eda_df):
    """
    Build a 2x4 annotated heatmap of hypertension rate across all 8 combinations
    of (heavy_alcohol, current_smoker, unhealthy_bmi).
    """
    combo_df = eda_df.copy()
    combo_df["bmi_label"] = np.where(
        combo_df["unhealthy_bmi"] == 1,
        "Unhealthy BMI (<18.5 or >=25)",
        "Healthy BMI (18.5-<25)",
    )
    combo_df["substance_combo"] = np.where(
        (combo_df["heavy_alcohol"] == 1) & (combo_df["current_smoker"] == 1),
        "Heavy Alcohol + Current Smoker",
        np.where(
            combo_df["heavy_alcohol"] == 1,
            "Heavy Alcohol Only",
            np.where(
                combo_df["current_smoker"] == 1,
                "Current Smoker Only",
                "Neither Heavy Alcohol nor Current Smoker",
            ),
        ),
    )

    x_order = [
        "Neither Heavy Alcohol nor Current Smoker",
        "Current Smoker Only",
        "Heavy Alcohol Only",
        "Heavy Alcohol + Current Smoker",
    ]
    y_order = [
        "Healthy BMI (18.5-<25)",
        "Unhealthy BMI (<18.5 or >=25)",
    ]

    combo_summary = summarize_rates(combo_df, ["bmi_label", "substance_combo"])

    z_matrix = np.full((len(y_order), len(x_order)), np.nan)
    text_matrix = [["" for _ in x_order] for _ in y_order]
    hover_matrix = [["" for _ in x_order] for _ in y_order]

    lookup = {
        (row["bmi_label"], row["substance_combo"]): row
        for _, row in combo_summary.iterrows()
    }

    for r_i, y_val in enumerate(y_order):
        for c_i, x_val in enumerate(x_order):
            row = lookup.get((y_val, x_val))
            if row is None:
                text_matrix[r_i][c_i] = "No data"
                hover_matrix[r_i][c_i] = f"{y_val}<br>{x_val}<br>n = 0"
                continue
            z_matrix[r_i][c_i] = row["rate_pct"]
            flag = " [n<30]" if not row["reliable"] else ""
            text_matrix[r_i][c_i] = (
                f"{row['rate_pct']:.1f}%<br>({format_n_label(row['n'])}{flag})"
            )
            hover_matrix[r_i][c_i] = (
                f"{y_val}<br>{x_val}<br>"
                f"Rate: {row['rate_pct']:.1f}% (95% CI: {row['ci_low_pct']:.1f}% - "
                f"{row['ci_high_pct']:.1f}%)<br>"
                f"Cases: {int(row['htn_count'])} / {int(row['n'])}"
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=x_order,
            y=y_order,
            colorscale="YlOrRd",
            zmin=0,
            zmax=max(65.0, float(np.nanmax(z_matrix)) + 5.0) if not np.all(np.isnan(z_matrix)) else 65.0,
            colorbar={"title": "HTN Rate (%)"},
            text=text_matrix,
            texttemplate="%{text}",
            hovertext=hover_matrix,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="Hypertension Rate by Specific Lifestyle Risk Combinations",
        xaxis_title="Alcohol and Smoking Combination",
        yaxis_title="BMI Status",
        height=380,
        margin={"t": 70, "b": 80},
    )

    combo_table = summarize_rates(
        eda_df, ["heavy_alcohol", "current_smoker", "unhealthy_bmi", "risk_count"]
    ).sort_values(["risk_count", "rate_pct"], ascending=[True, False])
    combo_table["heavy_alcohol"] = combo_table["heavy_alcohol"].map({0: "No", 1: "Yes"})
    combo_table["current_smoker"] = combo_table["current_smoker"].map({0: "No", 1: "Yes"})
    combo_table["unhealthy_bmi"] = combo_table["unhealthy_bmi"].map({0: "No", 1: "Yes"})
    return fig, combo_table


def show_q1_page(df):
    """Render Q1: Lifestyle risk factor count analysis."""
    eda_df, report = prepare_eda_dataframe(df)
    render_cleaning_note(report)

    with st.expander("Risk factor definitions used in Q1", expanded=True):
        st.markdown(
            "- **heavy_alcohol**: `Alcohol_Consumption == 'Heavy'` (top category of "
            "`None < Occasional < Moderate < Heavy`)\n"
            "- **current_smoker**: `Smoking_Status == 'Current'` (vs `Never` and `Former`)\n"
            "- **unhealthy_bmi**: `BMI < 18.5` or `BMI >= 25` (equivalent to `BMI_Group != 'Healthy'`)\n"
            "- **risk_count**: sum of the three binary flags (`0` to `3`)"
        )

    risk_summary = summarize_rates(eda_df, ["risk_count"]).sort_values("risk_count")
    risk_summary["risk_label"] = risk_summary["risk_count"].astype(str) + " factor(s)"

    facet_by_age = st.toggle("Facet main plot by Age_Group", value=False, key="q1_facet_age")

    if not facet_by_age:
        fig_main = make_rate_point_plot(
            risk_summary,
            x_col="risk_count",
            title="Hypertension Rate by Lifestyle Risk Factor Count (95% Wilson CI)",
            x_title="Number of Lifestyle Risk Factors (0-3)",
            connect_line=True,
            color=PALETTE_PRIMARY,
        )
        fig_main.update_xaxes(type="category")
        st.plotly_chart(fig_main, use_container_width=True)
        render_summary_table(
            risk_summary,
            ["risk_count"],
            title="Hypertension Rate Summary by Risk Factor Count",
        )
    else:
        age_summary = summarize_rates(eda_df, ["Age_Group", "risk_count"])
        fig_age = _make_faceted_age_plot(age_summary)
        st.plotly_chart(fig_age, use_container_width=True)
        render_summary_table(
            age_summary,
            ["Age_Group", "risk_count"],
            title="Hypertension Rate Summary by Age Group and Risk Factor Count",
        )

    st.markdown("---")
    fig_combo, combo_table = _make_combination_heatmap(eda_df)
    st.plotly_chart(fig_combo, use_container_width=True)
    render_summary_table(
        combo_table,
        ["heavy_alcohol", "current_smoker", "unhealthy_bmi", "risk_count"],
        title="Hypertension Rate Across All Risk Factor Combinations",
    )

    bullets = []
    if not risk_summary.empty:
        r0 = risk_summary[risk_summary["risk_count"] == 0]
        rmax = risk_summary.iloc[-1]
        if not r0.empty and int(rmax["risk_count"]) > 0:
            r0_row = r0.iloc[0]
            diff_pp = rmax["rate_pct"] - r0_row["rate_pct"]
            overlap = not (
                rmax["ci_low_pct"] > r0_row["ci_high_pct"]
                or r0_row["ci_low_pct"] > rmax["ci_high_pct"]
            )
            bullets.append(
                f"Hypertension rate rises from **{r0_row['rate_pct']:.1f}%** "
                f"(95% CI: {r0_row['ci_low_pct']:.1f}%-{r0_row['ci_high_pct']:.1f}%, "
                f"n={int(r0_row['n']):,}) at **0 risk factors** to **{rmax['rate_pct']:.1f}%** "
                f"(95% CI: {rmax['ci_low_pct']:.1f}%-{rmax['ci_high_pct']:.1f}%, "
                f"n={int(rmax['n']):,}) at **{int(rmax['risk_count'])} risk factors** "
                f"(+{diff_pp:.1f} percentage points; CIs "
                f"{'overlap' if overlap else 'do not overlap'})."
            )
        rates_seq = risk_summary.sort_values("risk_count")["rate_pct"].tolist()
        is_monotonic = all(b >= a for a, b in zip(rates_seq, rates_seq[1:]))
        bullets.append(
            f"Across risk counts 0 to {int(rmax['risk_count'])}, the trend is "
            f"{'monotonically increasing' if is_monotonic else 'non-monotonic'}, "
            "indicating a dose-response pattern as lifestyle risk factors accumulate."
        )

    if not combo_table.empty:
        reliable_combos = combo_table[combo_table["reliable"]]
        top_combo = (
            reliable_combos.sort_values("rate_pct", ascending=False).iloc[0]
            if not reliable_combos.empty
            else combo_table.sort_values("rate_pct", ascending=False).iloc[0]
        )
        bullets.append(
            f"Among combinations with n >= {LOW_N_THRESHOLD}, the highest observed rate is "
            f"**{top_combo['rate_pct']:.1f}%** (n={int(top_combo['n']):,}) for "
            f"heavy_alcohol={top_combo['heavy_alcohol']}, "
            f"current_smoker={top_combo['current_smoker']}, "
            f"unhealthy_bmi={top_combo['unhealthy_bmi']}."
        )

    render_interpretation_and_limitations(
        bullets,
        extra_limitation=(
            "Combining three binary flags treats each risk factor with equal weight "
            "and may leave small sample sizes in extreme combinations (such as all three "
            "factors present simultaneously)."
        ),
    )
