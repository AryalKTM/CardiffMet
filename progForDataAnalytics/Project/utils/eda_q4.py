import numpy as np
import plotly.graph_objects as go
import streamlit as st
from utils.eda_helpers import (
    ACTIVITY_BINARY_ORDER,
    LOW_N_THRESHOLD,
    PALETTE_ACCENT,
    PALETTE_TEAL,
    PALETTE_UNRELIABLE,
    RISK_PROFILE_ORDER,
    format_n_label,
    prepare_eda_dataframe,
    render_cleaning_note,
    render_interpretation_and_limitations,
    render_summary_table,
    summarize_rates,
)

ACTIVITY_COLORS = {
    "Sedentary": PALETTE_ACCENT,
    "Active": PALETTE_TEAL,
}


def _make_grouped_bar_chart(q4_summary):
    """
    Grouped bar chart of hypertension rate by risk_profile and binary activity,
    visually highlighting the two focal comparison bars:
    High (2-3) Active vs Low (0-1) Sedentary.
    """
    fig = go.Figure()

    for act in ACTIVITY_BINARY_ORDER:
        sub = q4_summary[q4_summary["activity_binary"].astype(str) == act].copy()
        sub["order_idx"] = sub["risk_profile"].astype(str).map(
            {rp: i for i, rp in enumerate(RISK_PROFILE_ORDER)}
        )
        sub = sub.sort_values("order_idx")
        if sub.empty:
            continue

        base_color = ACTIVITY_COLORS[act]
        opacities = []
        line_widths = []
        line_colors = []
        bar_texts = []

        for _, row in sub.iterrows():
            rp = str(row["risk_profile"])
            is_focal = (rp == "High (2-3)" and act == "Active") or (
                rp == "Low (0-1)" and act == "Sedentary"
            )
            opacities.append(1.0 if is_focal else 0.42)
            line_widths.append(3.0 if is_focal else 1.0)
            line_colors.append("#111111" if is_focal else "#ffffff")
            focal_tag = " [Focal]" if is_focal else ""
            low_tag = " [n<30]" if not row["reliable"] else ""
            bar_texts.append(
                f"{row['rate_pct']:.1f}%<br>({format_n_label(row['n'])}{low_tag}){focal_tag}"
            )

        fig.add_trace(
            go.Bar(
                x=sub["risk_profile"].astype(str).tolist(),
                y=sub["rate_pct"].tolist(),
                name=act,
                marker={
                    "color": base_color,
                    "opacity": opacities,
                    "line": {"color": line_colors, "width": line_widths},
                },
                text=bar_texts,
                textposition="outside",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": sub["err_high_pct"].tolist(),
                    "arrayminus": sub["err_low_pct"].tolist(),
                    "color": "#222222",
                    "thickness": 1.6,
                    "width": 5,
                },
                customdata=np.stack(
                    [sub["n"], sub["htn_count"], sub["ci_low_pct"], sub["ci_high_pct"]],
                    axis=-1,
                ),
                hovertemplate=(
                    f"Activity: {act}<br>Risk Profile: %{{x}}<br>"
                    "Rate: %{y:.1f}% (95% CI: %{customdata[2]:.1f}% - %{customdata[3]:.1f}%)<br>"
                    "Cases: %{customdata[1]} / %{customdata[0]}<extra></extra>"
                ),
            )
        )

    max_hi = float(q4_summary["ci_high_pct"].max()) if not q4_summary.empty else 75.0
    fig.update_layout(
        title=(
            "Hypertension Rate by Risk Profile and Physical Activity "
            "(Focal Comparison Bars Highlighted)"
        ),
        xaxis_title="Lifestyle Risk Profile",
        yaxis_title="Hypertension Rate (%)",
        barmode="group",
        yaxis={"range": [0, min(105.0, max(max_hi + 18.0, 35.0))]},
        legend={"title": "Physical Activity", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 80, "b": 55},
    )
    return fig


def _make_interaction_plot(q4_summary):
    """Interaction line plot: one line per activity level across risk_profile."""
    fig = go.Figure()

    for act in ACTIVITY_BINARY_ORDER:
        sub = q4_summary[q4_summary["activity_binary"].astype(str) == act].copy()
        sub["order_idx"] = sub["risk_profile"].astype(str).map(
            {rp: i for i, rp in enumerate(RISK_PROFILE_ORDER)}
        )
        sub = sub.sort_values("order_idx")
        if sub.empty:
            continue

        color = ACTIVITY_COLORS[act]
        symbols = ["circle" if r else "diamond-open" for r in sub["reliable"]]
        fig.add_trace(
            go.Scatter(
                x=sub["risk_profile"].astype(str).tolist(),
                y=sub["rate_pct"].tolist(),
                mode="lines+markers+text",
                name=act,
                line={"color": color, "width": 2.5},
                marker={
                    "size": 10,
                    "color": [color if r else PALETTE_UNRELIABLE for r in sub["reliable"]],
                    "symbol": symbols,
                    "line": {"width": 2},
                },
                text=[f"{r:.1f}% ({nl})" for r, nl in zip(sub["rate_pct"], sub["n_label"])],
                textposition="top right",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": sub["err_high_pct"].tolist(),
                    "arrayminus": sub["err_low_pct"].tolist(),
                    "color": color,
                    "thickness": 1.5,
                    "width": 5,
                },
            )
        )

    max_hi = float(q4_summary["ci_high_pct"].max()) if not q4_summary.empty else 75.0
    fig.update_layout(
        title="Interaction Plot: Physical Activity Across Risk Profiles (95% Wilson CI)",
        xaxis_title="Lifestyle Risk Profile",
        yaxis_title="Hypertension Rate (%)",
        yaxis={"range": [0, min(105.0, max(max_hi + 16.0, 35.0))]},
        legend={"title": "Physical Activity", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 75, "b": 50},
    )
    return fig


def _make_2x2_heatmap(q4_summary):
    """2x2 annotated heatmap of hypertension rate and n per cell."""
    lookup = {
        (str(row["risk_profile"]), str(row["activity_binary"])): row
        for _, row in q4_summary.iterrows()
    }

    z_mat = np.full((len(ACTIVITY_BINARY_ORDER), len(RISK_PROFILE_ORDER)), np.nan)
    text_mat = [["" for _ in RISK_PROFILE_ORDER] for _ in ACTIVITY_BINARY_ORDER]
    hover_mat = [["" for _ in RISK_PROFILE_ORDER] for _ in ACTIVITY_BINARY_ORDER]

    for r_i, act in enumerate(ACTIVITY_BINARY_ORDER):
        for c_i, rp in enumerate(RISK_PROFILE_ORDER):
            row = lookup.get((rp, act))
            if row is None or int(row["n"]) == 0:
                text_mat[r_i][c_i] = "n=0"
                hover_mat[r_i][c_i] = f"{rp} | {act}<br>n = 0"
                continue
            z_mat[r_i][c_i] = row["rate_pct"]
            flag = " [n<30]" if not row["reliable"] else ""
            text_mat[r_i][c_i] = f"{row['rate_pct']:.1f}%<br>({format_n_label(row['n'])}{flag})"
            hover_mat[r_i][c_i] = (
                f"Risk Profile: {rp} | Activity: {act}<br>"
                f"Rate: {row['rate_pct']:.1f}% (95% CI: {row['ci_low_pct']:.1f}% - "
                f"{row['ci_high_pct']:.1f}%)<br>"
                f"Cases: {int(row['htn_count'])} / {int(row['n'])}"
            )

    max_z = float(np.nanmax(z_mat)) if not np.all(np.isnan(z_mat)) else 70.0
    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=RISK_PROFILE_ORDER,
            y=ACTIVITY_BINARY_ORDER,
            colorscale="YlOrRd",
            zmin=0,
            zmax=max(70.0, max_z + 5.0),
            colorbar={"title": "HTN Rate (%)"},
            text=text_mat,
            texttemplate="%{text}",
            hovertext=hover_mat,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="2x2 Annotated Heatmap: Hypertension Rate and Sample Size",
        xaxis_title="Lifestyle Risk Profile",
        yaxis_title="Physical Activity",
        height=340,
        margin={"t": 70, "b": 55},
    )
    return fig


def show_q4_page(df):
    """Render Q4: Physical activity x risk profile analysis."""
    eda_df, report = prepare_eda_dataframe(df)
    render_cleaning_note(report)

    with st.expander("Variable definitions used in Q4", expanded=True):
        st.markdown(
            "- **risk_profile**: derived from `risk_count` (`heavy_alcohol + current_smoker + unhealthy_bmi`): "
            "**Low (0-1)** for 0 or 1 risk factors, **High (2-3)** for 2 or 3 risk factors\n"
            "- **activity (binary)**: mapped from `Physical_Activity` using the two endpoint categories: "
            "**Active** = `Physical_Activity == 'Active'` vs **Sedentary** = `Physical_Activity == 'Sedentary'`. "
            "Intermediate categories (`Light` and `Moderate`) are excluded from the strict binary comparison "
            "and shown in the full 4-level breakdown below."
        )

    binary_df = eda_df[eda_df["activity_binary"].notna()].copy()
    q4_summary = summarize_rates(binary_df, ["risk_profile", "activity_binary"], drop_empty=False)
    q4_non_empty = q4_summary[q4_summary["n"] > 0].reset_index(drop=True)

    # Direct comparison callout
    hi_act = q4_non_empty[
        (q4_non_empty["risk_profile"].astype(str) == "High (2-3)")
        & (q4_non_empty["activity_binary"].astype(str) == "Active")
    ]
    lo_sed = q4_non_empty[
        (q4_non_empty["risk_profile"].astype(str) == "Low (0-1)")
        & (q4_non_empty["activity_binary"].astype(str) == "Sedentary")
    ]

    if not hi_act.empty and not lo_sed.empty:
        ha = hi_act.iloc[0]
        ls = lo_sed.iloc[0]
        diff_pp = float(ha["rate_pct"] - ls["rate_pct"])
        ci_overlap = not (
            ha["ci_low_pct"] > ls["ci_high_pct"]
            or ls["ci_low_pct"] > ha["ci_high_pct"]
        )
        answer_yes = ha["rate_pct"] < ls["rate_pct"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "High-Risk Active",
            f"{ha['rate_pct']:.1f}%",
            f"n={int(ha['n']):,} | CI {ha['ci_low_pct']:.1f}-{ha['ci_high_pct']:.1f}%",
            delta_color="off",
        )
        c2.metric(
            "Low-Risk Sedentary",
            f"{ls['rate_pct']:.1f}%",
            f"n={int(ls['n']):,} | CI {ls['ci_low_pct']:.1f}-{ls['ci_high_pct']:.1f}%",
            delta_color="off",
        )
        c3.metric("Difference (Active - Sedentary)", f"{diff_pp:+.1f} pp")
        c4.metric("95% CIs Overlap?", "Yes" if ci_overlap else "No")

        st.info(
            f"**Direct answer:** {'Yes' if answer_yes else 'No'} — physically active participants "
            f"with a high-risk profile have a {'lower' if answer_yes else 'higher or equal'} "
            f"hypertension rate (**{ha['rate_pct']:.1f}%**, 95% CI: {ha['ci_low_pct']:.1f}%-"
            f"{ha['ci_high_pct']:.1f}%, n={int(ha['n']):,}) than sedentary participants with a "
            f"low-risk profile (**{ls['rate_pct']:.1f}%**, 95% CI: {ls['ci_low_pct']:.1f}%-"
            f"{ls['ci_high_pct']:.1f}%, n={int(ls['n']):,}), a difference of "
            f"**{diff_pp:+.1f} percentage points** (95% confidence intervals "
            f"{'overlap' if ci_overlap else 'do not overlap'})."
        )

    # Main grouped bar chart
    fig_bar = _make_grouped_bar_chart(q4_non_empty)
    st.plotly_chart(fig_bar, use_container_width=True)

    # Interaction plot
    fig_inter = _make_interaction_plot(q4_non_empty)
    st.plotly_chart(fig_inter, use_container_width=True)

    # 2x2 heatmap
    fig_heat = _make_2x2_heatmap(q4_non_empty)
    st.plotly_chart(fig_heat, use_container_width=True)

    if not hi_act.empty:
        ha = hi_act.iloc[0]
        ha_n = int(ha["n"])
        ha_width = float(ha["ci_high_pct"] - ha["ci_low_pct"])
        if ha_n >= LOW_N_THRESHOLD:
            st.success(
                f"Sample size check for High-Risk Active cell: n = {ha_n:,} (>= {LOW_N_THRESHOLD}), "
                f"with a 95% CI width of {ha_width:.1f} percentage points — large enough to support "
                "a stable rate comparison (though wider than larger cells)."
            )
        else:
            st.warning(
                f"Sample size check for High-Risk Active cell: n = {ha_n:,} (< {LOW_N_THRESHOLD}), "
                "which is too small to support a reliable conclusion."
            )

    render_summary_table(
        q4_non_empty,
        ["risk_profile", "activity_binary"],
        title="2x2 Summary Table: Risk Profile by Physical Activity (Active vs Sedentary)",
    )

    with st.expander("Full 4-level Physical_Activity breakdown (including Light and Moderate)"):
        full_summary = summarize_rates(eda_df, ["risk_profile", "Physical_Activity"])
        render_summary_table(
            full_summary,
            ["risk_profile", "Physical_Activity"],
            title="Hypertension Rate by Risk Profile and All Physical Activity Levels",
        )

    # Computed interpretation
    bullets = []
    if not hi_act.empty and not lo_sed.empty:
        ha = hi_act.iloc[0]
        ls = lo_sed.iloc[0]
        diff_pp = float(ha["rate_pct"] - ls["rate_pct"])
        ci_overlap = not (
            ha["ci_low_pct"] > ls["ci_high_pct"]
            or ls["ci_low_pct"] > ha["ci_high_pct"]
        )
        bullets.append(
            f"High-risk active participants have a rate of **{ha['rate_pct']:.1f}%** "
            f"(95% CI: {ha['ci_low_pct']:.1f}%-{ha['ci_high_pct']:.1f}%, n={int(ha['n']):,}) "
            f"versus **{ls['rate_pct']:.1f}%** (95% CI: {ls['ci_low_pct']:.1f}%-"
            f"{ls['ci_high_pct']:.1f}%, n={int(ls['n']):,}) for low-risk sedentary participants "
            f"(difference: **{diff_pp:+.1f} pp**, CIs {'overlap' if ci_overlap else 'do not overlap'})."
        )

    # Check activity gaps within each risk profile
    gaps = {}
    for rp in RISK_PROFILE_ORDER:
        act_row = q4_non_empty[
            (q4_non_empty["risk_profile"].astype(str) == rp)
            & (q4_non_empty["activity_binary"].astype(str) == "Active")
        ]
        sed_row = q4_non_empty[
            (q4_non_empty["risk_profile"].astype(str) == rp)
            & (q4_non_empty["activity_binary"].astype(str) == "Sedentary")
        ]
        if not act_row.empty and not sed_row.empty:
            gaps[rp] = float(sed_row.iloc[0]["rate_pct"] - act_row.iloc[0]["rate_pct"])

    if "Low (0-1)" in gaps and "High (2-3)" in gaps:
        gap_diff = abs(gaps["High (2-3)"] - gaps["Low (0-1)"])
        bullets.append(
            f"Comparing Sedentary minus Active gaps across risk levels: "
            f"**{gaps['Low (0-1)']:.1f} pp** in the Low-risk profile vs "
            f"**{gaps['High (2-3)']:.1f} pp** in the High-risk profile "
            f"({'similar magnitude across profiles' if gap_diff < 5.0 else 'differs across profiles, suggesting effect modification'})."
        )

    render_interpretation_and_limitations(
        bullets,
        extra_limitation=(
            "Excluding intermediate activity categories (Light and Moderate) sharpens the "
            "Active vs Sedentary contrast at the cost of reduced sample size, and "
            "self-reported activity may be confounded by age or pre-existing health conditions."
        ),
    )
