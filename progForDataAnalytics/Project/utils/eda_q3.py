import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils.eda_helpers import (
    AGE_GROUP_ORDER,
    PALETTE_ACCENT,
    PALETTE_AGE_GROUP,
    PALETTE_PRIMARY,
    PALETTE_TEAL,
    PALETTE_UNRELIABLE,
    SLEEP_CATEGORY_ORDER,
    make_rate_point_plot,
    prepare_eda_dataframe,
    render_cleaning_note,
    render_interpretation_and_limitations,
    render_summary_table,
    risk_ratio_with_ci,
    summarize_rates,
)


def _lowess_curve(x_vals, y_vals, frac=0.35, n_points=120):
    """Pure-numpy tricube LOWESS smoother on continuous Sleep_Hours vs HTN (%)."""
    mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
    x_clean, y_clean = x_vals[mask], y_vals[mask]
    if len(x_clean) < 10:
        return np.array([]), np.array([])

    sort_idx = np.argsort(x_clean)
    x_s, y_s = x_clean[sort_idx], y_clean[sort_idx]
    n = len(x_s)
    half_window = max(int(np.ceil(frac * n / 2)), 5)

    x_eval = np.linspace(x_s.min(), x_s.max(), n_points)
    y_eval = np.empty(n_points)

    for i, x0 in enumerate(x_eval):
        center = int(np.searchsorted(x_s, x0))
        lo = max(0, center - half_window)
        hi = min(n, center + half_window + 1)
        x_w, y_w = x_s[lo:hi], y_s[lo:hi]
        d = np.abs(x_w - x0)
        max_d = d.max() if d.max() > 0 else 1.0
        u = np.clip(d / max_d, 0.0, 1.0)
        weights = (1.0 - u**3) ** 3
        w_sum = weights.sum()
        if w_sum == 0:
            y_eval[i] = float(y_w.mean())
            continue
        wx = (weights * x_w).sum() / w_sum
        wy = (weights * y_w).sum() / w_sum
        num = (weights * (x_w - wx) * (y_w - wy)).sum()
        den = (weights * (x_w - wx) ** 2).sum()
        slope = num / den if den != 0 else 0.0
        y_eval[i] = np.clip(wy + slope * (x0 - wx), 0.0, 100.0)

    return x_eval, y_eval


def _make_hourly_lowess_plot(eda_df):
    """
    Plot 2: Hypertension rate across 1-hour Sleep_Hours bins with 95% CIs
    and a continuous LOWESS curve (no individual rows plotted).
    """
    work = eda_df.copy()
    work["sleep_hour_bin"] = np.floor(work["Sleep_Hours"]).astype(int)
    hourly = summarize_rates(work, ["sleep_hour_bin"]).sort_values("sleep_hour_bin")
    hourly["bin_center"] = hourly["sleep_hour_bin"] + 0.5
    hourly["bin_label"] = [
        f"[{h}, {h + 1})" for h in hourly["sleep_hour_bin"].astype(int)
    ]

    fig = go.Figure()

    for is_rel, label, color, symbol in [
        (True, "1-hour bin (n >= 30)", PALETTE_PRIMARY, "circle"),
        (False, "1-hour bin (n < 30, unreliable)", PALETTE_UNRELIABLE, "diamond-open"),
    ]:
        sub = hourly[hourly["reliable"] == is_rel]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["bin_center"].tolist(),
                y=sub["rate_pct"].tolist(),
                mode="markers+text",
                name=label,
                marker={"size": 9, "color": color, "symbol": symbol, "line": {"width": 2}},
                text=[f"{nl}" for nl in sub["n_label"]],
                textposition="top right",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": sub["err_high_pct"].tolist(),
                    "arrayminus": sub["err_low_pct"].tolist(),
                    "color": color,
                    "thickness": 1.5,
                    "width": 4,
                },
                customdata=np.stack(
                    [sub["bin_label"], sub["n"], sub["htn_count"], sub["ci_low_pct"], sub["ci_high_pct"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "Sleep bin: %{customdata[0]} h<br>"
                    "Rate: %{y:.1f}% (95% CI: %{customdata[3]:.1f}% - %{customdata[4]:.1f}%)<br>"
                    "Cases: %{customdata[2]} / %{customdata[1]}<extra></extra>"
                ),
            )
        )

    x_lowess, y_lowess = _lowess_curve(
        work["Sleep_Hours"].to_numpy(dtype=float),
        work["HTN"].to_numpy(dtype=float) * 100.0,
    )
    if len(x_lowess) > 0:
        fig.add_trace(
            go.Scatter(
                x=x_lowess.tolist(),
                y=y_lowess.tolist(),
                mode="lines",
                name="LOWESS trend",
                line={"color": PALETTE_ACCENT, "width": 2.5},
            )
        )

    max_hi = float(hourly["ci_high_pct"].max()) if not hourly.empty else 70.0
    fig.update_layout(
        title="Hypertension Rate by Continuous Sleep Duration (1-Hour Bins + LOWESS)",
        xaxis_title="Sleep Duration (hours)",
        yaxis_title="Hypertension Rate (%)",
        yaxis={"range": [0, min(105.0, max(max_hi + 12.0, 35.0))]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 70, "b": 50},
    )
    return fig, hourly


def _make_rr_forest_plot(sleep_summary):
    """
    Plot 3: Forest plot of Risk Ratios (95% CI) comparing short (<6 h),
    borderline (6-<7 h), and long (>9 h) sleepers vs normal (7-9 h) reference.
    """
    ref_rows = sleep_summary[sleep_summary["sleep_category"].astype(str) == "Normal (7-9 h)"]
    if ref_rows.empty:
        return go.Figure(), pd.DataFrame()

    ref = ref_rows.iloc[0]
    ref_k, ref_n = int(ref["htn_count"]), int(ref["n"])

    rr_rows = []
    for cat in ["Short (<6 h)", "Borderline (6-<7 h)", "Normal (7-9 h)", "Long (>9 h)"]:
        match = sleep_summary[sleep_summary["sleep_category"].astype(str) == cat]
        if match.empty:
            continue
        row = match.iloc[0]
        if cat == "Normal (7-9 h)":
            rr, lo, hi = 1.0, 1.0, 1.0
        else:
            rr, lo, hi = risk_ratio_with_ci(int(row["htn_count"]), int(row["n"]), ref_k, ref_n)
        rr_rows.append(
            {
                "Sleep Category": cat,
                "n": int(row["n"]),
                "Rate (%)": round(float(row["rate_pct"]), 1),
                "Risk Ratio": rr,
                "CI Low": lo,
                "CI High": hi,
                "reliable": bool(row["reliable"]),
            }
        )

    rr_df = pd.DataFrame(rr_rows)
    if rr_df.empty:
        return go.Figure(), rr_df

    plot_df = rr_df[rr_df["Sleep Category"] != "Normal (7-9 h)"].copy()
    fig = go.Figure()
    fig.add_vline(x=1.0, line_dash="dash", line_color="#444444", annotation_text="Reference (Normal 7-9 h = 1.0)")

    if not plot_df.empty:
        colors = [
            PALETTE_ACCENT if r > 1.0 else PALETTE_TEAL
            for r in plot_df["Risk Ratio"]
        ]
        fig.add_trace(
            go.Scatter(
                x=plot_df["Risk Ratio"].tolist(),
                y=plot_df["Sleep Category"].tolist(),
                mode="markers+text",
                marker={"size": 11, "color": colors},
                text=[
                    f"RR={rr:.2f} ({lo:.2f}-{hi:.2f}), n={n:,}"
                    for rr, lo, hi, n in zip(
                        plot_df["Risk Ratio"], plot_df["CI Low"], plot_df["CI High"], plot_df["n"]
                    )
                ],
                textposition="top center",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": (plot_df["CI High"] - plot_df["Risk Ratio"]).tolist(),
                    "arrayminus": (plot_df["Risk Ratio"] - plot_df["CI Low"]).tolist(),
                    "thickness": 2,
                    "width": 5,
                },
                showlegend=False,
            )
        )

    max_x = float(plot_df["CI High"].max()) if not plot_df.empty else 2.0
    fig.update_layout(
        title="Forest Plot: Risk Ratio of Hypertension vs Normal Sleep (7-9 h Reference)",
        xaxis_title="Risk Ratio (95% CI, log/Katz scale)",
        yaxis_title="",
        xaxis={"range": [0, max(1.8, max_x + 0.35)]},
        height=320,
        margin={"t": 70, "b": 50},
    )
    return fig, rr_df


def _make_age_faceted_sleep_plot(age_sleep_summary):
    """Plot 4: Sleep category rates with 95% CIs faceted by Age_Group."""
    age_groups = [
        ag for ag in AGE_GROUP_ORDER
        if ag in age_sleep_summary["Age_Group"].astype(str).unique()
    ]
    if not age_groups:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=len(age_groups),
        shared_yaxes=True,
        subplot_titles=[f"Age {ag}" for ag in age_groups],
        horizontal_spacing=0.06,
    )

    showed_rel, showed_unrel = False, False
    for idx, ag in enumerate(age_groups, start=1):
        sub_ag = age_sleep_summary[age_sleep_summary["Age_Group"].astype(str) == ag].copy()
        sub_ag["order_idx"] = sub_ag["sleep_category"].astype(str).map(
            {cat: i for i, cat in enumerate(SLEEP_CATEGORY_ORDER)}
        )
        sub_ag = sub_ag.sort_values("order_idx")
        color = PALETTE_AGE_GROUP.get(ag, PALETTE_PRIMARY)

        fig.add_trace(
            go.Scatter(
                x=sub_ag["sleep_category"].astype(str).tolist(),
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
            show_leg = (is_rel and not showed_rel) or (not is_rel and not showed_unrel)
            if is_rel:
                showed_rel = True
            else:
                showed_unrel = True

            fig.add_trace(
                go.Scatter(
                    x=part["sleep_category"].astype(str).tolist(),
                    y=part["rate_pct"].tolist(),
                    mode="markers+text",
                    name=label,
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
                ),
                row=1,
                col=idx,
            )
        fig.update_xaxes(tickangle=25, row=1, col=idx)

    max_hi = float(age_sleep_summary["ci_high_pct"].max()) if not age_sleep_summary.empty else 75.0
    fig.update_yaxes(title_text="Hypertension Rate (%)", row=1, col=1)
    fig.update_yaxes(range=[0, min(105.0, max(max_hi + 18.0, 35.0))])
    fig.update_layout(
        title="Hypertension Rate by Sleep Category, Faceted by Age Group",
        height=440,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.08, "xanchor": "right", "x": 1},
        margin={"t": 95, "b": 85},
    )
    return fig


def show_q3_page(df):
    """Render Q3: U-shaped sleep duration analysis."""
    eda_df, report = prepare_eda_dataframe(df)
    render_cleaning_note(report)

    with st.expander("Sleep duration category definitions used in Q3", expanded=True):
        st.markdown(
            "- **Short (<6 h)**: `Sleep_Hours < 6`\n"
            "- **Borderline (6-<7 h)**: `6 <= Sleep_Hours < 7` — included because the "
            "research question defines short (<6 h) and normal (7-9 h) with a gap between 6 and 7 hours\n"
            "- **Normal (7-9 h)**: `7 <= Sleep_Hours <= 9` (reference group)\n"
            "- **Long (>9 h)**: `Sleep_Hours > 9`"
        )

    sleep_summary = summarize_rates(eda_df, ["sleep_category"])
    sleep_summary["order_idx"] = sleep_summary["sleep_category"].astype(str).map(
        {cat: i for i, cat in enumerate(SLEEP_CATEGORY_ORDER)}
    )
    sleep_summary = sleep_summary.sort_values("order_idx").drop(columns="order_idx").reset_index(drop=True)

    # Plot 1: Point plot by sleep category
    fig_p1 = make_rate_point_plot(
        sleep_summary,
        x_col="sleep_category",
        title="Plot 1: Hypertension Rate by Sleep Duration Category (95% Wilson CI)",
        x_title="Sleep Duration Category",
        connect_line=True,
        color=PALETTE_PRIMARY,
    )
    st.plotly_chart(fig_p1, use_container_width=True)
    render_summary_table(
        sleep_summary,
        ["sleep_category"],
        title="Hypertension Rate Summary by Sleep Duration Category",
    )

    st.markdown("---")
    # Plot 2: 1-hour binned rates + LOWESS
    fig_p2, hourly_summary = _make_hourly_lowess_plot(eda_df)
    st.plotly_chart(fig_p2, use_container_width=True)
    with st.expander("1-Hour Sleep Bin Summary Table"):
        render_summary_table(
            hourly_summary,
            ["bin_label"],
            title="Hypertension Rate by 1-Hour Sleep Bin",
        )

    st.markdown("---")
    # Plot 3: Forest plot of risk ratios
    fig_p3, rr_df = _make_rr_forest_plot(sleep_summary)
    st.plotly_chart(fig_p3, use_container_width=True)
    if not rr_df.empty:
        display_rr = rr_df.copy()
        display_rr["Risk Ratio"] = display_rr["Risk Ratio"].round(2)
        display_rr["95% CI"] = [
            f"{lo:.2f} - {hi:.2f}"
            for lo, hi in zip(display_rr["CI Low"], display_rr["CI High"])
        ]
        st.dataframe(
            display_rr[["Sleep Category", "n", "Rate (%)", "Risk Ratio", "95% CI"]],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    # Plot 4: Age_Group faceted plot
    age_sleep_summary = summarize_rates(eda_df, ["Age_Group", "sleep_category"])
    fig_p4 = _make_age_faceted_sleep_plot(age_sleep_summary)
    st.plotly_chart(fig_p4, use_container_width=True)
    render_summary_table(
        age_sleep_summary,
        ["Age_Group", "sleep_category"],
        title="Hypertension Rate by Age Group and Sleep Category",
    )

    # Dynamic computed interpretation
    bullets = []
    if not rr_df.empty:
        short_row = rr_df[rr_df["Sleep Category"] == "Short (<6 h)"]
        norm_row = rr_df[rr_df["Sleep Category"] == "Normal (7-9 h)"]
        long_row = rr_df[rr_df["Sleep Category"] == "Long (>9 h)"]

        if not short_row.empty and not norm_row.empty and not long_row.empty:
            s = short_row.iloc[0]
            nr = norm_row.iloc[0]
            lg = long_row.iloc[0]
            both_higher = s["Rate (%)"] > nr["Rate (%)"] and lg["Rate (%)"] > nr["Rate (%)"]
            if both_higher:
                shape_msg = (
                    "Both short (<6 h) and long (>9 h) sleepers show higher hypertension rates "
                    "than normal sleepers (7-9 h), consistent with a U-shaped pattern."
                )
            else:
                shape_msg = (
                    "The data does **not** show a classic U-shape: while short sleepers (<6 h) "
                    f"have a higher hypertension rate (**{s['Rate (%)']:.1f}%**, RR = **{s['Risk Ratio']:.2f}**, "
                    f"95% CI: {s['CI Low']:.2f}-{s['CI High']:.2f}) than normal sleepers (7-9 h, "
                    f"**{nr['Rate (%)']:.1f}%**), long sleepers (>9 h) have a **lower** observed rate "
                    f"(**{lg['Rate (%)']:.1f}%**, RR = **{lg['Risk Ratio']:.2f}**, "
                    f"95% CI: {lg['CI Low']:.2f}-{lg['CI High']:.2f}, n={int(lg['n']):,})."
                )
            bullets.append(shape_msg)

            short_strength = abs(np.log(max(s["Risk Ratio"], 1e-6)))
            long_strength = abs(np.log(max(lg["Risk Ratio"], 1e-6)))
            stronger = "Short sleep (<6 h)" if short_strength >= long_strength else "Long sleep (>9 h)"
            bullets.append(
                f"Comparing association magnitudes relative to Normal (7-9 h): "
                f"Short (<6 h) RR = **{s['Risk Ratio']:.2f}** vs Long (>9 h) RR = **{lg['Risk Ratio']:.2f}** "
                f"(**{stronger}** shows the larger relative departure from the reference rate, "
                "though Long (>9 h) has a much smaller sample size and wider CI)."
            )

    bullets.append(
        "The continuous 1-hour bin + LOWESS curve and the Age_Group-faceted panels verify "
        "whether the pattern persists independently of boundary cut-offs and age confounding "
        "(several Age_Group x Long-sleep cells have n < 30 and are flagged as unreliable)."
    )

    render_interpretation_and_limitations(
        bullets,
        extra_limitation=(
            "Cross-sectional sleep duration may reflect reverse causation (e.g., sleep "
            "disturbances secondary to hypertension or comorbidities) and small cell counts "
            "above 9 hours limit precision, particularly after stratifying by age."
        ),
    )
