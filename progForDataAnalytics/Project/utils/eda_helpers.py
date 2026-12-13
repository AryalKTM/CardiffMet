import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

Z_95 = 1.959963984540054
LOW_N_THRESHOLD = 30

PALETTE_PRIMARY = "#1f77b4"
PALETTE_ACCENT = "#d62728"
PALETTE_TEAL = "#1f9e89"
PALETTE_UNRELIABLE = "#ff7f0e"
PALETTE_MUTED = "#7f7f7f"
PALETTE_GENDER = {"Female": "#6a5acd", "Male": "#1f9e89"}
PALETTE_AGE_GROUP = {
    "18-39": "#1f77b4",
    "40-59": "#2ca02c",
    "60+": "#d62728",
}

ALCOHOL_ORDER = ["None", "Occasional", "Moderate", "Heavy"]
SMOKING_ORDER = ["Never", "Former", "Current"]
BMI_GROUP_ORDER = ["Underweight", "Healthy", "Overweight", "Obese"]
AGE_GROUP_ORDER = ["18-39", "40-59", "60+"]
PHYSICAL_ACTIVITY_ORDER = ["Sedentary", "Light", "Moderate", "Active"]
RISK_PROFILE_ORDER = ["Low (0-1)", "High (2-3)"]
SLEEP_CATEGORY_ORDER = [
    "Short (<6 h)",
    "Borderline (6-<7 h)",
    "Normal (7-9 h)",
    "Long (>9 h)",
]
ACTIVITY_BINARY_ORDER = ["Sedentary", "Active"]

EXPLANATORY_CONTINUOUS_COLS = [
    "Age",
    "BMI",
    "Waist_Circumference_cm",
    "Sleep_Hours",
    "Creatinine_mg_dL",
    "Fasting_Glucose_mg_dL",
    "Cholesterol_mg_dL",
]


def validate_outcome(df):
    """
    Validate that Hypertension ('Yes'/'No') and HTN (0/1) agree for all rows.

    Returns a clean integer 0/1 Series derived from HTN/Hypertension.
    Raises ValueError if the two columns disagree.
    """
    if "HTN" not in df.columns and "Hypertension" not in df.columns:
        raise ValueError("Dataset must include 'HTN' or 'Hypertension'.")

    htn_from_label = None
    if "Hypertension" in df.columns:
        label_map = {"Yes": 1, "No": 0}
        htn_from_label = df["Hypertension"].map(label_map)
        if htn_from_label.isna().any():
            bad_vals = df.loc[htn_from_label.isna(), "Hypertension"].unique().tolist()
            raise ValueError(f"Unexpected values in Hypertension: {bad_vals}")
        htn_from_label = htn_from_label.astype(int)

    htn_numeric = None
    if "HTN" in df.columns:
        htn_numeric = pd.to_numeric(df["HTN"], errors="coerce")
        if htn_numeric.isna().any() or not set(htn_numeric.unique()).issubset({0, 1}):
            bad_vals = df["HTN"].unique().tolist()
            raise ValueError(f"Unexpected values in HTN: {bad_vals}")
        htn_numeric = htn_numeric.astype(int)

    if htn_from_label is not None and htn_numeric is not None:  # noqa: SIM102
        if not (htn_from_label == htn_numeric).all():
            mismatches = int((htn_from_label != htn_numeric).sum())
            raise ValueError(
                f"Hypertension and HTN disagree on {mismatches} row(s)."
            )

    return htn_numeric if htn_numeric is not None else htn_from_label


def clean_eda_data(df):
    """
    Validate outcome coding and remove rows with missing or implausible values.

    Implausible thresholds:
      - Sleep_Hours < 2 or > 16
      - BMI < 12 or > 70
      - Waist_Circumference_cm < 40 or > 200
      - Age < 18 or > 110
    """
    work = df.copy()
    initial_n = len(work)

    # Drop rows with missing outcome first, then validate agreement.
    outcome_cols = [c for c in ("Hypertension", "HTN") if c in work.columns]
    missing_outcome_mask = work[outcome_cols].isna().any(axis=1)
    n_missing_outcome = int(missing_outcome_mask.sum())
    work = work.loc[~missing_outcome_mask].copy()
    work["HTN"] = validate_outcome(work)

    required_cols = [
        "Age",
        "Gender",
        "BMI",
        "Waist_Circumference_cm",
        "Physical_Activity",
        "Alcohol_Consumption",
        "Smoking_Status",
        "Sleep_Hours",
        "Age_Group",
        "BMI_Group",
    ]
    present_req = [c for c in required_cols if c in work.columns]
    missing_req_mask = work[present_req].isna().any(axis=1)
    n_missing_features = int(missing_req_mask.sum())
    work = work.loc[~missing_req_mask].copy()

    implausible_mask = (
        (work["Sleep_Hours"] < 2)
        | (work["Sleep_Hours"] > 16)
        | (work["BMI"] < 12)
        | (work["BMI"] > 70)
        | (work["Waist_Circumference_cm"] < 40)
        | (work["Waist_Circumference_cm"] > 200)
        | (work["Age"] < 18)
        | (work["Age"] > 110)
    )
    n_implausible = int(implausible_mask.sum())
    work = work.loc[~implausible_mask].copy()

    report = {
        "initial_n": initial_n,
        "final_n": len(work),
        "dropped_missing_outcome": n_missing_outcome,
        "dropped_missing_features": n_missing_features,
        "dropped_implausible": n_implausible,
    }
    return work, report


def _classify_sleep(hours):
    if hours < 6:
        return "Short (<6 h)"
    if hours < 7:
        return "Borderline (6-<7 h)"
    if hours <= 9:
        return "Normal (7-9 h)"
    return "Long (>9 h)"


def prepare_eda_dataframe(df):
    """
    Clean the dataset and derive all shared EDA variables with logical ordering.

    Returns (eda_df, cleaning_report).
    """
    eda_df, report = clean_eda_data(df)

    eda_df["heavy_alcohol"] = (eda_df["Alcohol_Consumption"] == "Heavy").astype(int)
    eda_df["current_smoker"] = (eda_df["Smoking_Status"] == "Current").astype(int)
    eda_df["unhealthy_bmi"] = (
        (eda_df["BMI"] < 18.5) | (eda_df["BMI"] >= 25)
    ).astype(int)
    eda_df["risk_count"] = (
        eda_df["heavy_alcohol"]
        + eda_df["current_smoker"]
        + eda_df["unhealthy_bmi"]
    ).astype(int)
    eda_df["risk_profile"] = pd.Categorical(
        np.where(eda_df["risk_count"] >= 2, "High (2-3)", "Low (0-1)"),
        categories=RISK_PROFILE_ORDER,
        ordered=True,
    )

    eda_df["sleep_category"] = pd.Categorical(
        eda_df["Sleep_Hours"].apply(_classify_sleep),
        categories=SLEEP_CATEGORY_ORDER,
        ordered=True,
    )

    eda_df["activity_binary"] = pd.Categorical(
        eda_df["Physical_Activity"].where(
            eda_df["Physical_Activity"].isin(ACTIVITY_BINARY_ORDER)
        ),
        categories=ACTIVITY_BINARY_ORDER,
        ordered=True,
    )

    ordered_maps = {
        "Alcohol_Consumption": ALCOHOL_ORDER,
        "Smoking_Status": SMOKING_ORDER,
        "BMI_Group": BMI_GROUP_ORDER,
        "Age_Group": AGE_GROUP_ORDER,
        "Physical_Activity": PHYSICAL_ACTIVITY_ORDER,
    }
    for col, order in ordered_maps.items():
        if col in eda_df.columns:
            eda_df[col] = pd.Categorical(eda_df[col], categories=order, ordered=True)

    return eda_df, report


def wilson_ci(k, n, z=Z_95):
    """
    Compute proportion and 95% Wilson score confidence interval (as percentages).

    Returns (rate_pct, ci_low_pct, ci_high_pct).
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * np.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    low = max(0.0, center - margin) * 100.0
    high = min(1.0, center + margin) * 100.0
    return p * 100.0, low, high


def format_n_label(n):
    """Format sample size label, flagging groups with n < 30."""
    n_int = int(n)
    if n_int < LOW_N_THRESHOLD:
        return f"n={n_int:,} (low n)"
    return f"n={n_int:,}"


def summarize_rates(df, group_cols, outcome_col="HTN", drop_empty=True):
    """
    Aggregate hypertension counts, rates (%), 95% Wilson CIs, and n reliability.
    """
    if isinstance(group_cols, str):
        group_cols = [group_cols]

    grouped = (
        df.groupby(group_cols, observed=drop_empty)[outcome_col]
        .agg(n="count", htn_count="sum")
        .reset_index()
    )
    grouped["n"] = grouped["n"].fillna(0).astype(int)
    grouped["htn_count"] = grouped["htn_count"].fillna(0).astype(int)

    if drop_empty:
        grouped = grouped[grouped["n"] > 0].copy()

    rates = []
    ci_lows = []
    ci_highs = []
    for _, row in grouped.iterrows():
        rate, lo, hi = wilson_ci(int(row["htn_count"]), int(row["n"]))
        rates.append(rate)
        ci_lows.append(lo)
        ci_highs.append(hi)

    grouped["rate_pct"] = rates
    grouped["ci_low_pct"] = ci_lows
    grouped["ci_high_pct"] = ci_highs
    grouped["err_low_pct"] = grouped["rate_pct"] - grouped["ci_low_pct"]
    grouped["err_high_pct"] = grouped["ci_high_pct"] - grouped["rate_pct"]
    grouped["reliable"] = grouped["n"] >= LOW_N_THRESHOLD
    grouped["n_label"] = grouped["n"].apply(format_n_label)
    return grouped.reset_index(drop=True)


def risk_ratio_with_ci(k1, n1, k0, n0, z=Z_95):
    """
    Compute risk ratio (RR) and 95% Wald/Katz log-scale CI comparing group 1 vs 0.

    Returns (rr, ci_low, ci_high). Uses 0.5 continuity correction only when a
    cell count is zero.
    """
    if n1 <= 0 or n0 <= 0:
        return np.nan, np.nan, np.nan

    a, b, c, d = float(k1), float(n1 - k1), float(k0), float(n0 - k0)
    if min(a, b, c, d) == 0:
        a += 0.5
        b += 0.5
        c += 0.5
        d += 0.5
    p1 = a / (a + b)
    p0 = c / (c + d)
    rr = p1 / p0
    se_log = np.sqrt((1.0 / a) - (1.0 / (a + b)) + (1.0 / c) - (1.0 / (c + d)))
    ci_low = float(np.exp(np.log(rr) - z * se_log))
    ci_high = float(np.exp(np.log(rr) + z * se_log))
    return float(rr), ci_low, ci_high


def format_rate_table(summary_df, group_cols):
    """Return a display-ready summary DataFrame for st.dataframe."""
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    out = summary_df[group_cols].copy()
    out["n"] = summary_df["n"].astype(int)
    out["HTN Cases"] = summary_df["htn_count"].astype(int)
    out["Rate (%)"] = summary_df["rate_pct"].round(1)
    out["95% CI"] = [
        f"{lo:.1f}% - {hi:.1f}%"
        for lo, hi in zip(summary_df["ci_low_pct"], summary_df["ci_high_pct"])
    ]
    out["Reliability"] = np.where(
        summary_df["reliable"],
        "Reliable (n >= 30)",
        "Unreliable (n < 30)",
    )
    return out


def make_rate_point_plot(
    summary_df,
    x_col,
    title,
    x_title,
    connect_line=True,
    color=PALETTE_PRIMARY,
):
    """
    Build a Plotly point plot (optionally connected) of hypertension rates with
    95% Wilson CIs, n labels, and distinct styling for groups with n < 30.
    """
    fig = go.Figure()
    x_vals = summary_df[x_col].astype(str).tolist()
    y_vals = summary_df["rate_pct"].tolist()

    if connect_line and len(x_vals) > 1:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                line={"color": color, "width": 2},
                name="Trend",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    for is_rel, label, marker_color, symbol in [
        (True, "n >= 30", color, "circle"),
        (False, "n < 30 (unreliable)", PALETTE_UNRELIABLE, "diamond-open"),
    ]:
        sub = summary_df[summary_df["reliable"] == is_rel]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[x_col].astype(str).tolist(),
                y=sub["rate_pct"].tolist(),
                mode="markers+text",
                name=label,
                marker={"size": 10, "color": marker_color, "symbol": symbol, "line": {"width": 2}},
                text=[
                    f"{r:.1f}% ({nl})"
                    for r, nl in zip(sub["rate_pct"], sub["n_label"])
                ],
                textposition="top right",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": sub["err_high_pct"].tolist(),
                    "arrayminus": sub["err_low_pct"].tolist(),
                    "color": marker_color,
                    "thickness": 1.5,
                    "width": 5,
                },
                customdata=np.stack(
                    [sub["n"], sub["htn_count"], sub["ci_low_pct"], sub["ci_high_pct"]],
                    axis=-1,
                ),
                hovertemplate=(
                    f"{x_title}: %{{x}}<br>"
                    "Rate: %{y:.1f}% (95% CI: %{customdata[2]:.1f}% - %{customdata[3]:.1f}%)<br>"
                    "Cases: %{customdata[1]} / %{customdata[0]}<extra></extra>"
                ),
            )
        )

    max_hi = float(summary_df["ci_high_pct"].max()) if not summary_df.empty else 60.0
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Hypertension Rate (%)",
        yaxis={"range": [0, min(105.0, max(max_hi + 15.0, 20.0))]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"t": 70, "b": 50},
    )
    return fig


def render_cleaning_note(report):
    """Display consistent data cleaning and implausible-value handling summary."""
    st.caption(
        "Data prep: validated 100% agreement between Hypertension (Yes/No) and HTN (0/1); "
        f"excluded {report['dropped_missing_outcome']} missing-outcome rows, "
        f"{report['dropped_missing_features']} missing-feature rows, and "
        f"{report['dropped_implausible']} implausible-value rows "
        "(Sleep_Hours < 2 or > 16, BMI < 12 or > 70, Waist < 40 or > 200 cm, "
        f"Age < 18 or > 110). Analysed n = {report['final_n']:,} of {report['initial_n']:,}."
    )


def render_summary_table(summary_df, group_cols, title="Summary Table"):
    """Render the aggregated summary table with an n < 30 reliability note."""
    st.markdown(f"#### {title}")
    st.dataframe(
        format_rate_table(summary_df, group_cols),
        width="stretch",
        hide_index=True,
    )
    if not summary_df.empty and not summary_df["reliable"].all():
        st.warning(
            "One or more groups have fewer than 30 observations (n < 30) and are "
            "flagged as unreliable due to wide confidence intervals."
        )


def render_interpretation_and_limitations(bullets, extra_limitation=None):
    """Render computed interpretation bullets and standard cross-sectional limitations."""
    st.markdown("#### Interpretation")
    for bullet in bullets:
        st.markdown(f"- {bullet}")

    st.markdown("#### Limitations")
    st.write(
        "This dataset is observational and cross-sectional, so all observed differences "
        "reflect statistical associations rather than causal effects. Unmeasured "
        "confounders, reverse causation, and self-reported lifestyle measures may "
        "influence these rates."
    )
    if extra_limitation:
        st.write(extra_limitation)
