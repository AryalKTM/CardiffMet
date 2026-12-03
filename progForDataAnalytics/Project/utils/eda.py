import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.stats import describe_correlation, get_category_order

EDA_QUESTIONS = [
    {
        "id": "q1",
        "number": "Q1",
        "title": "Lifestyle Risk Factor Count",
        "summary": (
            "How do hypertension rates compare between patients with more lifestyle "
            "risk factors (heavy alcohol, current smoking, unhealthy BMI) and those with fewer?"
        ),
    },
    {
        "id": "q2",
        "number": "Q2",
        "title": "BMI vs Waist Circumference",
        "summary": (
            "Do BMI and waist circumference each add information about hypertension risk, "
            "or are they so closely related that they tell us the same thing?"
        ),
    },
    {
        "id": "q3",
        "number": "Q3",
        "title": "Sleep Duration & Hypertension",
        "summary": (
            "Is there a U-shaped pattern between sleep hours and hypertension, "
            "and which sleep group shows the strongest link?"
        ),
    },
    {
        "id": "q4",
        "number": "Q4",
        "title": "Physical Activity × Risk Profile",
        "summary": (
            "Do physically active patients with a high-risk profile have a lower "
            "hypertension rate than sedentary patients with a low-risk profile?"
        ),
    },
]

SLEEP_ORDER = ["Short (<6 h)", "Borderline (6-<7 h)", "Normal (7-9 h)", "Long (>9 h)"]
WAIST_ORDER = ["Low Waist", "Mid Waist", "High Waist"]
RISK_PROFILE_ORDER = ["Low (0-1)", "High (2-3)"]


def _prepare_eda_df(df):
    """Add simple derived columns needed for the four EDA questions."""
    eda = df.copy()
    eda = eda.dropna(subset=["Age", "Gender", "BMI", "Waist_Circumference_cm", "Sleep_Hours", "HTN"])

    eda["heavy_alcohol"] = (eda["Alcohol_Consumption"] == "Heavy").astype(int)
    eda["current_smoker"] = (eda["Smoking_Status"] == "Current").astype(int)
    eda["unhealthy_bmi"] = ((eda["BMI"] < 18.5) | (eda["BMI"] >= 25)).astype(int)
    eda["risk_count"] = eda["heavy_alcohol"] + eda["current_smoker"] + eda["unhealthy_bmi"]
    eda["risk_profile"] = np.where(eda["risk_count"] >= 2, "High (2-3)", "Low (0-1)")

    def _sleep_group(h):
        if h < 6:
            return "Short (<6 h)"
        if h < 7:
            return "Borderline (6-<7 h)"
        if h <= 9:
            return "Normal (7-9 h)"
        return "Long (>9 h)"

    eda["sleep_category"] = eda["Sleep_Hours"].apply(_sleep_group)
    return eda


def _group_rates(df, group_cols):
    """Compute patient counts, HTN cases, and HTN rate (%) for group_cols."""
    out = (
        df.groupby(group_cols, observed=True)["HTN"]
        .agg(Patients="count", HTN_Cases="sum", Rate="mean")
        .reset_index()
    )
    out["Patients"] = out["Patients"].astype(int)
    out["HTN_Cases"] = out["HTN_Cases"].astype(int)
    out["Hypertension Rate (%)"] = (out["Rate"] * 100).round(1)
    return out


def _show_table_expander(table_df, title="View Data Table"):
    """Show a clean summary table inside a collapsed expander."""
    with st.expander(title):
        st.dataframe(table_df, use_container_width=True, hide_index=True)
        if "Patients" in table_df.columns and (table_df["Patients"] < 30).any():
            st.caption("Note: Groups with fewer than 30 patients have small sample sizes.")


def _show_q1(eda):
    overall_rate = eda["HTN"].mean() * 100

    with st.expander("How risk factors are counted", expanded=False):
        st.markdown(
            "- **Heavy Alcohol**: `Alcohol_Consumption == 'Heavy'`\n"
            "- **Current Smoker**: `Smoking_Status == 'Current'`\n"
            "- **Unhealthy BMI**: `BMI < 18.5` or `BMI >= 25`\n"
            "- **Risk Count**: sum of the three flags (`0` to `3`)"
        )

    by_age = st.toggle("Break down by Age Group", value=False, key="eda_q1_age")

    if not by_age:
        summary = _group_rates(eda, ["risk_count"]).sort_values("risk_count")
        summary["Risk Factors"] = summary["risk_count"].astype(str) + " factor(s)"

        fig = px.bar(
            summary,
            x="Risk Factors",
            y="Hypertension Rate (%)",
            text="Hypertension Rate (%)",
            hover_data=["Patients", "HTN_Cases"],
            color="Hypertension Rate (%)",
            color_continuous_scale="OrRd",
            title="Hypertension Rate by Number of Lifestyle Risk Factors",
        )
        fig.add_hline(
            y=overall_rate,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"Overall: {overall_rate:.1f}%",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
        _show_table_expander(summary[["Risk Factors", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])
    else:
        age_order = get_category_order("Age_Group", eda["Age_Group"].unique())
        summary = _group_rates(eda, ["Age_Group", "risk_count"])
        summary["Risk Factors"] = summary["risk_count"].astype(str) + " factor(s)"
        fig = px.bar(
            summary,
            x="Risk Factors",
            y="Hypertension Rate (%)",
            color="Age_Group",
            barmode="group",
            text="Hypertension Rate (%)",
            hover_data=["Patients"],
            category_orders={"Age_Group": age_order},
            color_discrete_sequence=px.colors.qualitative.Set2,
            title="Hypertension Rate by Risk Factor Count and Age Group",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 100], legend_title_text="Age Group")
        st.plotly_chart(fig, use_container_width=True)
        _show_table_expander(summary[["Age_Group", "Risk Factors", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])

    # Combination breakdown
    combo = _group_rates(eda, ["heavy_alcohol", "current_smoker", "unhealthy_bmi", "risk_count"])
    labels = []
    for _, row in combo.iterrows():
        parts = []
        if row["unhealthy_bmi"] == 1:
            parts.append("Unhealthy BMI")
        if row["current_smoker"] == 1:
            parts.append("Current Smoker")
        if row["heavy_alcohol"] == 1:
            parts.append("Heavy Alcohol")
        labels.append(" + ".join(parts) if parts else "None of the 3")
    combo["Combination"] = labels
    combo = combo.sort_values("Hypertension Rate (%)", ascending=True)

    fig_combo = px.bar(
        combo,
        x="Hypertension Rate (%)",
        y="Combination",
        orientation="h",
        text="Hypertension Rate (%)",
        hover_data=["Patients", "HTN_Cases"],
        color="Hypertension Rate (%)",
        color_continuous_scale="OrRd",
        title="Hypertension Rate by Specific Lifestyle Combination",
    )
    fig_combo.add_vline(
        x=overall_rate,
        line_dash="dash",
        line_color="#264653",
        annotation_text=f"Overall: {overall_rate:.1f}%",
    )
    fig_combo.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_combo.update_layout(coloraxis_showscale=False, xaxis_range=[0, 100], yaxis_title="")
    st.plotly_chart(fig_combo, use_container_width=True)
    _show_table_expander(
        combo[["Combination", "Patients", "HTN_Cases", "Hypertension Rate (%)"]].sort_values(
            "Hypertension Rate (%)", ascending=False
        ),
        title="View All Combinations Table",
    )

    st.markdown("#### Interpretation")
    r_summary = _group_rates(eda, ["risk_count"]).sort_values("risk_count")
    if len(r_summary) >= 2:
        low_r = r_summary.iloc[0]
        high_r = r_summary.iloc[-1]
        diff = high_r["Hypertension Rate (%)"] - low_r["Hypertension Rate (%)"]
        st.markdown(
            f"- Hypertension rises from **{low_r['Hypertension Rate (%)']:.1f}%** (0 risk factors, "
            f"n={low_r['Patients']:,}) to **{high_r['Hypertension Rate (%)']:.1f}%** "
            f"({int(high_r['risk_count'])} risk factors, n={high_r['Patients']:,}), a difference of "
            f"**{diff:+.1f} percentage points**."
        )
    reliable_combos = combo[combo["Patients"] >= 30]
    if not reliable_combos.empty:
        top_c = reliable_combos.sort_values("Hypertension Rate (%)", ascending=False).iloc[0]
        st.markdown(
            f"- Among combinations with at least 30 patients, **{top_c['Combination']}** has the "
            f"highest rate at **{top_c['Hypertension Rate (%)']:.1f}%** (n={top_c['Patients']:,})."
        )
    st.caption(
        "Limitation: Counting three yes/no risk factors treats them equally, and patients with all "
        "three factors make up a smaller subgroup."
    )


def _show_q2(eda):
    r_val = float(eda["BMI"].corr(eda["Waist_Circumference_cm"]))

    m1, m2, m3 = st.columns(3)
    m1.metric("BMI vs Waist Correlation (r)", f"{r_val:.2f}")
    m2.metric("Average BMI", f"{eda['BMI'].mean():.1f}")
    m3.metric("Average Waist", f"{eda['Waist_Circumference_cm'].mean():.1f} cm")

    # Within-gender waist tertiles (Low / Mid / High)
    work = eda.copy()
    work["Waist Level"] = work.groupby("Gender")["Waist_Circumference_cm"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=3, labels=WAIST_ORDER)
        if len(s) >= 3
        else pd.Series(["Mid Waist"] * len(s), index=s.index)
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_sc = px.scatter(
            work,
            x="BMI",
            y="Waist_Circumference_cm",
            color="Gender",
            opacity=0.45,
            color_discrete_map={"Female": "#6d597a", "Male": "#2a9d8f"},
            title=f"BMI vs Waist Circumference (r = {r_val:.2f})",
        )
        fig_sc.update_layout(xaxis_title="BMI (kg/m²)", yaxis_title="Waist Circumference (cm)")
        st.plotly_chart(fig_sc, use_container_width=True)

    with c2:
        bmi_order = get_category_order("BMI_Group", work["BMI_Group"].unique())
        bw_rates = _group_rates(work, ["BMI_Group", "Waist Level"])
        fig_bw = px.bar(
            bw_rates,
            x="BMI_Group",
            y="Hypertension Rate (%)",
            color="Waist Level",
            barmode="group",
            text="Hypertension Rate (%)",
            hover_data=["Patients"],
            category_orders={"BMI_Group": bmi_order, "Waist Level": WAIST_ORDER},
            color_discrete_sequence=["#2a9d8f", "#264653", "#e76f51"],
            title="Hypertension Rate by BMI Group and Waist Level",
        )
        fig_bw.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_bw.update_layout(yaxis_range=[0, 100], xaxis_title="BMI Group")
        st.plotly_chart(fig_bw, use_container_width=True)

    _show_table_expander(bw_rates[["BMI_Group", "Waist Level", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])

    st.markdown("#### Interpretation")
    st.markdown(
        f"- BMI and waist circumference have a **{describe_correlation(r_val)}** relationship "
        f"(r = **{r_val:.2f}**), so patients with higher BMI almost always have larger waistlines."
    )
    st.markdown(
        "- Looking inside each BMI group (e.g., *Overweight* or *Obese*), checking whether "
        "hypertension rates climb from *Low Waist* to *High Waist* shows whether waist size adds "
        "extra risk signal beyond BMI alone."
    )
    st.caption(
        "Limitation: Waist groups are split into equal thirds within each gender rather than "
        "using clinical waist cut-offs, and high correlation means BMI and waist overlap strongly."
    )


def _show_q3(eda):
    overall_rate = eda["HTN"].mean() * 100
    sleep_summary = _group_rates(eda, ["sleep_category"])
    sleep_summary["order"] = sleep_summary["sleep_category"].map({c: i for i, c in enumerate(SLEEP_ORDER)})
    sleep_summary = sleep_summary.sort_values("order").drop(columns="order")

    view_choice = st.radio(
        "Sleep View",
        ["Sleep Categories", "Hourly Trend (1-Hour Bins)"],
        horizontal=True,
        key="eda_q3_view",
    )

    if view_choice == "Sleep Categories":
        fig = px.bar(
            sleep_summary,
            x="sleep_category",
            y="Hypertension Rate (%)",
            text="Hypertension Rate (%)",
            hover_data=["Patients", "HTN_Cases"],
            color="Hypertension Rate (%)",
            color_continuous_scale="OrRd",
            title="Hypertension Rate by Sleep Duration Category",
        )
        fig.add_hline(
            y=overall_rate,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"Overall: {overall_rate:.1f}%",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Sleep Category", yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
        _show_table_expander(sleep_summary[["sleep_category", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])
    else:
        work = eda.copy()
        work["Sleep Hour"] = np.floor(work["Sleep_Hours"]).astype(int)
        hourly = _group_rates(work, ["Sleep Hour"]).sort_values("Sleep Hour")
        fig_hr = px.line(
            hourly,
            x="Sleep Hour",
            y="Hypertension Rate (%)",
            markers=True,
            hover_data=["Patients", "HTN_Cases"],
            title="Hypertension Rate by Rounded Sleep Hours",
        )
        fig_hr.add_hline(
            y=overall_rate,
            line_dash="dash",
            line_color="#264653",
            annotation_text=f"Overall: {overall_rate:.1f}%",
        )
        fig_hr.update_traces(line_color="#e76f51", marker_size=9)
        fig_hr.update_layout(yaxis_range=[0, 100], xaxis_title="Sleep Hours (1-hour bins)")
        st.plotly_chart(fig_hr, use_container_width=True)
        _show_table_expander(hourly[["Sleep Hour", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])

    # Age breakdown
    age_order = get_category_order("Age_Group", eda["Age_Group"].unique())
    age_sleep = _group_rates(eda, ["Age_Group", "sleep_category"])
    fig_age = px.bar(
        age_sleep,
        x="sleep_category",
        y="Hypertension Rate (%)",
        color="Age_Group",
        barmode="group",
        text="Hypertension Rate (%)",
        hover_data=["Patients"],
        category_orders={"sleep_category": SLEEP_ORDER, "Age_Group": age_order},
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Hypertension Rate by Sleep Category Across Age Groups",
    )
    fig_age.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_age.update_layout(yaxis_range=[0, 100], xaxis_title="Sleep Category", legend_title_text="Age Group")
    st.plotly_chart(fig_age, use_container_width=True)

    st.markdown("#### Interpretation")
    s_map = sleep_summary.set_index("sleep_category")
    if all(k in s_map.index for k in ["Short (<6 h)", "Normal (7-9 h)", "Long (>9 h)"]):
        short_r = s_map.loc["Short (<6 h)"]
        norm_r = s_map.loc["Normal (7-9 h)"]
        long_r = s_map.loc["Long (>9 h)"]
        u_shape = (
            short_r["Hypertension Rate (%)"] > norm_r["Hypertension Rate (%)"]
            and long_r["Hypertension Rate (%)"] > norm_r["Hypertension Rate (%)"]
        )
        st.markdown(
            f"- **Short sleepers (<6 h)** have a rate of **{short_r['Hypertension Rate (%)']:.1f}%** "
            f"(n={short_r['Patients']:,}) compared to **{norm_r['Hypertension Rate (%)']:.1f}%** "
            f"for **Normal sleep (7–9 h)** (n={norm_r['Patients']:,}) and "
            f"**{long_r['Hypertension Rate (%)']:.1f}%** for **Long sleep (>9 h)** (n={long_r['Patients']:,})."
        )
        st.markdown(
            "- " + (
                "Both short and long sleep sit above normal sleep, suggesting a U-shaped pattern."
                if u_shape
                else "This does **not** show a classic U-shape: short sleep has a higher rate than normal sleep, "
                "whereas long sleep does not."
            )
        )
    st.caption(
        "Limitation: Very few patients sleep more than 9 hours, especially when split by age group, "
        "so long-sleep percentages should be read cautiously."
    )


def _show_q4(eda):
    overall_rate = eda["HTN"].mean() * 100
    binary_df = eda[eda["Physical_Activity"].isin(["Sedentary", "Active"])].copy()
    q4_sum = _group_rates(binary_df, ["risk_profile", "Physical_Activity"])

    ha = q4_sum[(q4_sum["risk_profile"] == "High (2-3)") & (q4_sum["Physical_Activity"] == "Active")]
    ls = q4_sum[(q4_sum["risk_profile"] == "Low (0-1)") & (q4_sum["Physical_Activity"] == "Sedentary")]

    if not ha.empty and not ls.empty:
        ha_r = ha.iloc[0]
        ls_r = ls.iloc[0]
        diff = ha_r["Hypertension Rate (%)"] - ls_r["Hypertension Rate (%)"]
        c1, c2, c3 = st.columns(3)
        c1.metric("High-Risk Active", f"{ha_r['Hypertension Rate (%)']:.1f}%", f"n={ha_r['Patients']:,}", delta_color="off")
        c2.metric("Low-Risk Sedentary", f"{ls_r['Hypertension Rate (%)']:.1f}%", f"n={ls_r['Patients']:,}", delta_color="off")
        c3.metric("Difference", f"{diff:+.1f} percentage points")

        st.info(
            f"**Direct answer:** {'Yes' if diff < 0 else 'No'} — High-risk active patients have a rate of "
            f"**{ha_r['Hypertension Rate (%)']:.1f}%** compared to **{ls_r['Hypertension Rate (%)']:.1f}%** "
            "for low-risk sedentary patients."
        )

    c_left, c_right = st.columns(2)
    with c_left:
        fig_bar = px.bar(
            q4_sum,
            x="risk_profile",
            y="Hypertension Rate (%)",
            color="Physical_Activity",
            barmode="group",
            text="Hypertension Rate (%)",
            hover_data=["Patients", "HTN_Cases"],
            category_orders={"risk_profile": RISK_PROFILE_ORDER, "Physical_Activity": ["Sedentary", "Active"]},
            color_discrete_map={"Sedentary": "#e76f51", "Active": "#2a9d8f"},
            title="Active vs Sedentary Within Low and High Risk Profiles",
        )
        fig_bar.add_hline(y=overall_rate, line_dash="dash", line_color="#264653")
        fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_bar.update_layout(yaxis_range=[0, 100], xaxis_title="Lifestyle Risk Profile", legend_title_text="Activity")
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        act_order = get_category_order("Physical_Activity", eda["Physical_Activity"].unique())
        full_sum = _group_rates(eda, ["risk_profile", "Physical_Activity"])
        full_sum["act_ord"] = full_sum["Physical_Activity"].map({a: i for i, a in enumerate(act_order)})
        full_sum = full_sum.sort_values("act_ord")

        fig_line = px.line(
            full_sum,
            x="Physical_Activity",
            y="Hypertension Rate (%)",
            color="risk_profile",
            markers=True,
            hover_data=["Patients", "HTN_Cases"],
            category_orders={"Physical_Activity": act_order, "risk_profile": RISK_PROFILE_ORDER},
            color_discrete_map={"Low (0-1)": "#2a9d8f", "High (2-3)": "#e76f51"},
            title="Hypertension Rate Across All 4 Activity Levels",
        )
        fig_line.update_traces(marker_size=9)
        fig_line.update_layout(yaxis_range=[0, 100], xaxis_title="Physical Activity Level", legend_title_text="Risk Profile")
        st.plotly_chart(fig_line, use_container_width=True)

    _show_table_expander(full_sum[["risk_profile", "Physical_Activity", "Patients", "HTN_Cases", "Hypertension Rate (%)"]])

    st.markdown("#### Interpretation")
    st.markdown(
        "- Across both low-risk and high-risk lifestyles, more physical activity is associated with lower hypertension rates."
    )
    if not ha.empty and not ls.empty:
        ha_r, ls_r = ha.iloc[0], ls.iloc[0]
        st.markdown(
            f"- High-risk active patients ({ha_r['Hypertension Rate (%)']:.1f}%) still show a "
            f"{'lower' if ha_r['Hypertension Rate (%)'] < ls_r['Hypertension Rate (%)'] else 'higher or similar'} "
            f"rate than low-risk sedentary patients ({ls_r['Hypertension Rate (%)']:.1f}%), highlighting how "
            "strongly inactivity relates to blood pressure."
        )
    st.caption(
        "Limitation: Activity level is self-reported and may reflect overall health or age differences."
    )


def show_eda(df):
    """Render the EDA tab with a 2x2 question selector or the selected analysis."""
    eda = _prepare_eda_df(df)

    if "eda_selected" not in st.session_state:
        st.session_state["eda_selected"] = None

    selected = st.session_state["eda_selected"]

    if selected is None:
        st.subheader("Exploratory Data Analysis (EDA)")
        st.write("Select a question below to inspect the charts and findings.")
        st.caption(f"Analysed cohort: {len(eda):,} patients")

        for start in range(0, len(EDA_QUESTIONS), 2):
            cols = st.columns(2)
            for col, q in zip(cols, EDA_QUESTIONS[start : start + 2]):
                with col, st.container(border=True):
                    st.caption(q["number"])
                    st.markdown(f"#### {q['title']}")
                    st.write(q["summary"])
                    if st.button(f"Open {q['number']}", key=f"open_{q['id']}", use_container_width=True):
                        st.session_state["eda_selected"] = q["id"]
                        st.rerun()
        return

    q = next(item for item in EDA_QUESTIONS if item["id"] == selected)
    if st.button("← Back to EDA Overview", key="eda_back_top"):
        st.session_state["eda_selected"] = None
        st.rerun()

    st.subheader(f"{q['number']} — {q['title']}")
    st.info(q["summary"])

    if selected == "q1":
        _show_q1(eda)
    elif selected == "q2":
        _show_q2(eda)
    elif selected == "q3":
        _show_q3(eda)
    elif selected == "q4":
        _show_q4(eda)
