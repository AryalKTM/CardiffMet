import streamlit as st
from utils.eda_helpers import (
    prepare_eda_dataframe,
    risk_ratio_with_ci,
    summarize_rates,
)
from utils.eda_q1 import show_q1_page
from utils.eda_q2 import show_q2_page
from utils.eda_q3 import show_q3_page
from utils.eda_q4 import show_q4_page

EDA_QUESTIONS = [
    {
        "id": "q1",
        "number": "Q1",
        "title": "Lifestyle Risk Factor Count",
        "summary": (
            "How do hypertension rates compare between individuals with more "
            "lifestyle risk factors (heavy alcohol use, current smoking, unhealthy BMI) "
            "and those with fewer?"
        ),
    },
    {
        "id": "q2",
        "number": "Q2",
        "title": "BMI vs Waist Circumference",
        "summary": (
            "Do BMI and waist size each add information about hypertension risk, "
            "or are they so closely related that they tell you the same thing?"
        ),
    },
    {
        "id": "q3",
        "number": "Q3",
        "title": "U-Shaped Sleep Association",
        "summary": (
            "Is there a U-shaped association between sleep duration and hypertension, "
            "and which group shows the stronger association?"
        ),
    },
    {
        "id": "q4",
        "number": "Q4",
        "title": "Physical Activity x Risk Profile",
        "summary": (
            "Do physically active participants with a high-risk profile have a lower "
            "hypertension rate than sedentary participants with a low-risk profile?"
        ),
    },
]

_VALID_IDS = {q["id"] for q in EDA_QUESTIONS}


def _select_question(question_id):
    st.session_state["eda_question"] = question_id
    st.query_params["eda_q"] = question_id
    st.rerun()


def _clear_question():
    st.session_state["eda_question"] = None
    if "eda_q" in st.query_params:
        del st.query_params["eda_q"]
    st.rerun()


def _sync_selected_question():
    qp_val = st.query_params.get("eda_q")
    if qp_val in _VALID_IDS:
        st.session_state["eda_question"] = qp_val
    elif "eda_question" not in st.session_state:
        st.session_state["eda_question"] = None
    elif st.session_state["eda_question"] not in _VALID_IDS:
        st.session_state["eda_question"] = None
    return st.session_state["eda_question"]


def _compute_headline_stats(df):
    """Compute live headline metrics for each of the four EDA landing cards."""
    eda_df, report = prepare_eda_dataframe(df)
    stats = {
        "n": report["final_n"],
        "q1": ("0 vs 3 Risk Factors", "N/A", "Insufficient data"),
        "q2": ("BMI vs Waist (Pearson r)", "N/A", "Insufficient data"),
        "q3": ("Short vs Long Sleep RR", "N/A", "Insufficient data"),
        "q4": ("High-Risk Active vs Low-Risk Sedentary", "N/A", "Insufficient data"),
    }

    # Q1 headline
    q1_sum = summarize_rates(eda_df, ["risk_count"]).sort_values("risk_count")
    if len(q1_sum) >= 2:
        low_row = q1_sum.iloc[0]
        high_row = q1_sum.iloc[-1]
        diff = high_row["rate_pct"] - low_row["rate_pct"]
        stats["q1"] = (
            f"{int(low_row['risk_count'])} vs {int(high_row['risk_count'])} Risk Factors",
            f"{low_row['rate_pct']:.1f}% vs {high_row['rate_pct']:.1f}%",
            f"{diff:+.1f} pp across risk levels",
        )

    # Q2 headline
    valid_bw = eda_df[["BMI", "Waist_Circumference_cm"]].dropna()
    if len(valid_bw) >= 2 and valid_bw["BMI"].std() > 0 and valid_bw["Waist_Circumference_cm"].std() > 0:
        r = float(valid_bw["BMI"].corr(valid_bw["Waist_Circumference_cm"]))
        rho = float(valid_bw["BMI"].rank().corr(valid_bw["Waist_Circumference_cm"].rank()))
        stats["q2"] = (
            "BMI vs Waist Correlation",
            f"r = {r:.3f}",
            f"Spearman rho = {rho:.3f}",
        )

    # Q3 headline
    q3_sum = summarize_rates(eda_df, ["sleep_category"])
    norm_r = q3_sum[q3_sum["sleep_category"].astype(str) == "Normal (7-9 h)"]
    short_r = q3_sum[q3_sum["sleep_category"].astype(str) == "Short (<6 h)"]
    long_r = q3_sum[q3_sum["sleep_category"].astype(str) == "Long (>9 h)"]
    if not norm_r.empty and not short_r.empty and not long_r.empty:
        nr = norm_r.iloc[0]
        sr = short_r.iloc[0]
        lr = long_r.iloc[0]
        rr_s, _, _ = risk_ratio_with_ci(int(sr["htn_count"]), int(sr["n"]), int(nr["htn_count"]), int(nr["n"]))
        rr_l, _, _ = risk_ratio_with_ci(int(lr["htn_count"]), int(lr["n"]), int(nr["htn_count"]), int(nr["n"]))
        stats["q3"] = (
            "RR vs Normal (7-9 h)",
            f"{rr_s:.2f} (<6 h) | {rr_l:.2f} (>9 h)",
            f"Short {sr['rate_pct']:.1f}% vs Long {lr['rate_pct']:.1f}%",
        )

    # Q4 headline
    b_df = eda_df[eda_df["activity_binary"].notna()]
    q4_sum = summarize_rates(b_df, ["risk_profile", "activity_binary"])
    ha = q4_sum[
        (q4_sum["risk_profile"].astype(str) == "High (2-3)")
        & (q4_sum["activity_binary"].astype(str) == "Active")
    ]
    ls = q4_sum[
        (q4_sum["risk_profile"].astype(str) == "Low (0-1)")
        & (q4_sum["activity_binary"].astype(str) == "Sedentary")
    ]
    if not ha.empty and not ls.empty:
        ha_r = ha.iloc[0]
        ls_r = ls.iloc[0]
        diff_q4 = float(ha_r["rate_pct"] - ls_r["rate_pct"])
        stats["q4"] = (
            "High-Risk Active vs Low-Risk Sedentary",
            f"{ha_r['rate_pct']:.1f}% vs {ls_r['rate_pct']:.1f}%",
            f"{diff_q4:+.1f} pp difference",
        )

    return stats


def _render_landing(df):
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write(
        "Select one of the four research questions below to open its dedicated "
        "analysis page. All pages report aggregated hypertension rates with 95% "
        "Wilson confidence intervals and flag groups with n < 30."
    )

    stats = _compute_headline_stats(df)
    st.caption(f"Current cohort size after cleaning checks: {stats['n']:,} participants")

    for row_start in range(0, len(EDA_QUESTIONS), 2):
        cols = st.columns(2)
        for col, question in zip(cols, EDA_QUESTIONS[row_start : row_start + 2]):
            label, value, detail = stats[question["id"]]
            with col:
                with st.container(border=True):
                    st.caption(question["number"])
                    st.markdown(f"#### {question['title']}")
                    st.write(question["summary"])
                    st.metric(label, value, detail, delta_color="off")
                    if st.button(
                        f"Open {question['number']} Analysis",
                        key=f"eda_open_{question['id']}",
                        use_container_width=True,
                    ):
                        _select_question(question["id"])


def _render_question_page(df, question_id):
    question = next(q for q in EDA_QUESTIONS if q["id"] == question_id)

    top_left, top_right = st.columns([1, 4])
    with top_left:
        if st.button("Back to EDA overview", key=f"eda_back_top_{question_id}"):
            _clear_question()
    with top_right:
        st.caption(f"EDA / {question['number']}: {question['title']}")

    st.subheader(f"{question['number']} — {question['title']}")
    st.info(question["summary"])

    if question_id == "q1":
        show_q1_page(df)
    elif question_id == "q2":
        show_q2_page(df)
    elif question_id == "q3":
        show_q3_page(df)
    elif question_id == "q4":
        show_q4_page(df)

    st.markdown("---")
    if st.button("Back to EDA overview", key=f"eda_back_bottom_{question_id}"):
        _clear_question()


def show_eda(df):
    """Render the EDA landing card grid or the selected question page."""
    selected = _sync_selected_question()
    if selected is None:
        _render_landing(df)
    else:
        _render_question_page(df, selected)
