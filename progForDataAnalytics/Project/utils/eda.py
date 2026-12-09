import streamlit as st
from utils.eda_q1 import show_q1_page
from utils.eda_q2 import show_q2_page
from utils.eda_q3 import show_q3_page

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
        "headline_label": "Key Comparison",
        "headline_default": "0 vs 3 risk factors",
    },
    {
        "id": "q2",
        "number": "Q2",
        "title": "BMI vs Waist Circumference",
        "summary": (
            "Do BMI and waist size each add information about hypertension risk, "
            "or are they so closely related that they tell you the same thing?"
        ),
        "headline_label": "Key Comparison",
        "headline_default": "Correlation and VIF",
    },
    {
        "id": "q3",
        "number": "Q3",
        "title": "U-Shaped Sleep Association",
        "summary": (
            "Is there a U-shaped association between sleep duration and hypertension, "
            "and which group shows the stronger association?"
        ),
        "headline_label": "Key Comparison",
        "headline_default": "Short vs long sleep",
    },
    {
        "id": "q4",
        "number": "Q4",
        "title": "Physical Activity x Risk Profile",
        "summary": (
            "Do physically active participants with a high-risk profile have a lower "
            "hypertension rate than sedentary participants with a low-risk profile?"
        ),
        "headline_label": "Key Comparison",
        "headline_default": "High-risk active vs low-risk sedentary",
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


def _render_landing(df):
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write(
        "Select one of the four research questions below to open its dedicated "
        "analysis page. All analyses operate on aggregated hypertension rates with "
        "95% confidence intervals."
    )
    st.caption(f"Current cohort size: {len(df):,} participants")

    for row_start in range(0, len(EDA_QUESTIONS), 2):
        cols = st.columns(2)
        for col, question in zip(cols, EDA_QUESTIONS[row_start : row_start + 2]):
            with col:
                with st.container(border=True):
                    st.caption(question["number"])
                    st.markdown(f"#### {question['title']}")
                    st.write(question["summary"])
                    st.metric(question["headline_label"], question["headline_default"])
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
        if st.button("Back to EDA overview", key=f"eda_back_{question_id}"):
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
    else:
        st.write(
            "Dedicated analysis content for this question will be rendered here "
            f"(cohort size: {len(df):,} participants)."
        )


def show_eda(df):
    """Render the EDA landing card grid or the selected question page."""
    selected = _sync_selected_question()
    if selected is None:
        _render_landing(df)
    else:
        _render_question_page(df, selected)
