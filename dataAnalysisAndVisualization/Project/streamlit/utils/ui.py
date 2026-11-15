from __future__ import annotations

import streamlit as st


def inject_custom_styles():
    """Inject subtle, modern CSS improvements for card styling and layouts."""
    st.markdown(
        """
        <style>
        /* Card metrics visual styling */
        div[data-testid="stMetric"] {
            background-color: rgba(240, 242, 246, 0.5);
            border: 1px solid rgba(200, 205, 215, 0.4);
            border-radius: 8px;
            padding: 12px 16px;
            transition: all 0.2s ease-in-out;
        }
        div[data-testid="stMetric"]:hover {
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            border-color: rgba(100, 110, 130, 0.4);
        }
        /* Custom section headers */
        .section-header {
            font-size: 1.25rem;
            font-weight: 600;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            color: #1f2937;
        }
        /* Subtitle formatting */
        .page-subtitle {
            font-size: 0.95rem;
            color: #6b7280;
            margin-bottom: 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, icon: str | None = None):
    """Render consistent clean header banner across all dashboard pages."""
    inject_custom_styles()
    header_text = f"{icon} {title}" if icon else title
    st.title(header_text)
    st.markdown(f"<div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def render_sidebar_dataset_selector() -> bool:
    """Sidebar toggle to switch between Cleaned Data and Raw Data."""
    st.sidebar.markdown("### Data Source")
    use_cleaned = st.sidebar.toggle(
        "Use Cleaned Data",
        value=True,
        help="Toggle between the preprocessed dataset (outliers capped, small gaps filled, dead columns dropped) and raw sensor readings.",
    )
    if use_cleaned:
        st.sidebar.success("Active: **Cleaned & Preprocessed**")
    else:
        st.sidebar.warning("Active: **Raw Unprocessed**")
    return use_cleaned
