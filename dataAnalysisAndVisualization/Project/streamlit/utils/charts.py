from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# SHARED THEME & COLOR PALETTES
# =============================================================================

PALETTE = px.colors.qualitative.Set2
HEATMAP_COLORSCALE = "YlOrRd"
TEMP_COLORSCALE = "RdBu_r"
PLOTLY_CONFIG = {"responsive": True, "displayModeBar": False}


def apply_theme(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    """Apply standard clean styling across all dashboard charts."""
    layout_kwargs: dict = {
        "template": "plotly_white",
        "height": height,
        "margin": {"l": 40, "r": 30, "t": 50, "b": 40},
        "font": {"family": "sans-serif", "size": 12},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.25,
            "xanchor": "center",
            "x": 0.5,
        },
    }
    existing_title = fig.layout.title.text if fig.layout.title else None
    resolved_title = title if title is not None else existing_title
    if resolved_title:
        layout_kwargs["title"] = {"text": resolved_title, "font": {"size": 14, "color": "#1e293b"}}

    fig.update_layout(**layout_kwargs)
    return fig


# =============================================================================
# PAGE 1: PORTFOLIO OVERVIEW CHARTS
# =============================================================================

def site_map(meta: pd.DataFrame, color_by: str = "site_id") -> go.Figure:
    """Interactive geographic map of building locations (OpenStreetMap)."""
    if "lat" not in meta.columns or "lng" not in meta.columns:
        fig = go.Figure()
        fig.add_annotation(text="No geographic coordinates available.", showarrow=False)
        return apply_theme(fig, height=500)

    valid_coords = meta.dropna(subset=["lat", "lng"]).copy()
    if valid_coords.empty:
        fig = go.Figure()
        fig.add_annotation(text="No geographic coordinates available.", showarrow=False)
        return apply_theme(fig, height=500)

    # Size buildings by floor area within reasonable bounds
    valid_coords["size_mapped"] = valid_coords["sqm"].fillna(valid_coords["sqm"].median() or 500)
    valid_coords["size_mapped"] = np.clip(valid_coords["size_mapped"], 100, 40000)

    fig = px.scatter_map(
        valid_coords,
        lat="lat",
        lon="lng",
        color=color_by,
        size="size_mapped",
        hover_name="building_id",
        hover_data={
            "site_id": True,
            "primaryspaceusage": True,
            "sqm": ":,.0f",
            "yearbuilt": True,
            "lat": False,
            "lng": False,
            "size_mapped": False,
        },
        color_discrete_sequence=PALETTE,
        zoom=2.2,
        map_style="open-street-map",
        title="Building Locations (point size shows floor area)",
    )
    fig.update_layout(height=520, margin={"l": 0, "r": 0, "t": 40, "b": 0})
    return fig


def space_usage_bar(meta: pd.DataFrame) -> go.Figure:
    """Simple clean horizontal bar chart showing building counts by space usage."""
    usage_counts = meta["primaryspaceusage"].value_counts().reset_index()
    usage_counts.columns = ["Building Type", "Count"]
    usage_counts = usage_counts.sort_values("Count", ascending=True)

    fig = px.bar(
        usage_counts,
        x="Count",
        y="Building Type",
        orientation="h",
        color_discrete_sequence=[PALETTE[0]],
        title="Number of Buildings by Building Type",
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Number of Buildings", yaxis_title="")
    return apply_theme(fig, height=380)


def distribution_histogram(
    df: pd.DataFrame,
    column: str,
    title: str,
    nbins: int = 30,
    color_idx: int = 0,
    x_label: str | None = None,
) -> go.Figure:
    """Simple clean histogram distribution without cluttering marginal boxplots."""
    clean_series = df[column].dropna()
    fig = px.histogram(
        clean_series,
        x=column,
        nbins=nbins,
        color_discrete_sequence=[PALETTE[color_idx % len(PALETTE)]],
        title=title,
    )
    fig.update_layout(
        xaxis_title=x_label or column.capitalize(),
        yaxis_title="Number of Buildings",
        bargap=0.08,
    )
    return apply_theme(fig, height=340)


def utility_totals_bar(totals_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart showing aggregate recorded consumption by meter type."""
    sorted_df = totals_df.sort_values("Total Consumption", ascending=True)
    fig = px.bar(
        sorted_df,
        y="Meter Type",
        x="Total Consumption",
        orientation="h",
        color="Total Consumption",
        color_continuous_scale="Blues",
        title="Total Reading by Meter Type (2016–2017)",
    )
    fig.update_layout(
        yaxis_title="",
        xaxis_title="Total reading (units differ by meter type)",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=360)


# =============================================================================
# PAGE 2: ENERGY ANALYTICS CHARTS
# =============================================================================

def site_consumption_bar(site_totals_df: pd.DataFrame, utility_name: str) -> go.Figure:
    """Campus-level cumulative energy comparison bar chart."""
    if site_totals_df.empty or "Site" not in site_totals_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No readings for this meter type at any site.", showarrow=False)
        return apply_theme(fig, height=380)

    fig = px.bar(
        site_totals_df,
        x="Site",
        y="Total Consumption",
        color="Total Consumption",
        color_continuous_scale="Teal",
        hover_data={"Buildings Count": True},
        title=f"Total {utility_name.capitalize()} Use by Site (2016–2017)",
    )
    fig.update_layout(
        xaxis_title="Site",
        yaxis_title="Total Use",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=380)


def top_consumers_bar(top_df: pd.DataFrame, title: str = "Buildings That Use the Most") -> go.Figure:
    """Clean ranked horizontal bar chart of the highest consuming facilities."""
    if top_df.empty or "building" not in top_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No building readings available.", showarrow=False)
        return apply_theme(fig, height=360)

    sorted_df = top_df.sort_values("total_consumption", ascending=True)
    fig = px.bar(
        sorted_df,
        y="building",
        x="total_consumption",
        orientation="h",
        color="total_consumption",
        color_continuous_scale="Reds",
        hover_data={"share_pct": ":.2f"},
        labels={"building": "Building", "total_consumption": "Total Use", "share_pct": "Share of Total (%)"},
        title=title,
    )
    fig.update_layout(
        yaxis_title="",
        xaxis_title="Total Use (2016–2017)",
        coloraxis_showscale=False,
    )
    return apply_theme(fig, height=max(360, len(top_df) * 25))


def box_by_group(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str = "",
    y_label: str = "",
) -> go.Figure:
    """Box plot showing distribution variance across facility usage categories."""
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=x_col,
        color_discrete_sequence=PALETTE,
        title=title,
    )
    fig.update_layout(
        showlegend=False,
        xaxis_tickangle=-35,
        xaxis_title=x_label,
        yaxis_title=y_label,
    )
    return apply_theme(fig, height=400)


def monthly_trend_chart(
    monthly_df: pd.DataFrame,
    title: str = "Monthly Total",
) -> go.Figure:
    """Clean monthly trend line with markers showing consumption progression."""
    fig = go.Figure()
    for i, col in enumerate(monthly_df.columns):
        fig.add_trace(
            go.Scatter(
                x=monthly_df.index.strftime("%b %Y"),
                y=monthly_df[col],
                mode="lines+markers",
                name=col,
                line={"color": PALETTE[i % len(PALETTE)], "width": 2.5},
                marker={"size": 7},
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Monthly Total",
    )
    return apply_theme(fig, height=380)


def seasonal_bar_chart(season_df: pd.DataFrame, utility_name: str) -> go.Figure:
    """Clean seasonal average comparison bar chart."""
    fig = px.bar(
        season_df,
        x="Season",
        y=f"{utility_name.capitalize()} Total",
        color="Season",
        color_discrete_map={
            "Winter": "#4575b4",
            "Spring": "#74add1",
            "Summer": "#f46d43",
            "Autumn": "#fdae61",
        },
        title=f"Average Monthly {utility_name.capitalize()} Use by Season",
    )
    fig.update_layout(showlegend=False, yaxis_title="Average Monthly Total", xaxis_title="")
    return apply_theme(fig, height=380)


# =============================================================================
# PAGE 3: METER EXPLORER CHARTS
# =============================================================================

def timeseries_line(
    df: pd.DataFrame,
    columns: list[str],
    title: str = "Meter Readings Over Time",
    y_label: str = "Reading",
) -> go.Figure:
    """Simple clean interactive time-series line chart (no clunky range slider)."""
    fig = go.Figure()
    for i, col in enumerate(columns):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                mode="lines",
                name=col,
                line={"color": PALETTE[i % len(PALETTE)], "width": 1.5},
                opacity=0.85,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_label,
    )
    return apply_theme(fig, height=420)


def diurnal_profile_chart(
    profile_df: pd.DataFrame,
    title: str = "Average Use Through the Day",
) -> go.Figure:
    """Clean 24-hour diurnal profile curve with hourly markers."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=profile_df.index,
            y=profile_df["mean"],
            mode="lines+markers",
            name="Average",
            line={"color": PALETTE[0], "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Hour of Day (00:00 - 23:00)",
        yaxis_title="Average Reading",
        xaxis={"dtick": 2},
    )
    return apply_theme(fig, height=360)


def weekday_vs_weekend_chart(
    s_weekday: pd.Series,
    s_weekend: pd.Series,
    title: str = "Weekday vs Weekend",
) -> go.Figure:
    """Clean comparative load profile contrasting operational days vs weekends."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s_weekday.index,
            y=s_weekday.values,
            mode="lines+markers",
            name="Weekday (Mon–Fri)",
            line={"color": PALETTE[1], "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s_weekend.index,
            y=s_weekend.values,
            mode="lines+markers",
            name="Weekend (Sat–Sun)",
            line={"color": PALETTE[2], "width": 2.5, "dash": "dash"},
            marker={"size": 6},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Hour of Day (00:00 - 23:00)",
        yaxis_title="Average Reading",
        xaxis={"dtick": 2},
    )
    return apply_theme(fig, height=360)


def hour_dow_heatmap(
    pivot_df: pd.DataFrame,
    title: str = "Average Use by Hour and Day of the Week",
) -> go.Figure:
    """2D Heatmap visualizing weekly operational rhythms."""
    fig = px.imshow(
        pivot_df,
        aspect="auto",
        color_continuous_scale=HEATMAP_COLORSCALE,
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Average Reading"},
        title=title,
    )
    fig.update_layout(
        xaxis={"dtick": 2},
        margin={"l": 40, "r": 40, "t": 50, "b": 40},
        height=360,
    )
    return fig


# =============================================================================
# PAGE 4: WEATHER & CLIMATE CHARTS
# =============================================================================

def weather_timeseries_line(
    df: pd.DataFrame,
    var_col: str,
    site: str,
    var_label: str | None = None,
) -> go.Figure:
    """Clean line chart for a meteorological variable over time."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    if site == "All Sites" or ("site_id" in df.columns and df["site_id"].nunique() > 1):
        plot_df = df.groupby("timestamp", as_index=False)[var_col].mean()
    else:
        plot_df = df

    fig = px.line(
        plot_df,
        x="timestamp",
        y=var_col,
        title=f"{var_label or var_col} Over Time — {site_label}",
        color_discrete_sequence=["#2b8cbe"],
    )
    fig.update_layout(xaxis_title="Date", yaxis_title=var_label or var_col)
    return apply_theme(fig, height=360)


def weather_month_hour_heatmap(p_table: pd.DataFrame, site: str) -> go.Figure:
    """Clean 2D temperature heatmap across Month × Hour of Day."""
    fig = px.imshow(
        p_table,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        labels={"x": "Hour of Day", "y": "Month", "color": "Temperature (°C)"},
        title=f"Average Outdoor Temperature by Month and Hour — {site}",
    )
    fig.update_layout(height=380, xaxis={"dtick": 2})
    return fig


def weather_correlation_heatmap(weather: pd.DataFrame, site: str) -> go.Figure:
    """Correlation matrix across atmospheric observation variables."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    site_w = (
        weather[weather["site_id"] == site]
        if ("site_id" in weather.columns and site != "All Sites")
        else weather
    )
    numeric_w = site_w.select_dtypes(include="number")
    corr = numeric_w.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Correlation Between Weather Measurements — {site_label}",
    )
    return apply_theme(fig, height=420)


def energy_vs_temperature_scatter(
    df_daily: pd.DataFrame,
    meter_name: str,
    site: str,
) -> go.Figure:
    """Clean scatter plot of daily consumption against outdoor temperature."""
    site_label = "All Sites" if site == "All Sites" else f"Site: {site}"
    fig = px.scatter(
        df_daily,
        x="temperature",
        y="consumption",
        color_discrete_sequence=[PALETTE[3]],
        opacity=0.55,
        title=f"Daily {meter_name.capitalize()} Use vs Outdoor Temperature — {site_label}",
        labels={
            "temperature": "Daily Average Temperature (°C)",
            "consumption": f"Daily {meter_name.capitalize()} Total",
        },
    )
    return apply_theme(fig, height=400)


# =============================================================================
# PAGE 5: BUILDING PROFILE CHARTS
# =============================================================================

def peer_benchmark_histogram(
    peers: pd.DataFrame,
    col: str,
    building_val: float | None,
    building_id: str,
    usage: str,
    title: str,
    x_label: str,
    color_hex: str = "#8da0cb",
    nbins: int = 25,
) -> go.Figure:
    """Clean peer benchmark histogram with a clear marker line for the selected building."""
    fig = px.histogram(
        peers,
        x=col,
        nbins=nbins,
        title=title,
        labels={col: x_label},
        color_discrete_sequence=[color_hex],
    )
    if building_val is not None and pd.notna(building_val):
        fig.add_vline(
            x=float(building_val),
            line_dash="dash",
            line_color="#e11d48",
            line_width=2.5,
            annotation_text=f"This building: {building_val:,.1f}",
            annotation_position="top right",
        )
    fig.update_layout(yaxis_title="Number of Buildings", bargap=0.08)
    return apply_theme(fig, height=350)


# =============================================================================
# PAGE 6: DATA AUDIT CHARTS
# =============================================================================

def missing_comparison_bar(audit_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing missing data points before and after cleaning."""
    fig = px.bar(
        audit_df,
        x="Meter Type",
        y=["Missing Before Cleaning", "Missing After Cleaning"],
        barmode="group",
        color_discrete_map={"Missing Before Cleaning": "#ef4444", "Missing After Cleaning": "#3b82f6"},
        title="Missing Readings Before and After Cleaning",
    )
    fig.update_layout(
        yaxis_title="Number of Missing Readings",
        xaxis_title="",
        legend_title="",
    )
    return apply_theme(fig, height=360)
