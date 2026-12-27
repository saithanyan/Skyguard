"""SKYGUARD Streamlit Application — Milestone 1: Project Foundation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import APP_SUBTITLE, APP_TITLE, SIMULATION_NOTICE
from dashboard.data_loader import (
    compute_object_category_counts,
    load_correlated_observations,
)


def main() -> None:
    """Render the Milestone 1 SKYGUARD monitoring foundation dashboard."""
    st.set_page_config(
        page_title="SKYGUARD | Drone Security Foundation",
        page_icon="🛡️",
        layout="wide",
    )

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)
    st.info(SIMULATION_NOTICE)

    df, frames_meta, telemetry_meta = load_correlated_observations()

    if df.empty:
        st.error("No correlated simulated frames or telemetry records were found.")
        return

    _render_monitoring_status(df, frames_meta, telemetry_meta)
    st.divider()

    filtered_df = _render_sidebar_filters(df)

    _render_summary_metrics(df, filtered_df)
    st.divider()

    col_left, col_right = st.columns([1, 2])
    with col_left:
        _render_object_categories(filtered_df)
    with col_right:
        _render_observation_timeline_chart(filtered_df)

    st.divider()
    _render_observation_table(filtered_df)


def _render_monitoring_status(
    df: pd.DataFrame,
    frames_meta: dict,
    telemetry_meta: dict,
) -> None:
    """Display basic simulated monitoring status and fleet health."""
    st.subheader("Basic Monitoring Status")

    active_drones = sorted(df["drone_id"].unique().tolist())
    latest_ts = df["timestamp_dt"].max().strftime("%Y-%m-%d %H:%M UTC")
    avg_battery = df["battery_pct"].mean()
    avg_altitude = df["altitude_m"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("System Status", "SIMULATION ACTIVE")
    c2.metric("Simulated Drones", f"{len(active_drones)} ({', '.join(active_drones)})")
    c3.metric("Avg Fleet Battery", f"{avg_battery:.1f}%")
    c4.metric("Latest Observation", latest_ts)

    st.caption(
        f"Dataset: `{frames_meta.get('dataset_name', 'unknown')}` | "
        f"Telemetry: `{telemetry_meta.get('dataset_name', 'unknown')}` | "
        f"Avg Altitude: `{avg_altitude:.1f} m` | Synthetic Data: `True`"
    )


def _render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filters and return the filtered DataFrame."""
    st.sidebar.header("Observation Filters")

    zones = ["All"] + sorted(df["zone"].unique().tolist())
    selected_zone = st.sidebar.selectbox("Monitoring Zone", zones)

    drones = ["All"] + sorted(df["drone_id"].unique().tolist())
    selected_drone = st.sidebar.selectbox("Simulated Drone", drones)

    categories = ["All"] + sorted(df["primary_category"].unique().tolist())
    selected_category = st.sidebar.selectbox("Primary Object Category", categories)

    filtered = df.copy()
    if selected_zone != "All":
        filtered = filtered[filtered["zone"] == selected_zone]
    if selected_drone != "All":
        filtered = filtered[filtered["drone_id"] == selected_drone]
    if selected_category != "All":
        filtered = filtered[filtered["primary_category"] == selected_category]

    return filtered


def _render_summary_metrics(full_df: pd.DataFrame, filtered_df: pd.DataFrame) -> None:
    """Display top-level frame and telemetry metrics."""
    category_counts = compute_object_category_counts(filtered_df)
    non_empty_categories = category_counts[category_counts["category"] != "none"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Simulated Frames", len(full_df))
    m2.metric("Displayed Observations", len(filtered_df))
    m3.metric("Zones Covered", filtered_df["zone"].nunique())
    m4.metric("Detected Object Categories", len(non_empty_categories))


def _render_object_categories(df: pd.DataFrame) -> None:
    """Display object category counts as a bar chart and summary table."""
    st.subheader("Object Categories")
    counts_df = compute_object_category_counts(df)
    if counts_df.empty:
        st.write("No observations match the current filters.")
        return

    chart_df = counts_df.set_index("category")
    st.bar_chart(chart_df["count"])
    st.dataframe(counts_df, use_container_width=True, hide_index=True)


def _render_observation_timeline_chart(df: pd.DataFrame) -> None:
    """Display observation frequency across the simulated timeline."""
    st.subheader("Observation Timeline")
    if df.empty:
        st.write("No timeline data for the current filters.")
        return

    timeline_df = df.copy()
    timeline_df["hour_bucket"] = timeline_df["timestamp_dt"].dt.floor("h")
    hourly_counts = (
        timeline_df.groupby(["hour_bucket", "primary_category"])
        .size()
        .unstack(fill_value=0)
    )
    st.bar_chart(hourly_counts)


def _render_observation_table(df: pd.DataFrame) -> None:
    """Display correlated frame observations and drone telemetry."""
    st.subheader("Correlated Observations & Telemetry Log")
    if df.empty:
        st.write("No records match the selected filters.")
        return

    display_cols = [
        "timestamp",
        "frame_id",
        "telemetry_id",
        "drone_id",
        "zone",
        "primary_category",
        "object_labels",
        "activity",
        "altitude_m",
        "battery_pct",
        "flight_mode",
        "frame_description",
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
