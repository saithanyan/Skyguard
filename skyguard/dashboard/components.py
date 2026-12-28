"""Reusable, presentation-only enterprise UI components and charts for SKYGUARD."""

from __future__ import annotations

from collections import Counter
import html
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.theme import badge_html


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page header with title, subtitle, and subtle divider."""
    st.markdown(
        f"""
        <div class="sg-page-header">
            <h1 class="sg-page-title">{title}</h1>
            <p class="sg-page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(label: str, tone: str = "blue") -> str:
    """Return an HTML status pill badge ('red', 'amber', 'green', or 'blue')."""
    return badge_html(label, tone=tone)


def render_kpi_card(
    col: Any,
    label: str,
    value: int | str,
    description: str,
    meta: str,
    accent: str = "",
) -> None:
    """Render a clean, consistent enterprise KPI card inside a Streamlit column."""
    accent_cls = f"sg-kpi-card-{accent}" if accent else ""
    col.markdown(
        f'<div class="sg-kpi-card {accent_cls}">'
        f'<div class="sg-kpi-label">{label}</div>'
        f'<div class="sg-kpi-value">{value}</div>'
        f'<div class="sg-kpi-desc">{description}</div>'
        f'<div class="sg-kpi-meta">{meta}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_mission_summary_bar(
    name: str,
    status: str,
    source_type: str,
    time_range: str,
    last_processed: str,
) -> None:
    """Render a concise mission metadata strip for operational headers."""
    tone = "green" if status.lower() == "ready" else ("amber" if status.lower() == "processing" else "red")
    st.markdown(
        f"""
        <div class="sg-card sg-card-info" style="padding:12px 16px;">
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">
                <div>{badge_html(status.upper(), tone)} <strong>{name}</strong></div>
                <div style="font-size:0.82rem; color:#94A3B8;">
                    Source: <strong>{source_type}</strong> &bull;
                    Window: <strong>{time_range}</strong> &bull;
                    Last Processed: <strong>{last_processed}</strong>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_card(
    title: str,
    category_label: str,
    severity_label: str,
    zone: str,
    timestamp_str: str,
    description: str,
    why_matters: str,
    recommendation: str,
    tone: str = "amber",
) -> None:
    """Render an operator-friendly security/operational alert card."""
    card_cls = "sg-card-threat" if tone == "red" else "sg-card-warning"
    badges = (
        f"{badge_html(category_label, tone)}"
        f"{badge_html(severity_label, tone)}"
        f"{badge_html(zone, 'blue')}"
    )
    st.markdown(
        f'<div class="sg-card {card_cls}">'
        f"<div>{badges} <strong>{html.escape(title)}</strong></div>"
        f'<div style="font-size:0.88rem; color:#E2E8F0; margin-top:8px;">{html.escape(description)}</div>'
        f'<div style="font-size:0.83rem; color:#CBD5E1; margin-top:6px; line-height:1.5;">'
        f"<strong>Why this matters:</strong> {html.escape(why_matters)}<br/>"
        f"<strong>Recommended action:</strong> {html.escape(recommendation)}"
        f"</div>"
        f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">Flagged at {html.escape(timestamp_str)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_observation_row(
    title: str,
    zone: str,
    flight_badge_html: str,
    description: str,
    timestamp_str: str,
    activity_label: str,
    drone_id: str,
) -> None:
    """Render a scannable monitoring observation entry."""
    st.markdown(
        f'<div class="sg-card sg-card-info">'
        f"<div>{badge_html(zone, 'blue')}{flight_badge_html} <strong>{html.escape(title)}</strong></div>"
        f'<div style="font-size:0.9rem; color:#E2E8F0; margin-top:6px;">{html.escape(description)}</div>'
        f'<div style="font-size:0.8rem; color:#94A3B8; margin-top:6px;">'
        f"Observed: {html.escape(timestamp_str)} &bull; Activity: {html.escape(activity_label)} &bull; Drone: {html.escape(drone_id)}"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def render_timeline_entry(timestamp_str: str, tag: str, zone: str, summary: str) -> None:
    """Render a single chronological timeline bullet item."""
    st.markdown(f"- **{timestamp_str}** [{tag} &bull; {zone}]: {summary}")


def render_vertical_timeline(entries: list[dict[str, str]]) -> None:
    """Render a structured vertical timeline of operator-friendly events.

    Each entry dict accepts: title, timestamp, zone, category, description,
    optional meta, and optional tone ('blue', 'amber', 'red').
    """
    if not entries:
        return
    blocks: list[str] = ['<div class="sg-timeline">']
    for item in entries:
        tone = item.get("tone", "blue")
        dot_cls = (
            "sg-timeline-dot-red"
            if tone == "red"
            else ("sg-timeline-dot-amber" if tone == "amber" else "")
        )
        cat_badge = badge_html(html.escape(item["category"]), tone) if item.get("category") else ""
        zone_badge = badge_html(html.escape(item["zone"]), "blue") if item.get("zone") else ""
        meta_html = (
            f'<div style="font-size:0.76rem; color:#94A3B8; margin-top:4px;">{html.escape(item["meta"])}</div>'
            if item.get("meta")
            else ""
        )
        blocks.append(
            f'<div class="sg-timeline-item">'
            f'<span class="sg-timeline-dot {dot_cls}"></span>'
            f'<div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:6px;">'
            f'<div>{cat_badge}{zone_badge}<strong style="font-size:0.9rem; color:#F8FAFC;">{html.escape(item["title"])}</strong></div>'
            f'<span style="font-size:0.76rem; color:#94A3B8;">{html.escape(item["timestamp"])}</span>'
            f"</div>"
            f'<div style="font-size:0.84rem; color:#CBD5E1; margin-top:4px; line-height:1.45;">{html.escape(item["description"])}</div>'
            f"{meta_html}"
            f"</div>"
        )
    blocks.append("</div>")
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_selectable_card(
    title: str,
    description: str,
    meta_line: str,
    badges: list[tuple[str, str]],
    card_cls: str = "sg-card-info",
    is_selected: bool = False,
) -> None:
    """Render an escaped, zero-indent HTML card so Markdown never parses it as code."""
    sel_cls = "sg-card-selected" if is_selected else ""
    badge_parts = [badge_html("Selected", "blue")] if is_selected else []
    badge_parts.extend(badge_html(html.escape(label), tone) for label, tone in badges)
    badges_str = "".join(badge_parts)
    html_str = (
        f'<div class="sg-card {card_cls} {sel_cls}">'
        f"<div>{badges_str}</div>"
        f'<div style="font-size:0.95rem; font-weight:600; color:#F8FAFC; margin-top:6px;">{html.escape(title)}</div>'
        f'<div style="font-size:0.84rem; color:#CBD5E1; margin-top:4px; line-height:1.45;">{html.escape(description)}</div>'
        f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">{html.escape(meta_line)}</div>'
        f"</div>"
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_empty_state(title: str, message: str) -> None:
    """Render a consistent operator-friendly empty state card."""
    st.markdown(
        f'<div class="sg-card sg-card-info">'
        f"<div>{badge_html('No Records', 'blue')} <strong>{html.escape(title)}</strong></div>"
        f'<div style="font-size:0.88rem; color:#CBD5E1; margin-top:6px;">{html.escape(message)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_error_state(title: str, message: str) -> None:
    """Render a consistent operator-friendly error state card."""
    st.markdown(
        f'<div class="sg-card sg-card-threat">'
        f"<div>{badge_html('Error', 'red')} <strong>{html.escape(title)}</strong></div>"
        f'<div style="font-size:0.88rem; color:#FCA5A5; margin-top:6px;">{html.escape(message)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_technical_details(title: str, fields: dict[str, Any]) -> None:
    """Render expandable key/value technical metadata for operators who inspect raw fields."""
    with st.expander(title):
        lines = [f"**{k}:** `{v}`" for k, v in fields.items() if v is not None]
        if lines:
            st.markdown("  \n".join(lines))
        else:
            st.caption("No technical metadata available.")


def render_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color: str = "#3B82F6",
    height: int = 180,
) -> None:
    """Render a compact, dark-themed Altair bar chart matching the SKYGUARD palette."""
    chart = (
        alt.Chart(df)
        .mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                f"{x_col}:N",
                sort=None,
                axis=alt.Axis(
                    title=None,
                    labelColor="#94A3B8",
                    labelAngle=-30,
                    labelFontSize=11,
                    domainColor="#1E293B",
                    tickColor="#1E293B",
                ),
            ),
            y=alt.Y(
                f"{y_col}:Q",
                axis=alt.Axis(
                    title=None,
                    labelColor="#94A3B8",
                    labelFontSize=11,
                    gridColor="#1E293B",
                    domainColor="#1E293B",
                    tickMinStep=1,
                ),
            ),
            tooltip=[x_col, y_col],
        )
        .properties(height=height, background="#111827")
        .configure_view(strokeWidth=0, fill="#111827")
    )
    st.altair_chart(chart, use_container_width=True)


# Backward-compatible alias used by existing operational views until Stage 4
render_light_bar_chart = render_bar_chart


def render_mission_charts(
    events: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> None:
    """Render meaningful charts derived strictly from stored mission events and alerts."""
    c_sev, c_cat, c_time = st.columns(3)

    with c_sev:
        st.markdown("**Alert Severity Distribution**")
        if alerts:
            sev_counts = Counter(a.get("severity", "LOW") for a in alerts)
            sev_df = pd.DataFrame(
                [{"Severity": s, "Count": sev_counts.get(s, 0)} for s in ("HIGH", "MEDIUM", "LOW")]
            )
            render_bar_chart(sev_df, "Severity", "Count", color="#DC2626", height=180)
        else:
            render_empty_state("No Alerts", "Zero alerts raised in this mission.")

    with c_cat:
        st.markdown("**Object Category Distribution**")
        if events:
            cat_counts = Counter(
                "Clear Sweep" if e.get("object_category") == "none" else e.get("object_category", "unknown").title()
                for e in events
            )
            cat_df = pd.DataFrame(
                [{"Category": k, "Observations": v} for k, v in sorted(cat_counts.items())]
            )
            render_bar_chart(cat_df, "Category", "Observations", color="#3B82F6", height=180)
        else:
            render_empty_state("No Observations", "No events recorded for this mission.")

    with c_time:
        st.markdown("**Mission Activity Over Time**")
        if events:
            df_ev = pd.DataFrame(events)
            df_ev["ts"] = pd.to_datetime(df_ev["timestamp"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")
            df_ev = df_ev.dropna(subset=["ts"])
            if not df_ev.empty:
                df_ev["hour_ist"] = df_ev["ts"].dt.floor("h").dt.strftime("%d %b %H:%M")
                hourly_df = df_ev.groupby("hour_ist").size().reset_index(name="Observations")
                render_bar_chart(hourly_df, "hour_ist", "Observations", color="#10B981", height=180)
            else:
                render_empty_state("Invalid Timestamps", "No parseable timestamps available.")
        else:
            render_empty_state("No Timeline Data", "No events recorded for this mission.")
