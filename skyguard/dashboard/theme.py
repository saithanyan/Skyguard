"""Enterprise dark navy & blue theme, branding, and formatting helpers for SKYGUARD."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import re
from zoneinfo import ZoneInfo

import streamlit as st

IST_TZ = ZoneInfo("Asia/Kolkata")

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    header[data-testid="stHeader"] {
        background-color: #0B1120;
        border-bottom: 1px solid #1E293B;
    }
    .block-container {
        padding-top: 4.5rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }
    h1 {
        color: #F8FAFC;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        margin-bottom: 0.25rem;
    }
    h2 {
        color: #F8FAFC;
        font-size: 1.25rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        margin-top: 1.5rem;
        margin-bottom: 0.6rem;
    }
    h3, h4 {
        color: #F8FAFC;
        font-size: 1.05rem;
        font-weight: 600;
    }
    p, li, span, label {
        color: #E2E8F0;
    }
    .sg-page-header {
        margin-bottom: 1.25rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid #1E293B;
    }
    .sg-page-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.015em;
        margin: 0 0 0.3rem 0;
    }
    .sg-page-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
        min-width: 295px;
    }
    div[data-testid="stSidebarContent"] {
        display: flex;
        flex-direction: column;
    }
    div[data-testid="stSidebarUserContent"] {
        order: 1;
        padding-top: 0.75rem;
        padding-bottom: 0.25rem;
    }
    div[data-testid="stSidebarNav"] {
        order: 2;
        padding-top: 0.25rem;
        border-top: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] span {
        white-space: normal;
        line-height: 1.3;
    }
    div[data-testid="stSidebarNav"] header,
    div[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #64748B;
        margin-top: 0.5rem;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 4px;
        color: #CBD5E1;
        font-weight: 500;
        font-size: 0.94rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(59, 130, 246, 0.14);
        color: #93C5FD;
    }
    div[data-testid="stSidebarNav"] a {
        border-radius: 6px;
        margin-bottom: 2px;
        color: #CBD5E1;
        font-weight: 500;
    }
    div[data-testid="stSidebarNav"] a:hover {
        background-color: rgba(59, 130, 246, 0.14);
        color: #93C5FD;
    }
    div[data-testid="stSidebarNav"] a[aria-current="page"] {
        background-color: rgba(37, 99, 235, 0.22);
        color: #F8FAFC;
        border-left: 3px solid #3B82F6;
    }
    div[data-testid="stExpander"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
    }
    .stButton > button[kind="primary"] {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #3B82F6;
        border-radius: 6px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        border-color: #60A5FA;
    }
    .stButton > button {
        border-radius: 6px;
        border: 1px solid #334155;
        background-color: #1E293B;
        color: #F8FAFC;
    }
    .stButton > button:hover {
        border-color: #3B82F6;
        color: #93C5FD;
    }
    .sg-brand {
        padding: 8px 4px 16px 4px;
        border-bottom: 1px solid #1E293B;
        margin-bottom: 14px;
    }
    .sg-brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #F8FAFC;
        margin: 0;
    }
    .sg-brand-sub {
        font-size: 0.76rem;
        color: #60A5FA;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-top: 2px;
    }
    .sg-kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-top: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 16px 18px;
        height: 100%;
    }
    .sg-kpi-card-red {
        border-top-color: #EF4444;
    }
    .sg-kpi-card-amber {
        border-top-color: #F59E0B;
    }
    .sg-kpi-card-green {
        border-top-color: #10B981;
    }
    .sg-kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .sg-kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 6px 0 4px 0;
    }
    .sg-kpi-desc {
        font-size: 0.84rem;
        color: #CBD5E1;
        line-height: 1.4;
    }
    .sg-kpi-meta {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 8px;
    }
    .sg-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .sg-card-threat {
        border-left: 4px solid #EF4444;
    }
    .sg-card-warning {
        border-left: 4px solid #F59E0B;
    }
    .sg-card-info {
        border-left: 4px solid #3B82F6;
    }
    .sg-card-healthy {
        border-left: 4px solid #10B981;
    }
    .sg-card-selected {
        background-color: #162238;
        border: 1px solid #3B82F6;
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25);
    }
    .sg-header-rule {
        border-bottom: 1px solid #1E293B;
        margin: 0.25rem 0 1.1rem 0;
    }
    .sg-timeline {
        border-left: 2px solid #1E293B;
        margin: 8px 0 12px 8px;
        padding-left: 16px;
    }
    .sg-timeline-item {
        position: relative;
        margin-bottom: 14px;
    }
    .sg-timeline-dot {
        position: absolute;
        left: -22px;
        top: 5px;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background-color: #3B82F6;
        border: 2px solid #0B1120;
    }
    .sg-timeline-dot-red {
        background-color: #EF4444;
    }
    .sg-timeline-dot-amber {
        background-color: #F59E0B;
    }
    .sg-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 4px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-right: 6px;
        text-transform: uppercase;
    }
    .sg-badge-red {
        background-color: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .sg-badge-amber {
        background-color: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .sg-badge-blue {
        background-color: rgba(59, 130, 246, 0.16);
        color: #93C5FD;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .sg-badge-green {
        background-color: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .sg-notice {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 4px solid #3B82F6;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 18px;
        font-size: 0.88rem;
        color: #CBD5E1;
    }
</style>
"""


def inject_theme() -> None:
    """Inject enterprise dark navy & blue CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render SKYGUARD logo and enterprise branding at the top of the sidebar."""
    st.sidebar.markdown(
        """
        <div class="sg-brand">
            <div style="display:flex; align-items:center; gap:10px;">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="2">
                    <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5z"/>
                    <circle cx="12" cy="12" r="3" fill="#3B82F6"/>
                </svg>
                <div>
                    <div class="sg-brand-title">SKYGUARD</div>
                    <div class="sg-brand-sub">DRONE SECURITY OPS</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, tone: str = "blue") -> str:
    """Return an HTML badge span with 'red', 'amber', 'green', or 'blue' styling."""
    cls = {
        "red": "sg-badge-red",
        "amber": "sg-badge-amber",
        "green": "sg-badge-green",
        "blue": "sg-badge-blue",
    }.get(tone, "sg-badge-blue")
    return f'<span class="sg-badge {cls}">{html.escape(str(label))}</span>'


def format_timestamp(ts: str | None) -> str:
    """Format an ISO-8601 timestamp into a human-readable IST string for operators."""
    if not ts:
        return "N/A"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_ist = dt.astimezone(IST_TZ)
        return dt_ist.strftime("%d %b %Y, %I:%M %p IST")
    except ValueError:
        return ts


def format_utc_timestamp(ts: str | None) -> str:
    """Format an ISO-8601 timestamp in UTC for Technical Details sections."""
    if not ts:
        return "N/A"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return ts


def humanize_label(raw_label: str | None) -> str:
    """Convert snake_case identifiers into readable display titles."""
    if not raw_label or raw_label == "none":
        return "Routine Clear Sweep"
    return raw_label.replace("_", " ").title()


def humanize_alert_category(classification: str | None) -> str:
    """Map internal alert classification codes to operator-friendly categories."""
    return {
        "security_threat": "Security Concern",
        "unusual_activity": "Unusual Activity",
        "operational": "Drone Operational Issue",
    }.get(classification or "", "Unusual Activity")


_RAW_ID_RE = re.compile(r"\s*\b(?:TRK|EVT|FRM|ALT|TEL|VIS)-[A-Z0-9-]+\b")


def sanitize_operator_text(text: str | None) -> str:
    """Remove raw internal reference codes from operator-facing descriptions."""
    if not text:
        return ""
    cleaned = _RAW_ID_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()
