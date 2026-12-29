"""SKYGUARD — Enterprise Drone Security Operations Platform."""

from __future__ import annotations

import streamlit as st

from dashboard.mission_context import resolve_active_mission
from dashboard.page_runner import get_database, set_active_context
from dashboard.theme import inject_theme, render_sidebar_brand

APP_VERSION = "v1.0"

# Ordered route specifications: (script_path, title, url_path, is_default, nav_group)
PAGE_GROUPED_SPECS: list[tuple[str, str, str | None, bool, str]] = [
    ("pages/home.py", "Home", None, True, "OPERATIONS"),
    ("pages/overview.py", "Overview", "overview", False, "OPERATIONS"),
    ("pages/monitoring.py", "Monitoring", "monitoring", False, "OPERATIONS"),
    ("pages/alert-centre.py", "Alert Centre", "alert-centre", False, "OPERATIONS"),
    ("pages/incident-management.py", "Incident Management", "incident-management", False, "OPERATIONS"),
    ("pages/entity-tracking.py", "Entity Tracking", "entity-tracking", False, "INTELLIGENCE"),
    ("pages/vision-intelligence.py", "Vision Intelligence", "vision-intelligence", False, "INTELLIGENCE"),
    ("pages/security-analyst.py", "Security Analyst", "security-analyst", False, "INTELLIGENCE"),
    ("pages/mission-datasets.py", "Mission Datasets", "mission-datasets", False, "MANAGEMENT"),
    ("pages/system-information.py", "System Information", "system-information", False, "MANAGEMENT"),
]

# Backward-compatible flat spec list for route verification
PAGE_SPECS: list[tuple[str, str, str | None, bool]] = [
    (path, title, url_path, is_default)
    for path, title, url_path, is_default, _ in PAGE_GROUPED_SPECS
]


def _build_grouped_pages() -> dict[str, list[st.Page]]:
    """Return grouped Streamlit multipage route definitions for SKYGUARD."""
    grouped: dict[str, list[st.Page]] = {
        "OPERATIONS": [],
        "INTELLIGENCE": [],
        "MANAGEMENT": [],
    }
    for path, title, url_path, is_default, group in PAGE_GROUPED_SPECS:
        page = (
            st.Page(path, title=title, default=True)
            if is_default
            else st.Page(path, title=title, url_path=url_path)
        )
        grouped[group].append(page)
    return grouped


def main() -> None:
    """Render the SKYGUARD Enterprise Drone Security Operations Platform."""
    st.set_page_config(
        page_title="SKYGUARD | Drone Security Operations",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    # Apply any pending programmatic mission switch before widgets instantiate
    if "pending_mission_id" in st.session_state:
        pending_mid = st.session_state.pop("pending_mission_id")
        st.session_state["active_mission_id"] = pending_mid
        st.session_state["mission_selector_box"] = pending_mid

    render_sidebar_brand()

    pg = st.navigation(_build_grouped_pages(), position="sidebar", expanded=True)

    try:
        db = get_database()
        active_mid, active_mission, _ = resolve_active_mission(db)
    except Exception as exc:
        st.error(f"Failed to connect to SKYGUARD SQLite database: {exc}")
        return

    if not st.session_state.get("_sg_startup_backfill_done"):
        try:
            from vision.video_helper import ensure_startup_video_backfill

            ensure_startup_video_backfill(db)
        except Exception:
            pass
        st.session_state["_sg_startup_backfill_done"] = True

    set_active_context(db, active_mid, active_mission)

    pg.run()


if __name__ == "__main__":
    main()
