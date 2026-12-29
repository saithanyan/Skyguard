"""Shared page execution helpers for SKYGUARD multipage routing."""

from __future__ import annotations

import os
from typing import Any, Callable

import streamlit as st

from config.settings import DB_PATH, SIMULATION_NOTICE, get_configured_database_url
from dashboard.mission_context import resolve_active_mission
from database.db import SkyguardDatabase


def get_database() -> SkyguardDatabase:
    """Return a read-ready SkyguardDatabase handle (PostgreSQL if configured, else SQLite)."""
    configured_path = os.environ.get("SKYGUARD_DB_PATH")
    if configured_path:
        return SkyguardDatabase(db_path=configured_path)
    pg_url = get_configured_database_url()
    if pg_url:
        return SkyguardDatabase(database_url=pg_url)
    return SkyguardDatabase(db_path=DB_PATH)


def set_active_context(
    db: SkyguardDatabase,
    active_mid: str | None,
    active_mission: dict[str, Any] | None,
) -> None:
    """Store the current run's database and active mission context for page scripts."""
    st.session_state["_sg_context"] = (db, active_mid, active_mission)


def get_active_context() -> tuple[SkyguardDatabase, str | None, dict[str, Any] | None]:
    """Retrieve the current run's database and active mission context."""
    ctx = st.session_state.get("_sg_context")
    if ctx is not None:
        return ctx
    db = get_database()
    active_mid, active_mission, _ = resolve_active_mission(db)
    return db, active_mid, active_mission


def run_operational_page(renderer: Callable[..., None]) -> None:
    """Render the operational notice, mission status banners, and target operational page."""
    db, active_mid, active_mission = get_active_context()

    st.markdown(
        f'<div class="sg-notice"><strong>OPERATIONAL NOTICE:</strong> {SIMULATION_NOTICE} '
        f"Vision Intelligence uses offline evaluation or imported mission images rather than live drone feeds.</div>",
        unsafe_allow_html=True,
    )

    if active_mid is None or active_mission is None:
        st.info("No missions are currently stored in the database. Create one in Mission Datasets.")
        return

    status = active_mission.get("status", "ready")
    if status == "processing":
        st.warning(
            f"Mission '{active_mission['name']}' is currently **processing**. "
            "Operational views may be incomplete until processing finishes."
        )
    elif status == "failed":
        st.error(
            f"Mission '{active_mission['name']}' has status **failed**. "
            "Select another ready mission or re-import the dataset."
        )

    renderer(db, mission_id=active_mid)
