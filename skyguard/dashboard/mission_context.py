"""Shared Streamlit mission context and sidebar mission selector."""

from __future__ import annotations

from typing import Any

import streamlit as st

from agents.conversation_memory import ConversationMemory
from config.settings import DEFAULT_MISSION_ID
from dashboard.theme import badge_html
from database.db import SkyguardDatabase


def resolve_active_mission(
    db: SkyguardDatabase,
) -> tuple[str | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Resolve, validate, and render the active mission selector in Streamlit sidebar.

    Handles deleted, failed, processing, or empty mission lists safely without
    silently falling back to another mission's data when a valid mission is selected.
    """
    missions = db.list_missions()
    if not missions:
        st.session_state.pop("active_mission_id", None)
        return None, None, []

    missions_by_id = {m["mission_id"]: m for m in missions}
    ready_missions = [m for m in missions if m.get("status") == "ready"]

    current_mid = st.session_state.get("active_mission_id")
    if not current_mid or current_mid not in missions_by_id:
        qp_mid = st.query_params.get("mission")
        if isinstance(qp_mid, list):
            qp_mid = qp_mid[0] if qp_mid else None
        persisted_mid = None
        if not qp_mid or qp_mid not in missions_by_id:
            try:
                persisted_mid = db.get_app_state("last_active_mission_id")
            except Exception:
                persisted_mid = None

        if qp_mid and qp_mid in missions_by_id:
            current_mid = qp_mid
        elif persisted_mid and persisted_mid in missions_by_id:
            current_mid = persisted_mid
        else:
            fallback = ready_missions[0] if ready_missions else missions[0]
            current_mid = fallback["mission_id"]
        st.session_state["active_mission_id"] = current_mid

    # Build selector labels showing status clearly when non-ready
    ordered_ids = [m["mission_id"] for m in missions]
    labels = {
        m["mission_id"]: (
            f"{m['name']}"
            if m.get("status") == "ready"
            else f"{m['name']} [{m.get('status', 'unknown').upper()}]"
        )
        for m in missions
    }

    if (
        "mission_selector_box" not in st.session_state
        or st.session_state["mission_selector_box"] not in missions_by_id
    ):
        st.session_state["mission_selector_box"] = current_mid

    selected_mid = st.sidebar.selectbox(
        "Active Mission",
        options=ordered_ids,
        format_func=lambda mid: labels[mid],
        key="mission_selector_box",
    )

    if selected_mid != st.session_state.get("active_mission_id"):
        st.session_state["active_mission_id"] = selected_mid

    try:
        if db.get_app_state("last_active_mission_id") != selected_mid:
            db.set_app_state("last_active_mission_id", selected_mid)
    except Exception:
        pass
    try:
        if st.query_params.get("mission") != selected_mid:
            st.query_params["mission"] = selected_mid
    except Exception:
        pass

    active_mission = missions_by_id[selected_mid]
    status = active_mission.get("status", "ready").lower()
    tone = "green" if status == "ready" else ("amber" if status == "processing" else "red")
    location_txt = (active_mission.get("location") or "").strip()
    location_line = (
        f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:4px;">Location: <strong style="color:#CBD5E1;">{location_txt}</strong></div>'
        if location_txt
        else ""
    )
    st.sidebar.markdown(
        f'<div style="margin: 2px 0 10px 0;">{badge_html(f"Mission Status: {status.upper()}", tone)}{location_line}</div>',
        unsafe_allow_html=True,
    )
    return selected_mid, active_mission, missions


def get_mission_analyst_state(
    mission_id: str = DEFAULT_MISSION_ID,
) -> tuple[ConversationMemory, list[dict[str, Any]]]:
    """Return isolated ConversationMemory and chat_history for `mission_id`."""
    if "mission_memories" not in st.session_state:
        st.session_state.mission_memories = {}
    if "mission_chats" not in st.session_state:
        st.session_state.mission_chats = {}

    if mission_id not in st.session_state.mission_memories:
        st.session_state.mission_memories[mission_id] = ConversationMemory(mission_id=mission_id)
    if mission_id not in st.session_state.mission_chats:
        st.session_state.mission_chats[mission_id] = []

    memory = st.session_state.mission_memories[mission_id]
    chats = st.session_state.mission_chats[mission_id]

    # Mirror active mission's chat_history for backward compatibility
    st.session_state["chat_history"] = chats
    return memory, chats
