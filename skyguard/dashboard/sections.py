"""Modular Streamlit UI sections for the SKYGUARD Unified Security Intelligence Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.security_analyst_agent import SecurityAnalystAgent
from agents.tools import AgentToolkit
from config.settings import VISION_MANIFEST_PATH, VISION_SAMPLES_DIR
from dashboard.theme import badge_html
from database.db import SkyguardDatabase


@st.cache_resource
def _get_lazy_vision_pipeline(_db_path: str):
    """Lazily load BLIP + CLIP VisionPipeline only when explicitly requested by the user."""
    from vision.vision_pipeline import VisionPipeline

    return VisionPipeline(db=SkyguardDatabase(db_path=_db_path))


def render_security_overview(db: SkyguardDatabase) -> None:
    """Section A: Security Overview metrics across frames, events, entities, and alerts."""
    st.subheader("A. Security Overview")
    try:
        counts = db.get_table_counts()
        alerts = db.query_alerts()
        events = db.query_events()
    except Exception as exc:
        st.error(f"Database error while loading Security Overview: {exc}")
        return

    threat_count = sum(1 for a in alerts if a.get("classification") == "security_threat")
    operational_count = sum(1 for a in alerts if a.get("classification") == "operational")
    latest_ts = events[-1]["timestamp"] if events else "N/A"

    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    r1_c1.metric("Total Processed Frames", counts.get("frames", 0))
    r1_c2.metric("Total Events", counts.get("events", 0))
    r1_c3.metric("Total Tracked Entities", counts.get("tracked_entities", 0))
    r1_c4.metric("Active Alerts", len(alerts))

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("Security Threat Alerts", threat_count)
    r2_c2.metric("Operational Alerts", operational_count)
    r2_c3.metric("Latest Observation", latest_ts)


def render_observation_timeline(db: SkyguardDatabase) -> None:
    """Section B: Chronological observation timeline with zone, category, and time filters."""
    st.subheader("B. Observation Timeline")
    try:
        all_events = db.query_events()
        telemetry_list = db.query_telemetry()
    except Exception as exc:
        st.error(f"Database error while loading Observation Timeline: {exc}")
        return

    if not all_events:
        st.info("No observations stored in the database yet.")
        return

    telemetry_by_frame = {t["frame_id"]: t for t in telemetry_list if t.get("frame_id")}

    zones = ["All"] + sorted({e["zone"] for e in all_events})
    categories = ["All"] + sorted({e["object_category"] for e in all_events})
    timestamps = sorted({e["timestamp"] for e in all_events})

    f1, f2, f3, f4 = st.columns(4)
    selected_zone = f1.selectbox("Zone", zones, key="obs_zone")
    selected_category = f2.selectbox("Object Category", categories, key="obs_cat")
    start_ts = f3.selectbox("From Timestamp", timestamps, index=0, key="obs_start")
    end_ts = f4.selectbox("To Timestamp", timestamps, index=len(timestamps) - 1, key="obs_end")

    filtered = db.query_events(
        start_time=start_ts,
        end_time=end_ts,
        zone=None if selected_zone == "All" else selected_zone,
        object_category=None if selected_category == "All" else selected_category,
    )

    if not filtered:
        st.info("No observations match the selected filters.")
        return

    rows: list[dict[str, Any]] = []
    for ev in filtered:
        tel = telemetry_by_frame.get(ev["frame_id"], {})
        rows.append(
            {
                "timestamp": ev["timestamp"],
                "frame_id": ev["frame_id"],
                "zone": ev["zone"],
                "object_category": ev["object_category"],
                "object_label": ev["object_label"],
                "activity": ev["activity"],
                "tracking_mode": ev["tracking_mode"],
                "telemetry_status": ev["telemetry_status"],
                "altitude_m": tel.get("altitude_m"),
                "battery_pct": tel.get("battery_pct"),
                "flight_mode": tel.get("flight_mode", "N/A"),
                "description": ev["description"],
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_alert_centre(db: SkyguardDatabase) -> None:
    """Section C: Alert Centre distinguishing threats, unusual activity, and operational alerts."""
    st.subheader("C. Alert Centre")
    try:
        alerts = db.query_alerts()
        toolkit = AgentToolkit(db)
    except Exception as exc:
        st.error(f"Database error while loading Alert Centre: {exc}")
        return

    if not alerts:
        st.info("No alerts currently stored in the database.")
        return

    for alert in alerts:
        classification = alert.get("classification", "unusual_activity")
        severity = alert.get("severity", "LOW")

        if classification == "security_threat" or severity == "HIGH":
            card_cls, tone = "sg-card-threat", "red"
        elif classification == "unusual_activity":
            card_cls, tone = "sg-card-unusual", "amber"
        else:
            card_cls, tone = "sg-card-operational", "blue"

        badges = (
            badge_html(severity, tone)
            + badge_html(classification.upper().replace("_", " "), tone)
            + badge_html(alert["zone"], "blue")
        )
        supporting = ", ".join(alert.get("supporting_event_ids", [])) or "None"
        st.markdown(
            f"""
            <div class="sg-card {card_cls}">
                <div>{badges} <strong>{alert['title']}</strong> (<code>{alert['alert_id']}</code>)</div>
                <p style="margin: 6px 0; color: #CBD5E1;">{alert['description']}</p>
                <div style="font-size: 0.85rem; color: #94A3B8;">
                    <strong>Timestamp:</strong> {alert['timestamp']} &nbsp;|&nbsp;
                    <strong>Supporting Events:</strong> {supporting}<br/>
                    <strong>Recommendation:</strong> {alert['recommendation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    alert_options = {f"{a['alert_id']} — {a['title']}": a for a in alerts}
    selected_label = st.selectbox(
        "Inspect Alert & Related Incident Timeline",
        list(alert_options.keys()),
        key="alert_inspect_select",
    )
    selected_alert = alert_options[selected_label]
    timeline_res = toolkit.get_incident_timeline(zone=selected_alert["zone"])
    if timeline_res["ok"] and timeline_res["data"]:
        st.caption(f"Chronological context for zone **{selected_alert['zone']}**:")
        st.dataframe(
            pd.DataFrame(timeline_res["data"])[["timestamp", "kind", "id", "summary"]],
            use_container_width=True,
            hide_index=True,
        )


def render_entity_tracking(db: SkyguardDatabase) -> None:
    """Section D: Entity Tracking with confirmed/unconfirmed status and drill-down history."""
    st.subheader("D. Entity Tracking")
    try:
        entities = db.query_tracked_entities()
        toolkit = AgentToolkit(db)
    except Exception as exc:
        st.error(f"Database error while loading Entity Tracking: {exc}")
        return

    if not entities:
        st.info("No tracked entities found in the database.")
        return

    df_entities = pd.DataFrame(
        [
            {
                "track_id": e["track_id"],
                "tracking_mode": e["tracking_mode"],
                "category": e["object_category"],
                "label": e["object_label"],
                "observations": e["observation_count"],
                "first_seen": e["first_seen"],
                "last_seen": e["last_seen"],
                "zones": ", ".join(e.get("zones", [])),
            }
            for e in entities
        ]
    )
    st.dataframe(df_entities, use_container_width=True, hide_index=True)

    entity_options = {
        f"{e['track_id']} — {e['object_label']} ({e['tracking_mode']}, {e['observation_count']} obs)": e["track_id"]
        for e in entities
    }
    selected_entity_label = st.selectbox(
        "Inspect Tracked Entity Event History",
        list(entity_options.keys()),
        key="entity_inspect_select",
    )
    selected_track_id = entity_options[selected_entity_label]
    history_res = toolkit.get_entity_history(track_id=selected_track_id)
    if history_res["ok"] and history_res["data"]:
        events = history_res["data"][0].get("events", [])
        if events:
            st.dataframe(
                pd.DataFrame(events)[
                    ["event_id", "timestamp", "zone", "activity", "telemetry_status", "description"]
                ],
                use_container_width=True,
                hide_index=True,
            )


def render_vision_intelligence(db: SkyguardDatabase) -> None:
    """Section E: Vision Intelligence displaying offline sample images, BLIP captions, and CLIP matches."""
    st.subheader("E. Vision Intelligence (Offline Sample Evaluation)")
    st.warning(
        "Offline Sample Notice: Images below are public VisDrone2019-DET evaluation samples "
        "(not live SKYGUARD drone footage). CLIP similarity scores are uncalibrated logits, "
        "not calibrated probabilities or object detection confidences."
    )

    try:
        stored_obs = db.query_vision_observations()
    except Exception as exc:
        st.error(f"Database error while loading Vision Observations: {exc}")
        return

    obs_by_image_id = {o["image_id"]: o for o in stored_obs}

    samples: list[dict[str, Any]] = []
    if VISION_MANIFEST_PATH.exists():
        try:
            manifest = json.loads(VISION_MANIFEST_PATH.read_text(encoding="utf-8"))
            samples = manifest.get("samples", [])
        except Exception as exc:
            st.error(f"Failed to read vision sample manifest: {exc}")

    if not samples and not stored_obs:
        st.info("No vision sample images or stored vision observations found.")
        return

    if samples:
        sample_map = {f"{s['image_id']} — {s['filename']}": s for s in samples}
        selected_key = st.selectbox(
            "Select Offline Sample Image",
            list(sample_map.keys()),
            key="vision_sample_select",
        )
        sample = sample_map[selected_key]
        img_id = sample["image_id"]
        img_path = VISION_SAMPLES_DIR / sample["filename"]

        col_img, col_meta = st.columns([1, 1])
        with col_img:
            if img_path.exists():
                st.image(str(img_path), caption=f"{img_id} ({sample['license']})", use_container_width=True)
            else:
                st.error(f"Sample image file missing: {img_path}")

        with col_meta:
            obs = obs_by_image_id.get(img_id)
            if obs:
                st.markdown(f"**Vision ID:** `{obs['vision_id']}`")
                st.markdown(f"**BLIP Caption:** {obs['caption']}")
                st.markdown(f"**Top CLIP Match:** {obs['top_matching_description']}")
                st.markdown(f"**Models:** `{obs['model_name']}`")
                st.markdown(f"**Analysis Timestamp:** `{obs['analysis_timestamp']}`")
                st.markdown("**CLIP Ranked Descriptions (Uncalibrated Similarity Logits):**")
                st.dataframe(
                    pd.DataFrame(obs.get("clip_candidates", [])),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(
                    f"Sample `{img_id}` has not been analyzed yet. "
                    "Click below to run lazy CPU inference (BLIP + CLIP)."
                )
                if st.button("Analyze Selected Sample on CPU", key=f"analyze_{img_id}"):
                    with st.spinner("Loading BLIP & CLIP models on CPU (lazy-cached)..."):
                        try:
                            pipeline = _get_lazy_vision_pipeline(str(db.db_path))
                            pipeline.analyze_image(img_path, image_id=img_id, is_synthetic=False, persist=True)
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Vision analysis failed: {exc}")
    elif stored_obs:
        st.dataframe(
            pd.DataFrame(stored_obs)[
                ["vision_id", "image_id", "caption", "top_matching_description", "model_name", "analysis_timestamp"]
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_analyst_chat(db: SkyguardDatabase) -> None:
    """Section F: Security Analyst Chat powered by SecurityAnalystAgent + session memory."""
    st.subheader("F. Security Analyst Chat")
    st.caption(
        "Ask natural-language questions grounded strictly in SQLite evidence. "
        "Follow-up questions preserve session context via `ConversationMemory`."
    )

    if "analyst_agent" not in st.session_state:
        st.session_state.analyst_agent = SecurityAnalystAgent(db=db)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    example_questions = [
        "What vehicles appeared today?",
        "Which one appeared most frequently?",
        "Where was it observed?",
        "Show me high severity alerts.",
        "Show incident timeline for Main Gate.",
        "What did vision analysis see in VIS-0001?",
    ]

    st.markdown("**Example Questions:**")
    btn_cols = st.columns(3)
    triggered_question: str | None = None
    for idx, q in enumerate(example_questions):
        if btn_cols[idx % 3].button(q, key=f"example_q_{idx}"):
            triggered_question = q

    with st.form("analyst_chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask the SKYGUARD Security Analyst",
            placeholder="e.g., What vehicles appeared today?",
            key="analyst_chat_input",
        )
        col_send, col_clear = st.columns([1, 1])
        submitted = col_send.form_submit_button("Ask Analyst")
        cleared = col_clear.form_submit_button("Reset Conversation Memory")

    if cleared:
        st.session_state.analyst_agent.reset_memory()
        st.session_state.chat_history = []
        st.info("Session conversation memory cleared.")

    question_to_ask = triggered_question or (user_input.strip() if submitted and user_input.strip() else None)
    if question_to_ask:
        response = st.session_state.analyst_agent.ask(question_to_ask)
        st.session_state.chat_history.append({"question": question_to_ask, "response": response})

    for turn in reversed(st.session_state.chat_history):
        resp = turn["response"]
        with st.container():
            st.markdown(f"**User:** {turn['question']}")
            st.markdown(f"**Direct Answer:** {resp['direct_answer']}")
            if resp.get("relevant_observations"):
                with st.expander("Relevant Observations", expanded=True):
                    for obs in resp["relevant_observations"]:
                        st.markdown(f"- {obs}")
            ev_ids = ", ".join(resp.get("supporting_event_ids", [])) or "None"
            al_ids = ", ".join(resp.get("related_alert_ids", [])) or "None"
            st.caption(f"**Supporting Event IDs:** {ev_ids} | **Related Alert IDs:** {al_ids}")
            st.caption(f"**Confidence & Limitations:** {resp.get('confidence_and_limitations', '')}")
            st.caption(f"**Recommended Next Action:** {resp.get('recommended_next_action', '')}")
            st.divider()


def render_incident_timeline(db: SkyguardDatabase) -> None:
    """Section G: Unified chronological Incident Timeline combining events and alerts."""
    st.subheader("G. Incident Timeline")
    try:
        toolkit = AgentToolkit(db)
        all_events = db.query_events()
    except Exception as exc:
        st.error(f"Database error while loading Incident Timeline: {exc}")
        return

    zones = ["All"] + sorted({e["zone"] for e in all_events})
    timestamps = sorted({e["timestamp"] for e in all_events})

    c1, c2, c3 = st.columns(3)
    selected_zone = c1.selectbox("Timeline Zone", zones, key="inc_zone")
    if timestamps:
        start_ts = c2.selectbox("Start Time", timestamps, index=0, key="inc_start")
        end_ts = c3.selectbox("End Time", timestamps, index=len(timestamps) - 1, key="inc_end")
    else:
        start_ts, end_ts = None, None

    res = toolkit.get_incident_timeline(
        zone=None if selected_zone == "All" else selected_zone,
        start_time=start_ts,
        end_time=end_ts,
    )
    if not res["ok"]:
        st.error(res["error"])
        return
    if not res["data"]:
        st.info("No incident timeline records match the selected filters.")
        return

    st.dataframe(
        pd.DataFrame(res["data"])[["timestamp", "kind", "id", "zone", "summary"]],
        use_container_width=True,
        hide_index=True,
    )
