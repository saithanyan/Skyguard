"""Operator-centric views: Overview, Monitoring, Alert Centre, and Incident Management."""

from __future__ import annotations

from collections import Counter
import html
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from agents.tools import AgentToolkit
from config.settings import BASE_DIR, DEFAULT_MISSION_ID
from dashboard.components import (
    render_bar_chart,
    render_empty_state,
    render_kpi_card,
    render_mission_charts,
    render_mission_summary_bar,
    render_selectable_card,
    render_technical_details,
    render_vertical_timeline,
)
from dashboard.theme import (
    badge_html,
    format_timestamp,
    format_utc_timestamp,
    humanize_alert_category,
    humanize_label,
    sanitize_operator_text,
)
from database.db import SkyguardDatabase

_RULE_WHY_MATTERS: dict[str, str] = {
    "midnight_main_gate_loitering": (
        "Repeated loitering near a restricted access point during night hours may indicate "
        "unauthorized reconnaissance or attempted entry and warrants verification."
    ),
    "restricted_zone_unidentified_person": (
        "Repeated unidentified-person appearances inside a restricted zone require access-log "
        "verification before treating the activity as a confirmed incident."
    ),
    "unusual_vehicle_activity": (
        "A non-routine vehicle appearing repeatedly or idling after hours is flagged for "
        "operator review; this is an unusual observation, not a confirmed security threat."
    ),
    "telemetry_operational_alert": (
        "Missing, incomplete, or time-skewed drone flight data reduces confidence in sensor "
        "timestamps and requires a drone link/health check."
    ),
    "video_prolonged_person_presence": (
        "An unverified person track appeared across multiple sampled video frames (~1 FPS). "
        "This visual-only finding does not confirm continuous presence, loitering, restricted-zone "
        "entry, or verified identity."
    ),
}


def _kpi_card_html(
    label: str,
    value: int | str,
    description: str,
    time_range: str,
    accent: str = "",
) -> str:
    accent_cls = f"sg-kpi-card-{accent}" if accent else ""
    return (
        f'<div class="sg-kpi-card {accent_cls}">'
        f'<div class="sg-kpi-label">{label}</div>'
        f'<div class="sg-kpi-value">{value}</div>'
        f'<div class="sg-kpi-desc">{description}</div>'
        f'<div class="sg-kpi-meta">{time_range}</div>'
        f"</div>"
    )


def render_overview_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Mission Operations Command Centre answering what is happening, why it matters, and what to do next."""
    st.title("Mission Overview")
    st.caption(
        "Operational command centre summarising patrol observations, security alerts, and mission health."
    )

    try:
        mission_rec = db.get_mission(mission_id)
        counts = db.get_table_counts(mission_id=mission_id)
        events = db.query_events(mission_id=mission_id)
        alerts = db.query_alerts(mission_id=mission_id)
        entities = db.query_tracked_entities(mission_id=mission_id)
        persisted_videos = db.query_video_evidence(mission_id=mission_id)
    except Exception as exc:
        st.error(f"Unable to load Mission Overview from stored monitoring data: {exc}")
        return

    mission_name = (mission_rec or {}).get("name", mission_id)
    mission_status = (mission_rec or {}).get("status", "ready").upper()
    source_type = str((mission_rec or {}).get("source_type", "unknown")).replace("_", " ").title()
    last_processed = format_timestamp((mission_rec or {}).get("created_at"))
    time_range = (
        f"{format_timestamp(events[0]['timestamp'])} – {format_timestamp(events[-1]['timestamp'])}"
        if events
        else "No stored observations"
    )
    render_mission_summary_bar(mission_name, mission_status, source_type, time_range, last_processed)

    n_frames = counts.get("frames", 0)
    n_entities = counts.get("tracked_entities", 0)
    n_vision = counts.get("vision_observations", 0)
    n_videos = len(persisted_videos)
    n_video_frames = sum(int(v.get("frame_count", 0)) for v in persisted_videos)
    threat_alerts = [a for a in alerts if a.get("classification") == "security_threat"]
    unusual_alerts = [a for a in alerts if a.get("classification") == "unusual_activity"]
    operational_alerts = [a for a in alerts if a.get("classification") == "operational"]
    confirmed_entities = [e for e in entities if e.get("tracking_mode") == "confirmed"]
    tel_issues = [e for e in events if e.get("telemetry_status", "ok") != "ok"]

    # Operational KPI Strip (4 restrained KPIs)
    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "Total Observations",
        n_frames,
        "Correlated drone patrol observations stored in this mission.",
        f"{len({e['zone'] for e in events}) if events else 0} zone(s) monitored",
    )
    render_kpi_card(
        k2,
        "Flagged Alerts",
        len(alerts),
        f"{len(threat_alerts)} security concern(s), {len(unusual_alerts)} unusual, {len(operational_alerts)} operational.",
        "Rule-evaluated patterns",
        accent="red" if threat_alerts else ("amber" if alerts else "green"),
    )
    render_kpi_card(
        k3,
        "Tracked Entities",
        n_entities,
        f"{len(confirmed_entities)} linked, {n_entities - len(confirmed_entities)} unconfirmed tracks.",
        "Cross-observation tracking",
    )
    render_kpi_card(
        k4,
        "Analysed Images / Videos",
        f"{n_vision} / {n_videos}",
        f"{n_vision} still image(s) and {n_videos} video(s) ({n_video_frames} sampled frame(s)).",
        "Vision Intelligence",
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Security Situation + Mission Health
    sit_col, health_col = st.columns([1.3, 1.0], gap="large")
    with sit_col:
        st.subheader("Security Situation")
        st.markdown(
            f"""
            <div class="sg-card {'sg-card-threat' if threat_alerts else ('sg-card-warning' if alerts else 'sg-card-healthy')}">
                <div>
                    {badge_html(f"Security Concerns: {len(threat_alerts)}", "red" if threat_alerts else "green")}
                    {badge_html(f"Unusual Activity: {len(unusual_alerts)}", "amber" if unusual_alerts else "blue")}
                    {badge_html(f"Operational: {len(operational_alerts)}", "amber" if operational_alerts else "green")}
                </div>
                <div style="font-size:0.86rem; color:#CBD5E1; margin-top:8px; line-height:1.5;">
                    Rule-evaluated alerts highlight patterns requiring operator verification and do not
                    automatically confirm real-world security incidents.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with health_col:
        st.subheader("Mission Health")
        tel_health = "Healthy" if not tel_issues else f"{len(tel_issues)} Issue(s)"
        tel_tone = "green" if not tel_issues else "amber"
        vision_tone = "green" if n_vision > 0 else "blue"
        st.markdown(
            f"""
            <div class="sg-card sg-card-info">
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
                    <div>
                        <div style="font-size:0.74rem; color:#94A3B8; text-transform:uppercase;">Dataset Readiness</div>
                        <div style="margin-top:4px;">{badge_html(mission_status, "green" if mission_status == "READY" else "amber")}</div>
                    </div>
                    <div>
                        <div style="font-size:0.74rem; color:#94A3B8; text-transform:uppercase;">Telemetry Health</div>
                        <div style="margin-top:4px;">{badge_html(tel_health, tel_tone)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.74rem; color:#94A3B8; text-transform:uppercase;">Vision Analysis</div>
                        <div style="margin-top:4px;">{badge_html(f"{n_vision} Available" if n_vision else "None", vision_tone)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.74rem; color:#94A3B8; text-transform:uppercase;">Processing Status</div>
                        <div style="font-size:0.85rem; color:#F8FAFC; font-weight:600; margin-top:4px;">{mission_status.title()}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Activity Analytics")
    render_mission_charts(events, alerts)

    # Recent Operational Activity + Quick Actions
    st.subheader("Recent Operational Activity")
    act_left, act_right = st.columns([1.2, 1.0], gap="large")
    with act_left:
        st.markdown("**Latest Flagged Alerts**")
        if not alerts:
            st.info("No security concerns or unusual activity alerts have been raised.")
        else:
            for al in alerts[:3]:
                category_label = humanize_alert_category(al.get("classification"))
                tone = (
                    "red"
                    if al.get("classification") == "security_threat"
                    else ("amber" if al.get("classification") == "unusual_activity" else "blue")
                )
                card_cls = "sg-card-threat" if tone == "red" else "sg-card-warning"
                st.markdown(
                    f"""
                    <div class="sg-card {card_cls}">
                        <div>{badge_html(category_label, tone)}{badge_html(al['severity'], tone)}{badge_html(al['zone'], 'blue')} <strong>{al['title']}</strong></div>
                        <div style="font-size:0.85rem; color:#CBD5E1; margin-top:6px;">{al['description']}</div>
                        <div style="font-size:0.78rem; color:#94A3B8; margin-top:4px;">
                            {format_timestamp(al['timestamp'])} &bull; {len(al.get('supporting_event_ids', []))} supporting observation(s)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with act_right:
        st.markdown("**Latest Patrol Observations**")
        if not events:
            st.info("No monitoring observations stored yet.")
        else:
            for ev in list(reversed(events[-3:])):
                obj_name = humanize_label(ev["object_label"])
                st.markdown(
                    f"""
                    <div class="sg-card sg-card-info">
                        <div>{badge_html(ev['zone'], 'blue')} <strong>{obj_name}</strong> &mdash; {humanize_label(ev['activity'])}</div>
                        <div style="font-size:0.84rem; color:#CBD5E1; margin-top:4px;">{ev['description']}</div>
                        <div style="font-size:0.77rem; color:#94A3B8; margin-top:4px;">
                            {format_timestamp(ev['timestamp'])} &bull; {ev['drone_id']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("**Quick Actions**")
    q1, q2, q3, _ = st.columns([1, 1, 1, 1.5])
    if q1.button("View Monitoring", key="ov_go_monitoring"):
        st.switch_page("pages/monitoring.py")
    if q2.button("Investigate Alerts", key="ov_go_alerts"):
        st.switch_page("pages/alert-centre.py")
    if q3.button("Ask Security Analyst", key="ov_go_analyst"):
        st.switch_page("pages/security-analyst.py")


def _matches_time_window(ts_iso: str, window_label: str) -> bool:
    if window_label == "All Times":
        return True
    try:
        dt = pd.to_datetime(ts_iso, utc=True, errors="coerce")
        if pd.isna(dt):
            return False
        hour = dt.tz_convert("Asia/Kolkata").hour
    except Exception:
        return False
    if window_label.startswith("Night"):
        return hour >= 22 or hour < 5
    if window_label.startswith("Morning"):
        return 5 <= hour < 12
    return 12 <= hour < 22


def _reset_monitoring_filters() -> None:
    """Reset all Monitoring filter keys before widgets re-instantiate."""
    for k, default_v in [
        ("mon_time_range", "All Times"),
        ("mon_zone", "All Locations"),
        ("mon_drone", "All Drones"),
        ("mon_cat", "All Object Types"),
    ]:
        st.session_state[k] = default_v


def render_monitoring_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Perimeter Surveillance Interface for investigating observations, telemetry, and linked evidence."""
    st.title("Perimeter Monitoring")
    mission_rec = db.get_mission(mission_id)
    mission_name = (mission_rec or {}).get("name", mission_id)
    st.caption(f"Observation investigation workspace for **{mission_name}** (timestamps in IST).")

    try:
        all_events = db.query_events(mission_id=mission_id)
        telemetry_list = db.query_telemetry(mission_id=mission_id)
        alerts = db.query_alerts(mission_id=mission_id)
        entities = db.query_tracked_entities(mission_id=mission_id)
        vision_obs = db.query_vision_observations(mission_id=mission_id)
    except Exception as exc:
        st.error(f"Unable to load monitoring observations: {exc}")
        return

    if not all_events:
        render_empty_state(
            "No Observations Stored",
            "No video observations are currently stored for this mission.",
        )
        return

    telemetry_by_frame = {t["frame_id"]: t for t in telemetry_list if t.get("frame_id")}
    entities_by_track = {e["track_id"]: e for e in entities if e.get("track_id")}
    alerts_by_event: dict[str, list[dict[str, Any]]] = {}
    for al in alerts:
        for eid in al.get("supporting_event_ids", []):
            alerts_by_event.setdefault(eid, []).append(al)

    # Filter Toolbar
    time_options = [
        "All Times",
        "Night / Midnight (22:00–05:00 IST)",
        "Morning (05:00–12:00 IST)",
        "Afternoon / Evening (12:00–22:00 IST)",
    ]
    zones = ["All Locations"] + sorted({e["zone"] for e in all_events})
    drones = ["All Drones"] + sorted({e["drone_id"] for e in all_events})
    categories = ["All Object Types"] + sorted({e["object_category"] for e in all_events})

    f1, f2, f3, f4, f5 = st.columns([1.2, 1.0, 1.0, 1.0, 0.7])
    selected_time = f1.selectbox("Time Range", time_options, key="mon_time_range")
    selected_zone = f2.selectbox("Location", zones, key="mon_zone")
    selected_drone = f3.selectbox("Drone", drones, key="mon_drone")
    selected_category = f4.selectbox("Object Type", categories, key="mon_cat")
    f5.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
    f5.button(
        "Clear Filters",
        key="mon_clear_filters",
        on_click=_reset_monitoring_filters,
    )

    filtered = db.query_events(
        zone=None if selected_zone == "All Locations" else selected_zone,
        object_category=None if selected_category == "All Object Types" else selected_category,
        mission_id=mission_id,
    )
    if selected_drone != "All Drones":
        filtered = [e for e in filtered if e.get("drone_id") == selected_drone]
    filtered = [e for e in filtered if _matches_time_window(e["timestamp"], selected_time)]

    # Observation Timeline (routine vs activity/alert-linked)
    st.subheader("Observation Timeline")
    if filtered:
        df_tl = pd.DataFrame(filtered)
        df_tl["ts"] = pd.to_datetime(df_tl["timestamp"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")
        df_tl = df_tl.dropna(subset=["ts"])
        if not df_tl.empty:
            df_tl["hour_ist"] = df_tl["ts"].dt.floor("h").dt.strftime("%d %b %H:%M")
            df_tl["Activity Class"] = df_tl.apply(
                lambda r: (
                    "Alert-Linked"
                    if r["event_id"] in alerts_by_event
                    else ("Routine Patrol" if r["object_category"] == "none" else "Detected Object")
                ),
                axis=1,
            )
            grouped = df_tl.groupby(["hour_ist", "Activity Class"]).size().reset_index(name="Observations")
            tl_chart = (
                alt.Chart(grouped)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "hour_ist:N",
                        sort=None,
                        axis=alt.Axis(title=None, labelColor="#94A3B8", labelAngle=-30, labelFontSize=11, domainColor="#1E293B"),
                    ),
                    y=alt.Y(
                        "Observations:Q",
                        axis=alt.Axis(title=None, labelColor="#94A3B8", gridColor="#1E293B", domainColor="#1E293B", tickMinStep=1),
                    ),
                    color=alt.Color(
                        "Activity Class:N",
                        scale=alt.Scale(
                            domain=["Routine Patrol", "Detected Object", "Alert-Linked"],
                            range=["#64748B", "#3B82F6", "#EF4444"],
                        ),
                        legend=alt.Legend(title=None, orient="top", labelColor="#CBD5E1"),
                    ),
                    tooltip=["hour_ist", "Activity Class", "Observations"],
                )
                .properties(height=185, background="#111827")
                .configure_view(strokeWidth=0, fill="#111827")
            )
            st.altair_chart(tl_chart, use_container_width=True)
    else:
        render_empty_state("No Matching Observations", "Adjust or clear filters to view observations.")
        return

    # Observation Feed & Observation Detail Workspace
    st.caption(f"Showing **{len(filtered)}** stored observation(s) in chronological order (IST).")
    feed_col, detail_col = st.columns([1.25, 1.0], gap="large")

    with feed_col:
        st.subheader("Observation Feed")
        for ev in filtered:
            tel = telemetry_by_frame.get(ev["frame_id"])
            tel_status = ev.get("telemetry_status", "ok")
            attrs = ev.get("attributes") or {}
            is_video_visual = tel_status == "video_visual" or attrs.get("evidence_source") == "video_visual"
            tel_ok = tel_status == "ok" and tel is not None
            flight_badge = (
                badge_html("video_visual", "blue")
                if is_video_visual
                else (
                    badge_html("Telemetry OK", "green")
                    if tel_ok
                    else badge_html(f"Telemetry {tel_status.replace('_', ' ')}", "amber")
                )
            )
            linked_als = alerts_by_event.get(ev["event_id"], [])
            alert_badge = badge_html(f"{len(linked_als)} Alert", "red") if linked_als else ""
            obj_title = (
                f"{humanize_label(ev['object_label'])} Near {ev['zone']}"
                if ev["object_category"] != "none"
                else f"Routine Clear Patrol — {ev['zone']}"
            )
            st.markdown(
                f"""
                <div class="sg-card {'sg-card-threat' if linked_als else 'sg-card-info'}">
                    <div>{badge_html(ev['zone'], 'blue')}{flight_badge}{alert_badge} <strong>{obj_title}</strong></div>
                    <div style="font-size:0.88rem; color:#CBD5E1; margin-top:6px;">{ev['description']}</div>
                    <div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">
                        {format_timestamp(ev['timestamp'])} &bull; {humanize_label(ev['activity'])} &bull; {ev['drone_id']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with detail_col:
        st.subheader("Observation Detail")
        event_options = {
            ev["event_id"]: f"{format_timestamp(ev['timestamp'])} — {ev['zone']} ({humanize_label(ev['object_label'])})"
            for ev in filtered
        }
        selected_eid = st.selectbox(
            "Select Observation to Inspect",
            options=list(event_options.keys()),
            format_func=lambda eid: event_options[eid],
            key="mon_selected_event",
        )
        ev = next(e for e in filtered if e["event_id"] == selected_eid)
        tel = telemetry_by_frame.get(ev["frame_id"])
        linked_entity = entities_by_track.get(ev.get("track_id") or "")
        linked_als = alerts_by_event.get(ev["event_id"], [])

        ev_attrs = ev.get("attributes") or {}
        is_video_ev = ev.get("telemetry_status") == "video_visual" or ev_attrs.get("evidence_source") == "video_visual"
        source_meta_line = (
            f"<strong>Source:</strong> <code>video_visual</code> &bull; "
            f"<strong>Video:</strong> {html.escape(str(ev_attrs.get('filename', 'N/A')))} @ "
            f"{html.escape(str(ev_attrs.get('frame_timestamp_label', 'N/A')))} &bull; "
            f"<strong>Track:</strong> {html.escape(str(ev_attrs.get('visual_track_id') or 'None'))} (visual_unverified)"
            if is_video_ev
            else f"<strong>Location:</strong> {ev['zone']} &bull; <strong>Observed:</strong> {format_timestamp(ev['timestamp'])} &bull; <strong>Drone:</strong> {ev['drone_id']}"
        )

        st.markdown(
            f"""
            <div class="sg-card sg-card-info">
                <div style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase;">Full Description</div>
                <div style="font-size:0.92rem; color:#F8FAFC; margin-top:4px; line-height:1.5;">{ev['description']}</div>
                <div style="font-size:0.82rem; color:#94A3B8; margin-top:8px;">
                    {source_meta_line}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if tel:
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Altitude", f"{tel['altitude_m']} m" if tel.get("altitude_m") is not None else "Missing")
            t2.metric("Battery", f"{tel['battery_pct']}%" if tel.get("battery_pct") is not None else "Missing")
            t3.metric("Speed", f"{tel['speed_mps']} m/s" if tel.get("speed_mps") is not None else "Missing")
            t4.metric("Mode", tel.get("flight_mode") or "Unknown")
        elif is_video_ev:
            st.info("Source is `video_visual` (uploaded video frame). No drone flight telemetry is attached.")
        else:
            st.warning("No correlated drone flight telemetry record found for this observation.")

        if linked_entity:
            st.markdown(
                f"**Linked Tracked Entity:** {humanize_label(linked_entity.get('object_label', 'unknown'))} "
                f"(`{linked_entity.get('tracking_mode', 'unconfirmed')}`, {linked_entity.get('observation_count', 1)} observation(s))"
            )
        if linked_als:
            for al in linked_als:
                st.warning(f"Related Alert: **{al['title']}** ({al['severity']})")

        # Show matching mission vision analysis image if available
        matched_vis = [v for v in vision_obs if ev["frame_id"] in str(v.get("image_id", ""))]
        if matched_vis:
            vis = matched_vis[0]
            img_path = Path(vis["image_path"])
            if not img_path.is_absolute():
                img_path = BASE_DIR / img_path
            if img_path.exists():
                st.image(str(img_path), caption=f"BLIP: {vis.get('caption', '')}", use_container_width=True)

        render_technical_details(
            "Technical Details",
            {
                "Event ID": ev["event_id"],
                "Frame ID": ev["frame_id"],
                "Telemetry ID": tel["telemetry_id"] if tel else None,
                "Track ID": ev.get("track_id"),
                "Tracking Mode": ev.get("tracking_mode", "unconfirmed"),
                "UTC Timestamp": format_utc_timestamp(ev["timestamp"]),
                "Coordinates": (
                    f"({tel.get('latitude')}, {tel.get('longitude')})"
                    if tel and tel.get("latitude") is not None
                    else "Unavailable"
                ),
                "Signal (dBm)": tel.get("signal_strength_dbm") if tel else None,
            },
        )


def render_alert_centre_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Enterprise Alert Centre distinguishing rule-triggered patterns from confirmed incidents."""
    st.title("Alert Centre")
    st.caption(
        "Pattern-triggered security concerns, unusual activity, and drone operational alerts with linked evidence."
    )
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    try:
        alerts = db.query_alerts(mission_id=mission_id)
        events_by_id = {e["event_id"]: e for e in db.query_events(mission_id=mission_id)}
    except Exception as exc:
        st.error(f"Unable to load Alert Centre: {exc}")
        return

    if not alerts:
        render_empty_state(
            "No Alerts Raised",
            "No security concerns, unusual activity, or operational alerts exist in this mission.",
        )
        return

    threat_cnt = sum(1 for a in alerts if a.get("classification") == "security_threat")
    unusual_cnt = sum(1 for a in alerts if a.get("classification") == "unusual_activity")
    ops_cnt = sum(1 for a in alerts if a.get("classification") == "operational")

    s1, s2, s3, s4 = st.columns(4)
    render_kpi_card(s1, "Total Alerts", len(alerts), "All rule-evaluated alerts in this mission.", "Pattern flagged")
    render_kpi_card(
        s2,
        "Security Concerns",
        threat_cnt,
        "Restricted-zone or night-window patterns.",
        "Requires verification",
        accent="red" if threat_cnt else "green",
    )
    render_kpi_card(
        s3,
        "Unusual Activity",
        unusual_cnt,
        "Repeated vehicles or anomalous observations.",
        "Operator review",
        accent="amber" if unusual_cnt else "green",
    )
    render_kpi_card(
        s4,
        "Operational Alerts",
        ops_cnt,
        "Missing, incomplete, or skewed telemetry.",
        "Drone flight data",
        accent="amber" if ops_cnt else "green",
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    zones = ["All Locations"] + sorted({a["zone"] for a in alerts})
    f1, f2, f3, f4 = st.columns(4)
    cat_filter = f1.selectbox(
        "Alert Type",
        ["All Categories", "Security Concern", "Unusual Activity", "Drone Operational Issue"],
        key="alert_sev_filter",
    )
    sev_filter = f2.selectbox(
        "Severity",
        ["All Severities", "HIGH", "MEDIUM", "LOW"],
        key="alert_level_filter",
    )
    zone_filter = f3.selectbox("Location", zones, key="alert_zone_filter")
    sort_by = f4.selectbox(
        "Sort Order",
        ["Highest Severity", "Newest First", "Oldest First"],
        key="alert_sort_by",
    )

    visible = [
        a
        for a in alerts
        if (cat_filter == "All Categories" or humanize_alert_category(a.get("classification")) == cat_filter)
        and (sev_filter == "All Severities" or a.get("severity") == sev_filter)
        and (zone_filter == "All Locations" or a.get("zone") == zone_filter)
    ]
    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    if sort_by == "Highest Severity":
        visible.sort(key=lambda a: (sev_rank.get(a.get("severity", "LOW"), 3), a["timestamp"]))
    elif sort_by == "Newest First":
        visible.sort(key=lambda a: a["timestamp"], reverse=True)
    else:
        visible.sort(key=lambda a: a["timestamp"])

    if not visible:
        render_empty_state("No Matching Alerts", f"No alerts match the selected filters ({cat_filter}, {sev_filter}).")
        return

    alert_options = {
        a["alert_id"]: f"[{a['severity']}] {a['title']} ({a['zone']})"
        for a in visible
    }
    current_selected_aid = st.session_state.get("alert_selected_id")
    if current_selected_aid not in alert_options:
        current_selected_aid = visible[0]["alert_id"]

    list_col, detail_col = st.columns([1.08, 1.0], gap="large")
    with detail_col:
        st.subheader("Alert Investigation")
        selected_aid = st.selectbox(
            "Select Alert to Investigate",
            options=list(alert_options.keys()),
            format_func=lambda aid: alert_options[aid],
            key="alert_selected_id",
        )
        alert = next(a for a in visible if a["alert_id"] == selected_aid)
        classification = alert.get("classification", "unusual_activity")
        cat_label = humanize_alert_category(classification)
        why_matters = _RULE_WHY_MATTERS.get(alert["rule_name"], alert["description"])
        supporting_ids = alert.get("supporting_event_ids", [])

        st.markdown(
            f'<div class="sg-card sg-card-info">'
            f'<div style="font-size:0.74rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">'
            f'{html.escape(cat_label)} &bull; Severity: {html.escape(alert.get("severity", "LOW"))} &bull; Status: Requires Review'
            f"</div>"
            f'<div style="font-size:1.05rem; font-weight:600; color:#F8FAFC; margin-top:4px;">{html.escape(alert["title"])}</div>'
            f'<div style="font-size:0.80rem; color:#94A3B8; margin-top:4px;">'
            f'{html.escape(alert["zone"])} &bull; {html.escape(format_timestamp(alert["timestamp"]))}'
            f"</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Why It Was Triggered**")
        st.markdown(
            f'<div style="font-size:0.88rem; color:#CBD5E1; margin-bottom:12px;">{html.escape(sanitize_operator_text(why_matters))}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**What Was Observed**")
        st.markdown(
            f'<div style="font-size:0.88rem; color:#CBD5E1; margin-bottom:12px;">{html.escape(sanitize_operator_text(alert["description"]))}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Supporting Evidence**")
        if not supporting_ids:
            render_empty_state("No Supporting Observations", "No linked observations are attached to this alert.")
        else:
            ev_entries = []
            for eid in supporting_ids:
                ev = events_by_id.get(eid)
                if ev:
                    ev_entries.append(
                        {
                            "title": f"{humanize_label(ev['object_label'])} — {humanize_label(ev['activity'])}",
                            "timestamp": format_timestamp(ev["timestamp"]),
                            "zone": ev["zone"],
                            "category": "Evidence",
                            "description": ev["description"],
                            "tone": "red" if classification == "security_threat" else "amber",
                        }
                    )
            render_vertical_timeline(ev_entries)

        st.markdown("**Recommended Operator Action**")
        st.markdown(
            f'<div style="font-size:0.88rem; color:#F8FAFC; margin-bottom:12px;">{html.escape(sanitize_operator_text(alert["recommendation"]))}</div>',
            unsafe_allow_html=True,
        )

        render_technical_details(
            "Technical Details",
            {
                "Alert ID": alert["alert_id"],
                "Rule Name": alert["rule_name"],
                "Classification": classification,
                "Supporting Event IDs": ", ".join(supporting_ids) if supporting_ids else "None",
                "UTC Timestamp": format_utc_timestamp(alert["timestamp"]),
            },
        )

    with list_col:
        st.subheader("Alert Queue")
        for alert in visible:
            classification = alert.get("classification", "unusual_activity")
            cat_label = humanize_alert_category(classification)
            severity = alert.get("severity", "LOW")
            if classification == "security_threat" or severity == "HIGH":
                card_cls, tone = "sg-card-threat", "red"
            elif classification == "unusual_activity":
                card_cls, tone = "sg-card-warning", "amber"
            else:
                card_cls, tone = "sg-card-info", "blue"

            is_selected = alert["alert_id"] == selected_aid
            supporting_ids = alert.get("supporting_event_ids", [])
            render_selectable_card(
                title=alert["title"],
                description=sanitize_operator_text(alert["description"]),
                meta_line=f"{format_timestamp(alert['timestamp'])} • {len(supporting_ids)} supporting observation(s)",
                badges=[(cat_label, tone), (severity, tone), (alert["zone"], "blue")],
                card_cls=card_cls,
                is_selected=is_selected,
            )


def render_incident_management_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Incident Management: grouped alert investigations plus structured vertical incident timeline."""
    st.title("Incident Management")
    st.caption(
        "Grouped alert investigations linking related observations, tracked objects, and chronological mission activity."
    )
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    try:
        alerts = db.query_alerts(mission_id=mission_id)
        all_events = db.query_events(mission_id=mission_id)
        events_by_id = {e["event_id"]: e for e in all_events}
        entities_by_track = {e["track_id"]: e for e in db.query_tracked_entities(mission_id=mission_id) if e.get("track_id")}
    except Exception as exc:
        st.error(f"Unable to load Incident Management: {exc}")
        return

    if not all_events and not alerts:
        render_empty_state("No Incident Data", "No monitoring observations or alerts are stored for this mission.")
        return

    zones = ["All Locations"] + sorted({e["zone"] for e in all_events})
    selected_zone = st.selectbox("Filter Investigations by Location", zones, key="inc_mgmt_zone")

    filtered_alerts = [
        a for a in alerts if selected_zone == "All Locations" or a["zone"] == selected_zone
    ]
    filtered_events = [
        e for e in all_events if selected_zone == "All Locations" or e["zone"] == selected_zone
    ]
    threat_cnt = sum(1 for a in filtered_alerts if a.get("classification") == "security_threat")
    unusual_cnt = sum(1 for a in filtered_alerts if a.get("classification") == "unusual_activity")
    affected_zones = len({a["zone"] for a in filtered_alerts})

    i1, i2, i3, i4 = st.columns(4)
    render_kpi_card(i1, "Investigations", len(filtered_alerts), "Grouped alert-linked investigations.", "Filtered scope")
    render_kpi_card(i2, "Security Concerns", threat_cnt, "High-priority restricted/night patterns.", "Requires review", accent="red" if threat_cnt else "green")
    render_kpi_card(i3, "Unusual Activity", unusual_cnt, "Repeated vehicles or anomalous patterns.", "Operator review", accent="amber" if unusual_cnt else "green")
    render_kpi_card(i4, "Zones Affected", affected_zones, "Distinct perimeter locations with alerts.", "Mission scope")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    st.subheader("Grouped Alert Investigations")
    if not filtered_alerts:
        render_empty_state("No Grouped Investigations", "No grouped alert investigations for the selected location.")
    else:
        for al in filtered_alerts:
            cat_label = humanize_alert_category(al.get("classification"))
            tone = "red" if al.get("classification") == "security_threat" else "amber"
            card_cls = "sg-card-threat" if tone == "red" else "sg-card-warning"
            supporting_ids = al.get("supporting_event_ids", [])

            st.markdown(
                f'<div class="sg-card {card_cls}">'
                f'<div>{badge_html(html.escape(cat_label), tone)}{badge_html(html.escape(al["severity"]), tone)}'
                f'{badge_html("Open Review", "blue")}{badge_html(html.escape(al["zone"]), "blue")}</div>'
                f'<div style="font-size:0.98rem; font-weight:600; color:#F8FAFC; margin-top:6px;">{html.escape(al["title"])}</div>'
                f'<div style="font-size:0.86rem; color:#CBD5E1; margin-top:6px; line-height:1.5;">'
                f'<strong>Summary:</strong> {html.escape(sanitize_operator_text(al["description"]))}<br/>'
                f'<strong>Recommended Next Step:</strong> {html.escape(al["recommendation"])}'
                f"</div>"
                f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">'
                f'{html.escape(format_timestamp(al["timestamp"]))} &bull; {len(supporting_ids)} linked observation(s)'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            with st.expander(f"Investigation Evidence Timeline ({len(supporting_ids)} observation(s))"):
                ev_entries = []
                for eid in supporting_ids:
                    ev = events_by_id.get(eid)
                    if ev:
                        ev_entries.append(
                            {
                                "title": f"{humanize_label(ev['object_label'])} — {humanize_label(ev['activity'])}",
                                "timestamp": format_timestamp(ev["timestamp"]),
                                "zone": ev["zone"],
                                "category": "Observation",
                                "description": ev["description"],
                                "tone": tone,
                            }
                        )
                render_vertical_timeline(ev_entries)
                render_technical_details(
                    "Technical Details",
                    {
                        "Alert Reference": al["alert_id"],
                        "Rule Name": al["rule_name"],
                        "Supporting Event IDs": ", ".join(supporting_ids) if supporting_ids else "None",
                    },
                )
            st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

        n1, n2, _ = st.columns([1, 1, 2])
        if n1.button("Open Alert Centre", key="inc_go_alerts"):
            st.switch_page("pages/alert-centre.py")
        if n2.button("Inspect Tracked Objects", key="inc_go_entities"):
            st.switch_page("pages/entity-tracking.py")

    st.subheader("Full Chronological Activity Stream")
    alerts_by_event: dict[str, list[dict[str, Any]]] = {}
    for al in filtered_alerts:
        for eid in al.get("supporting_event_ids", []):
            alerts_by_event.setdefault(eid, []).append(al)

    timeline_rows: list[tuple[str, dict[str, str]]] = []
    for ev in filtered_events:
        linked_al = alerts_by_event.get(ev["event_id"], [])
        linked_ent = entities_by_track.get(ev.get("track_id") or "")
        meta_parts: list[str] = []
        if linked_ent:
            meta_parts.append(f"Tracked Object: {humanize_label(linked_ent['object_label'])}")
        if linked_al:
            meta_parts.append(f"Related Alert: {linked_al[0]['title']}")
        timeline_rows.append(
            (
                ev["timestamp"],
                {
                    "title": (
                        f"{humanize_label(ev['object_label'])} — {humanize_label(ev['activity'])}"
                        if ev.get("object_category") != "none"
                        else f"Routine Clear Patrol — {ev['zone']}"
                    ),
                    "timestamp": format_timestamp(ev["timestamp"]),
                    "zone": ev["zone"],
                    "category": "Observation",
                    "description": ev["description"],
                    "meta": " • ".join(meta_parts),
                    "tone": "blue",
                },
            )
        )
    for al in filtered_alerts:
        cat_label = humanize_alert_category(al.get("classification"))
        tone = "red" if al.get("classification") == "security_threat" else "amber"
        timeline_rows.append(
            (
                al["timestamp"],
                {
                    "title": al["title"],
                    "timestamp": format_timestamp(al["timestamp"]),
                    "zone": al["zone"],
                    "category": cat_label,
                    "description": al["description"],
                    "meta": f"Severity: {al['severity']} • Recommended: {al['recommendation']}",
                    "tone": tone,
                },
            )
        )

    timeline_rows.sort(key=lambda pair: pair[0])
    if timeline_rows:
        render_vertical_timeline([item for _, item in timeline_rows])
    else:
        render_empty_state("No Timeline Activity", "No observations or alerts match the selected location.")
