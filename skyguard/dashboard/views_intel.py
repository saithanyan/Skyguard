"""Operator-centric intelligence & system views: Entity Tracking, Vision, Analyst, System Info."""

from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from agents.security_analyst_agent import SecurityAnalystAgent
from agents.tools import AgentToolkit
from config.settings import (
    AlertConfig,
    BLIP_MODEL_NAME,
    CLIP_MODEL_NAME,
    DEFAULT_MISSION_ID,
    VISION_MANIFEST_PATH,
    VISION_SAMPLES_DIR,
)
from dashboard.components import (
    render_empty_state,
    render_kpi_card,
    render_selectable_card,
    render_technical_details,
    render_vertical_timeline,
)
from dashboard.mission_context import get_mission_analyst_state
from dashboard.theme import (
    IST_TZ,
    badge_html,
    format_timestamp,
    format_utc_timestamp,
    humanize_label,
    sanitize_operator_text,
)
from database.db import SkyguardDatabase
from vision.object_detector import draw_detections_on_image
from vision.video_helper import (
    DuplicateVideoError,
    MAX_VIDEO_BYTES,
    VideoValidationError,
    load_mission_video_evidence,
    persist_video_analysis,
    validate_and_inspect_video,
)


@st.cache_resource
def _get_lazy_vision_pipeline(_db_path: str, _database_url: str | None = None):
    """Lazily load BLIP + CLIP VisionPipeline only when explicitly requested by the user."""
    from vision.vision_pipeline import VisionPipeline

    if _database_url:
        return VisionPipeline(db=SkyguardDatabase(database_url=_database_url))
    return VisionPipeline(db=SkyguardDatabase(db_path=_db_path))


def render_entity_tracking_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Entity Tracking: Tracked Object overview, filters, and chronological detail workspace."""
    st.title("Tracked Objects")
    st.caption(
        "Objects observed across drone patrols, distinguishing linked synthetic identities from unconfirmed observations."
    )
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    try:
        entities = db.query_tracked_entities(mission_id=mission_id)
        alerts = db.query_alerts(mission_id=mission_id)
        toolkit = AgentToolkit(db, mission_id=mission_id)
    except Exception as exc:
        st.error(f"Unable to load Tracked Objects: {exc}")
        return

    if not entities:
        render_empty_state("No Tracked Objects", "No tracked objects are currently stored for this mission.")
        return

    linked_cnt = sum(1 for e in entities if e.get("tracking_mode") == "confirmed")
    unconfirmed_cnt = len(entities) - linked_cnt
    e1, e2, e3 = st.columns(3)
    render_kpi_card(e1, "Total Tracked Objects", len(entities), "All tracked object records in this mission.", "Mission scope")
    render_kpi_card(e2, "Linked Entities", linked_cnt, "Grouped via explicit synthetic identity.", "Confirmed links", accent="green")
    render_kpi_card(e3, "Unconfirmed Observations", unconfirmed_cnt, "Kept separate (never merged by text).", "Conservative tracking", accent="amber" if unconfirmed_cnt else "green")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    categories = ["All Categories"] + sorted({e["object_category"] for e in entities})
    zones = ["All Locations"] + sorted({z for e in entities for z in e.get("zones", [])})

    c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.0, 1.0])
    search_text = c1.text_input(
        "Search Tracked Objects",
        placeholder="Search by label or location...",
        key="entity_search_input",
    )
    status_filter = c2.selectbox(
        "Tracking Status",
        ["All", "Linked Observations", "Unconfirmed Observations"],
        key="entity_status_filter",
    )
    cat_filter = c3.selectbox("Category", categories, key="entity_category_filter")
    zone_filter = c4.selectbox("Location", zones, key="entity_zone_filter")

    filtered: list[dict[str, Any]] = []
    needle = search_text.strip().lower()
    for e in entities:
        mode = e.get("tracking_mode", "unconfirmed")
        if status_filter == "Linked Observations" and mode != "confirmed":
            continue
        if status_filter == "Unconfirmed Observations" and mode != "unconfirmed":
            continue
        if cat_filter != "All Categories" and e.get("object_category") != cat_filter:
            continue
        if zone_filter != "All Locations" and zone_filter not in e.get("zones", []):
            continue
        if needle:
            haystack = " ".join(
                [
                    humanize_label(e["object_label"]),
                    e["object_label"],
                    e["object_category"],
                    " ".join(e.get("zones", [])),
                ]
            ).lower()
            if needle not in haystack:
                continue
        filtered.append(e)

    if not filtered:
        render_empty_state("No Matching Objects", "No tracked objects match your search or filter criteria.")
        return

    ent_options = {
        e["track_id"]: f"{humanize_label(e['object_label'])} ({e['observation_count']} obs)"
        for e in filtered
    }
    list_col, detail_col = st.columns([1.08, 1.0], gap="large")
    with detail_col:
        st.subheader("Entity Detail")
        selected_tid = st.selectbox(
            "Select Object to Inspect",
            options=list(ent_options.keys()),
            format_func=lambda tid: ent_options[tid],
            key="entity_selected_track_id",
        )
        entity = next(e for e in filtered if e["track_id"] == selected_tid)
        obj_name = humanize_label(entity["object_label"])
        mode = entity.get("tracking_mode", "unconfirmed")
        is_linked = mode == "confirmed"
        is_video_visual = mode == "visual_unverified"
        mode_badge = (
            badge_html("Linked Identity", "green")
            if is_linked
            else (
                badge_html("video_visual • Unverified", "amber")
                if is_video_visual
                else badge_html("Unconfirmed Observation", "amber")
            )
        )
        hist_res = toolkit.get_entity_history(track_id=entity["track_id"])
        entity_events = hist_res["data"][0].get("events", []) if (hist_res["ok"] and hist_res["data"]) else []
        entity_event_ids = {ev["event_id"] for ev in entity_events}
        related_alerts = [
            a for a in alerts if entity_event_ids.intersection(a.get("supporting_event_ids", []))
        ]

        st.markdown(
            f"""
            <div class="sg-card sg-card-info">
                <div>{mode_badge} <strong>{obj_name}</strong></div>
                <div style="font-size:0.84rem; color:#CBD5E1; margin-top:8px; line-height:1.55;">
                    <strong>Source:</strong> {'<code>video_visual</code> (YOLO + IoU tracker)' if is_video_visual else 'Telemetry / Patrol'} &bull;
                    <strong>Category:</strong> {entity['object_category'].title()} &bull;
                    <strong>Observations:</strong> {entity['observation_count']}<br/>
                    <strong>First Observed:</strong> {format_timestamp(entity['first_seen'])}<br/>
                    <strong>Last Observed:</strong> {format_timestamp(entity['last_seen'])}<br/>
                    <strong>Related Alerts:</strong> {', '.join(a['title'] for a in related_alerts) if related_alerts else 'None'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Chronological Observation History**")
        if entity_events:
            render_vertical_timeline(
                [
                    {
                        "title": humanize_label(ev["activity"]),
                        "timestamp": format_timestamp(ev["timestamp"]),
                        "zone": ev["zone"],
                        "category": entity["object_category"].title(),
                        "description": ev["description"],
                        "tone": "blue" if is_linked else "amber",
                    }
                    for ev in entity_events
                ]
            )
        else:
            render_empty_state("No Observation History", "No linked observation events found for this object.")

        render_technical_details(
            "Technical Details",
            {
                "Internal Track Ref": entity["track_id"],
                "Tracking Mode": entity.get("tracking_mode", "unconfirmed"),
                "UTC First Seen": format_utc_timestamp(entity["first_seen"]),
                "UTC Last Seen": format_utc_timestamp(entity["last_seen"]),
            },
        )

    with list_col:
        st.subheader("Tracked Object Directory")
        for entity in filtered:
            mode = entity.get("tracking_mode", "unconfirmed")
            is_linked = mode == "confirmed"
            is_video_visual = mode == "visual_unverified"
            status_label = "Linked" if is_linked else ("video_visual" if is_video_visual else "Unconfirmed")
            card_cls = "sg-card-info" if is_linked else "sg-card-warning"
            is_selected = entity["track_id"] == selected_tid
            zones_str = ", ".join(entity.get("zones", [])) or "Unknown"
            obj_name = humanize_label(entity["object_label"])
            render_selectable_card(
                title=obj_name,
                description=f"Observations: {entity['observation_count']} • Locations: {zones_str}",
                meta_line=f"First: {format_timestamp(entity['first_seen'])} • Last: {format_timestamp(entity['last_seen'])}",
                badges=[(status_label, "green" if is_linked else "amber"), (entity["object_category"], "blue")],
                card_cls=card_cls,
                is_selected=is_selected,
            )


def _select_vision_frame(key_name: str) -> None:
    """Update selected frame in session state before widgets re-instantiate."""
    st.session_state["vision_page_select"] = key_name


def render_vision_intelligence_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Vision Intelligence: Visual Evidence Gallery, BLIP/CLIP workspace, and analysis history."""
    st.title("Vision Intelligence")
    st.caption("Visual evidence analysis and object-context intelligence.")
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    try:
        mission_rec = db.get_mission(mission_id)
        stored_obs = db.query_vision_observations(mission_id=mission_id)
    except Exception as exc:
        st.error(f"Unable to load Vision Intelligence: {exc}")
        return

    obs_by_image_id = {o["image_id"]: o for o in stored_obs}
    samples: list[dict[str, Any]] = []
    manifest_meta: dict[str, Any] = {}
    if mission_id == DEFAULT_MISSION_ID and VISION_MANIFEST_PATH.exists():
        try:
            manifest_meta = json.loads(VISION_MANIFEST_PATH.read_text(encoding="utf-8"))
            samples = manifest_meta.get("samples", [])
        except Exception as exc:
            st.error(f"Failed to read vision sample manifest: {exc}")

    # Build unified image entries for the active mission (actual stored images only)
    entries: list[dict[str, Any]] = []
    if mission_id == DEFAULT_MISSION_ID:
        for s in samples:
            iid = s["image_id"]
            entries.append(
                {
                    "image_id": iid,
                    "filename": s["filename"],
                    "path": VISION_SAMPLES_DIR / s["filename"],
                    "source": s.get("attribution", manifest_meta.get("attribution", "VisDrone2019-DET")),
                    "license": s.get("license", manifest_meta.get("license", "CC BY-NC-SA 3.0")),
                    "obs": obs_by_image_id.get(iid),
                }
            )
    else:
        for o in stored_obs:
            p = Path(o["image_path"])
            entries.append(
                {
                    "image_id": o["image_id"],
                    "filename": p.name,
                    "path": p,
                    "source": "Imported Mission Image",
                    "license": "Operator Uploaded",
                    "obs": o,
                }
            )

    persisted_videos = load_mission_video_evidence(db, mission_id)
    if "uploaded_video_analysis" not in st.session_state:
        st.session_state["uploaded_video_analysis"] = {}
    if persisted_videos:
        st.session_state["uploaded_video_analysis"][mission_id] = persisted_videos[0]
    else:
        st.session_state["uploaded_video_analysis"].pop(mission_id, None)

    analysed_cnt = sum(1 for e in entries if e["obs"] is not None)
    pending_cnt = len(entries) - analysed_cnt
    video_cnt = len(persisted_videos)
    video_frame_cnt = sum(int(v.get("frame_count", 0)) for v in persisted_videos)

    ts_candidates = [o["analysis_timestamp"] for o in stored_obs if o.get("analysis_timestamp")] + [
        v["created_at"] for v in persisted_videos if v.get("created_at")
    ]
    latest_ts = format_timestamp(max(ts_candidates)) if ts_candidates else "None"

    if (entries and pending_cnt == 0) or (not entries and video_frame_cnt > 0):
        status_label = "Complete"
    elif analysed_cnt > 0 or video_frame_cnt > 0:
        status_label = "Partial"
    else:
        status_label = "Pending"

    # 1. Compact KPI strip (strictly distinguishes images, videos, and sampled video frames)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Images Analysed", analysed_cnt)
    a2.metric("Uploaded Videos", video_cnt)
    a3.metric("Analysed Video Frames", video_frame_cnt)
    a4.metric("Latest Analysis Status", status_label, delta=latest_ts if ts_candidates else None, delta_color="off")

    if not entries:
        if persisted_videos:
            st.info(
                f"No still images stored for this mission. Showing {video_cnt} persisted video(s) "
                f"({video_frame_cnt} analysed frame(s)) below."
            )
        else:
            render_empty_state(
                "No Images Stored",
                "Upload drone images, a ZIP archive, or MP4 video on the Home or Mission Datasets page to run BLIP and CLIP analysis.",
            )
        _render_video_evidence_section(db, mission_id, persisted_videos=persisted_videos)
        return

    entry_map = {f"{e['image_id']} — {e['filename']}": e for e in entries}
    option_keys = list(entry_map.keys())
    if st.session_state.get("vision_page_select") not in entry_map:
        st.session_state["vision_page_select"] = option_keys[0]

    # 2. Primary Workspace — Selected Frame Inspector (Left 53% image | Right 47% analysis)
    st.subheader("Frame Inspector")
    selected_key = st.selectbox("Selected Frame", option_keys, key="vision_page_select")
    selected = entry_map[selected_key]
    img_id = selected["image_id"]
    img_path = selected["path"]
    obs = selected["obs"]

    img_col, analysis_col = st.columns([1.15, 1.0], gap="large")
    with img_col:
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            render_error_state("Missing Image File", f"Expected image file not found: {img_path}")

        status_badge = badge_html("Analysed", "green") if obs else badge_html("Pending Analysis", "amber")
        st.markdown(
            f'<div class="sg-card sg-card-info" style="padding:10px 14px; margin-top:6px;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">'
            f'<strong style="color:#F8FAFC;">{html.escape(selected["filename"])}</strong>'
            f"{status_badge}"
            f"</div>"
            f'<div style="font-size:0.80rem; color:#94A3B8; margin-top:4px;">'
            f'Source: {html.escape(selected["source"])} &bull; Licence: {html.escape(selected["license"])}'
            f"</div></div>",
            unsafe_allow_html=True,
        )

    with analysis_col:
        if not obs:
            render_empty_state(
                "Pending Analysis",
                f"'{selected['filename']}' has not been analysed yet. Model outputs are never fabricated.",
            )
            if img_path.exists() and st.button("Analyse Selected Image on CPU", key=f"vision_run_{img_id}", type="primary", use_container_width=True):
                with st.status("Running BLIP and CLIP inference on CPU...", expanded=True) as st_box:
                    try:
                        st.write("Loading pretrained BLIP & CLIP models...")
                        pipeline = _get_lazy_vision_pipeline(str(db.db_path), db.database_url)
                        st.write(f"Analysing {selected['filename']}...")
                        pipeline.analyze_image(
                            img_path,
                            image_id=img_id,
                            is_synthetic=False,
                            persist=True,
                            mission_id=mission_id,
                        )
                        st_box.update(label="Analysis complete", state="complete", expanded=False)
                        st.rerun()
                    except Exception as exc:
                        st_box.update(label="Analysis failed", state="error", expanded=True)
                        render_error_state("Vision Analysis Failed", str(exc))
        else:
            st.subheader("BLIP Image Description")
            st.markdown(
                f'<div class="sg-card sg-card-info" style="padding:12px 16px;">'
                f'<div style="font-size:0.98rem; color:#F8FAFC; font-weight:600;">&ldquo;{html.escape(obs["caption"])}&rdquo;</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            st.subheader("CLIP Scene Similarity")
            st.caption(
                "Compares this frame against predefined text descriptions. "
                "Scores are relative similarity values, NOT probabilities or detection confidence."
            )
            candidates = obs.get("clip_candidates", [])
            if candidates:
                top_item = candidates[0]
                st.markdown(
                    f'<div class="sg-card sg-card-healthy" style="padding:10px 14px;">'
                    f'<div style="font-size:0.72rem; color:#6EE7B7; text-transform:uppercase; font-weight:600;">Top Matching Description</div>'
                    f'<div style="font-size:0.95rem; color:#F8FAFC; font-weight:600; margin-top:4px;">{html.escape(top_item["description"])}</div>'
                    f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:4px;">Relative Similarity Score: <code>{top_item["similarity_score"]}</code> (uncalibrated)</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                clip_df = pd.DataFrame(
                    [
                        {
                            "Description": item["description"],
                            "Score": float(item["similarity_score"]),
                            "Rank": f"#{item['rank']}",
                        }
                        for item in candidates
                    ]
                )
                clip_chart = (
                    alt.Chart(clip_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#3B82F6")
                    .encode(
                        x=alt.X(
                            "Score:Q",
                            axis=alt.Axis(title="Relative Similarity Score (uncalibrated)", labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B"),
                        ),
                        y=alt.Y(
                            "Description:N",
                            sort="-x",
                            axis=alt.Axis(title=None, labelColor="#E2E8F0", labelLimit=320, domainColor="#1E293B"),
                        ),
                        tooltip=["Rank", "Description", "Score"],
                    )
                    .properties(height=max(155, len(candidates) * 32), background="#111827")
                    .configure_view(strokeWidth=0, fill="#111827")
                )
                st.altair_chart(clip_chart, use_container_width=True)
            else:
                render_empty_state("No CLIP Rankings", "No CLIP candidate rankings are stored for this image.")

            render_technical_details(
                f"Technical Details — {selected['filename']}",
                {
                    "Image ID": obs["image_id"],
                    "Vision Record ID": obs["vision_id"],
                    "Models Used": obs["model_name"],
                    "UTC Timestamp": format_utc_timestamp(obs["analysis_timestamp"]),
                    "Attribution": selected.get("source"),
                    "License": selected.get("license"),
                },
            )

    # 3. Visual Evidence Gallery — Below the Inspector (4-column responsive grid)
    st.subheader("Visual Evidence Gallery")
    st.caption("Select any stored frame to load it into the Frame Inspector above.")
    gal_cols = st.columns(4)
    for idx, entry in enumerate(entries):
        key_name = f"{entry['image_id']} — {entry['filename']}"
        is_sel = st.session_state.get("vision_page_select") == key_name
        with gal_cols[idx % 4]:
            sel_cls = "sg-card sg-card-selected" if is_sel else "sg-card sg-card-info"
            status_badge = badge_html("Analysed", "green") if entry["obs"] else badge_html("Pending", "amber")
            st.markdown(
                f'<div class="{sel_cls}" style="padding:8px 10px; margin-bottom:6px;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:4px;">'
                f'<strong style="font-size:0.78rem; color:#F8FAFC;">{html.escape(entry["filename"])}</strong>'
                f"{status_badge}"
                f"</div></div>",
                unsafe_allow_html=True,
            )
            if entry["path"].exists():
                st.image(str(entry["path"]), use_container_width=True)
            else:
                st.warning(f"Missing image: {entry['filename']}")
            short_cap = (
                entry["obs"]["caption"][:44] + ("..." if len(entry["obs"]["caption"]) > 44 else "")
                if entry["obs"]
                else "Pending CPU analysis"
            )
            st.caption(short_cap)
            st.button(
                "Selected" if is_sel else "Select",
                key=f"vision_gal_{entry['image_id']}",
                type="primary" if is_sel else "secondary",
                use_container_width=True,
                on_click=_select_vision_frame,
                args=(key_name,),
            )

    # 4. Analysis History
    st.subheader("Analysis History")
    if stored_obs:
        history_rows = [
            {
                "Timestamp (IST)": format_timestamp(o["analysis_timestamp"]),
                "Image": Path(o["image_path"]).name,
                "Caption Summary": o["caption"],
                "Status": "Analysed",
            }
            for o in sorted(stored_obs, key=lambda r: r.get("analysis_timestamp", ""), reverse=True)
        ]
        st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
    else:
        render_empty_state("No Analysis History", "Run CPU analysis on a stored frame to record results.")

    # 5. Persistent Upload Video Evidence
    _render_video_evidence_section(db, mission_id, persisted_videos=persisted_videos)


def _render_video_evidence_section(
    db: SkyguardDatabase,
    mission_id: str,
    persisted_videos: list[dict[str, Any]] | None = None,
) -> None:
    """Render MP4 Upload Video Evidence & persistent 1 FPS BLIP/CLIP analysis workspace."""
    st.divider()
    st.subheader("Upload Video Evidence")
    st.caption(
        "Upload any valid MP4 clip (up to 50 MB) for on-demand 1 FPS frame extraction and BLIP/CLIP analysis. "
        "Uploaded videos, sampled frames, and analysis results are persisted to the active mission."
    )

    uploaded_video = st.file_uploader(
        "Upload MP4 Video",
        type=["mp4"],
        accept_multiple_files=False,
        key=f"vision_video_uploader_{mission_id}",
        help=f"Supported format: .mp4 (up to {MAX_VIDEO_BYTES // (1024 * 1024)} MB).",
    )

    if persisted_videos is None:
        persisted_videos = load_mission_video_evidence(db, mission_id)

    if "uploaded_video_analysis" not in st.session_state:
        st.session_state["uploaded_video_analysis"] = {}

    if persisted_videos:
        st.session_state["uploaded_video_analysis"][mission_id] = persisted_videos[0]
    else:
        st.session_state["uploaded_video_analysis"].pop(mission_id, None)

    if uploaded_video is None and not persisted_videos:
        render_empty_state(
            "No Video Uploaded",
            "Upload an MP4 file above to preview it, inspect duration/resolution, and run 1 FPS BLIP + CLIP analysis.",
        )
    elif uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        try:
            meta = validate_and_inspect_video(uploaded_video.name, video_bytes)
        except VideoValidationError as exc:
            render_error_state("Invalid Video File", str(exc))
            return

        vid_col, meta_col = st.columns([1.2, 1.0], gap="large")
        with vid_col:
            st.video(video_bytes)
        with meta_col:
            st.markdown(
                f'<div class="sg-card sg-card-info">'
                f'<div style="font-size:0.74rem; color:#60A5FA; font-weight:600; text-transform:uppercase;">Uploaded Video Ready</div>'
                f'<div style="font-size:0.98rem; color:#F8FAFC; font-weight:600; margin-top:4px;">{html.escape(meta["filename"])}</div>'
                f'<div style="font-size:0.84rem; color:#CBD5E1; margin-top:8px; line-height:1.6;">'
                f'<strong>Duration:</strong> {html.escape(meta["duration_label"])} ({meta["duration_sec"]}s)<br/>'
                f'<strong>Resolution:</strong> {html.escape(meta["resolution"])}<br/>'
                f'<strong>Frame Rate:</strong> {meta["fps"]} FPS'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("Analyse Video", key="vision_analyze_video_btn", type="primary", use_container_width=True):
                progress = st.progress(0, text="Extracting representative frames (~1 FPS)...")
                with st.status("Analysing uploaded video on CPU...", expanded=True) as vid_status:
                    try:
                        st.write("Decoding MP4, sampling ~1 frame per second, and running BLIP + CLIP...")
                        pipeline = _get_lazy_vision_pipeline(str(db.db_path), db.database_url)

                        def _on_vid_progress(cur: int, tot: int, ts_lbl: str) -> None:
                            pct = 20 + int((cur / max(tot, 1)) * 75)
                            progress.progress(pct, text=f"Analysing frame {cur}/{tot} (@ {ts_lbl})...")

                        result = persist_video_analysis(
                            db=db,
                            mission_id=mission_id,
                            filename=meta["filename"],
                            video_bytes=video_bytes,
                            pipeline=pipeline,
                            on_progress=_on_vid_progress,
                        )
                        st.session_state["uploaded_video_analysis"][mission_id] = result
                        progress.progress(100, text="Video analysis complete.")
                        vid_status.update(label="Video analysis complete", state="complete", expanded=False)
                        st.rerun()
                    except DuplicateVideoError as exc:
                        progress.empty()
                        vid_status.update(label="Video already stored", state="complete", expanded=False)
                        if exc.existing_record is not None:
                            st.session_state["uploaded_video_analysis"][mission_id] = exc.existing_record
                        st.info("This video is already stored in this mission. Showing the existing persisted analysis below.")
                    except Exception as exc:
                        progress.empty()
                        vid_status.update(label="Video analysis failed", state="error", expanded=True)
                        render_error_state("Video Analysis Failed", str(exc))

    # Display persisted video analysis results for active mission (source of truth: SQLite)
    vid_result = persisted_videos[0] if persisted_videos else None
    if vid_result:
        det_cnt = int(vid_result.get("detection_count", 0))
        trk_cnt = int(vid_result.get("track_count", 0))
        frame_badge = badge_html(f"{vid_result['frame_count']} Sampled Frames", "blue")
        det_badge = badge_html(f"{det_cnt} Detections", "blue") if det_cnt else ""
        trk_badge = badge_html(f"{trk_cnt} Visual Tracks (Unverified)", "amber") if trk_cnt else ""
        h_vid, h_clr = st.columns([3, 1])
        h_vid.markdown("**Video Analysis Summary**")
        if h_clr.button("Clear Video Context", key="vision_clear_video_btn"):
            st.session_state["uploaded_video_analysis"].pop(mission_id, None)
            db.delete_video_evidence(mission_id=mission_id)
            st.rerun()
        st.markdown(
            f'<div class="sg-card sg-card-healthy">'
            f'<div>{badge_html("Video Analysed", "green")}{frame_badge}{det_badge}{trk_badge} '
            f'<strong>{html.escape(vid_result["filename"])}</strong></div>'
            f'<div style="font-size:0.86rem; color:#CBD5E1; margin-top:6px; line-height:1.5;">{html.escape(vid_result["summary"])}</div>'
            f'<div style="font-size:0.78rem; color:#94A3B8; margin-top:6px;">'
            f"Note: Sampling at ~1 FPS may miss events occurring between sampled frames. "
            f"YOLO detections and visual tracks (<code>visual_unverified</code>) do not establish verified identity or security threats."
            f"</div></div>",
            unsafe_allow_html=True,
        )

        tracks_list = vid_result.get("tracks") or []
        if tracks_list:
            st.markdown("**Visual Object Tracks (`visual_unverified`)**")
            trk_rows = [
                {
                    "Track ID": t["track_id"],
                    "Class": t["class_name"],
                    "Status": t.get("tracking_mode", "visual_unverified"),
                    "Frames": t["frame_count"],
                    "First Seen": t["first_seen_label"],
                    "Last Seen": t["last_seen_label"],
                    "Max Conf": f"{t['max_confidence']:.2f}",
                }
                for t in tracks_list
            ]
            st.dataframe(pd.DataFrame(trk_rows), use_container_width=True, hide_index=True)

        st.markdown("**Extracted Frame Analysis**")
        f_cols = st.columns(3)
        for idx, fr in enumerate(vid_result["frames"]):
            with f_cols[idx % 3]:
                frame_dets = fr.get("detections") or []
                if fr.get("thumbnail_bytes"):
                    annotated_bytes = (
                        draw_detections_on_image(fr["thumbnail_bytes"], frame_dets)
                        if frame_dets
                        else fr["thumbnail_bytes"]
                    )
                    st.image(annotated_bytes, caption=f"Timestamp: {fr['timestamp_label']}", use_container_width=True)
                else:
                    st.caption(f"Timestamp: {fr['timestamp_label']} (thumbnail unavailable on disk)")
                det_line = ""
                if frame_dets:
                    det_tags = ", ".join(
                        f"{d.get('track_id') or 'det'}: {d['class_name']} ({d['confidence']:.2f})"
                        for d in frame_dets
                    )
                    det_line = (
                        f'<div style="font-size:0.75rem; color:#93C5FD; margin-top:4px;">'
                        f'<strong>YOLO:</strong> {html.escape(det_tags)}</div>'
                    )
                st.markdown(
                    f'<div class="sg-card sg-card-info" style="padding:8px 12px;">'
                    f'<div style="font-size:0.80rem; color:#F8FAFC;"><strong>BLIP:</strong> {html.escape(fr["caption"])}</div>'
                    f'<div style="font-size:0.76rem; color:#94A3B8; margin-top:4px;">'
                    f'<strong>Top CLIP:</strong> {html.escape(fr["top_match"])} (score: <code>{fr["top_score"]}</code>, uncalibrated)'
                    f"</div>{det_line}</div>",
                    unsafe_allow_html=True,
                )


def render_security_analyst_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """Security Analyst: interactive Security Operations investigation workspace."""
    st.title("Security Analyst")
    st.caption("Mission investigation and security intelligence.")
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    mission_rec = db.get_mission(mission_id)
    mission_name = (mission_rec or {}).get("name", mission_id)
    mission_status = str((mission_rec or {}).get("status", "ready")).upper()
    status_tone = "green" if mission_status == "READY" else "amber"

    st.markdown(
        f'<div class="sg-card sg-card-info" style="padding:8px 14px; margin-bottom:12px;">'
        f'<div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">'
        f'<div>{badge_html("Active Mission", "blue")}{badge_html(mission_status, status_tone)} <strong>{html.escape(mission_name)}</strong></div>'
        f'<span style="font-size:0.78rem; color:#94A3B8;">Stored mission records only &bull; Isolated follow-up memory</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    memory, chat_history = get_mission_analyst_state(mission_id)
    analyst_agent = SecurityAnalystAgent(db=db, mission_id=mission_id)
    analyst_agent.memory = memory
    analyst_agent.workflow.memory = memory

    # Lookup tables for compact alert cards & readable evidence summaries
    all_alerts = {a["alert_id"]: a for a in db.query_alerts(mission_id=mission_id)}
    all_events = {e["event_id"]: e for e in db.query_events(mission_id=mission_id)}
    m_vision = db.query_vision_observations(mission_id=mission_id)
    persisted_videos = load_mission_video_evidence(db, mission_id)
    if persisted_videos:
        video_evidence = persisted_videos[0]
        st.session_state.setdefault("uploaded_video_analysis", {})[mission_id] = video_evidence
    else:
        video_evidence = st.session_state.get("uploaded_video_analysis", {}).get(mission_id)

    video_frame_total = sum(int(v.get("frame_count", 0)) for v in persisted_videos)
    st.caption(
        f"Mission Data Sources — Mission Observations (telemetry-correlated): {len(all_events)} | "
        f"Video Observations: {video_frame_total} frame(s) ({len(persisted_videos)} video) | "
        f"Vision Image Records: {len(m_vision)} | Alerts: {len(all_alerts)}"
    )
    if video_evidence:
        st.caption(f"Uploaded Video Evidence Available: **{video_evidence['filename']}** ({video_evidence['frame_count']} sampled frame(s))")

    # Compact suggested investigation questions
    grouped_suggestions: list[tuple[str, str]] = [
        ("Suspicious activities", "Are there any suspicious activities?"),
        ("Vehicle activity", "Which vehicles appeared most frequently?"),
        ("Unidentified people", "Were unidentified people observed near restricted areas?"),
        ("Latest security alert", "Explain the latest security alert."),
        ("Incident timeline", "Summarise the latest incident."),
    ]
    if video_evidence:
        grouped_suggestions.append(
            ("Video content", "What is visible in this video?")
        )
    elif m_vision:
        grouped_suggestions.append(
            ("Vision analysis", f"What did the vision system observe in {m_vision[0]['image_id']}?")
        )

    st.markdown("**Suggested Investigations**")
    s_cols = st.columns(len(grouped_suggestions))
    suggested_q: str | None = None
    for idx, (short_label, query_text) in enumerate(grouped_suggestions):
        if s_cols[idx].button(short_label, key=f"analyst_suggest_{idx}", help=query_text, use_container_width=True):
            suggested_q = query_text

    # Handle suggestion click immediately before rendering conversation
    if suggested_q:
        response = analyst_agent.ask(suggested_q, video_evidence=video_evidence)
        asked_at = datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")
        chat_history.append({"question": suggested_q, "asked_at": asked_at, "response": response})

    # Conversation History (chronological so latest response sits directly above bottom input)
    if not chat_history:
        if persisted_videos or all_events or m_vision:
            st.info(
                "Ready for investigation — all persisted mission observations, alerts, and video evidence "
                "are loaded from SQLite (no re-upload required)."
            )
        render_empty_state(
            "Ready for Investigation",
            "Select a suggested investigation above or ask a follow-up question below.",
        )
    else:
        for turn in chat_history:
            resp = turn["response"]
            why_matters = resp.get(
                "why_it_matters",
                "Rule-triggered alerts and unusual activity require operator verification before treating them as confirmed security incidents.",
            )
            asked_at = turn.get("asked_at", "")
            ev_ids = resp.get("supporting_event_ids", [])
            al_ids = resp.get("related_alert_ids", [])
            vis_ids = resp.get("vision_ids", [])
            vis_ev = resp.get("vision_evidence", [])
            vis_count = len(vis_ids) if vis_ids else len(vis_ev)

            # Operator message
            st.markdown(
                f'<div style="background-color:#0F172A; border:1px solid #1E293B; border-left:3px solid #64748B; '
                f'border-radius:8px; padding:10px 14px; margin:12px 0 6px 0;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span style="font-size:0.74rem; font-weight:600; color:#94A3B8; text-transform:uppercase;">Operator</span>'
                f'<span style="font-size:0.74rem; color:#94A3B8;">{html.escape(asked_at)}</span>'
                f"</div>"
                f'<div style="font-size:0.95rem; color:#F8FAFC; font-weight:600; margin-top:4px;">{html.escape(turn["question"])}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            # Investigation Summary + Severity & Evidence Distinction
            matched_alerts = [all_alerts[aid] for aid in al_ids if aid in all_alerts]
            sev_badges = "".join(
                badge_html(
                    f"{a['severity']} Alert",
                    "red" if a.get("classification") == "security_threat" or a.get("severity") == "HIGH" else "amber",
                )
                for a in matched_alerts
            )
            is_video_response = resp.get("evidence_source") == "video" or (
                not ev_ids and bool(vis_ids) and all("@" in str(vid) for vid in vis_ids)
            )
            obs_list = resp.get("relevant_observations") or []

            if is_video_response:
                src_name = resp.get("video_filename") or (
                    video_evidence.get("filename") if video_evidence else "uploaded video"
                )
                ts_items = resp.get("video_timestamps") or [
                    str(v).split("@", 1)[1] for v in vis_ids if "@" in str(v)
                ]
                ts_text = ", ".join(ts_items[:10]) + ("..." if len(ts_items) > 10 else "")
                summary_badges = (
                    f"{sev_badges}"
                    f"{badge_html(f'{len(vis_ids)} Video Observation(s)', 'blue')}"
                    f"{badge_html('0 Mission Observation(s)', 'blue')}"
                    f"{badge_html(f'{len(matched_alerts)} Unverified Alert(s)', 'amber' if matched_alerts else 'green')}"
                )
                obs_summary = (
                    f"{len(vis_ids)} analysed video frame(s) used from '{src_name}' "
                    f"(timestamps: {ts_text or 'N/A'}). "
                    "0 telemetry-correlated mission observations were used."
                )
            else:
                summary_badges = (
                    f"{sev_badges}"
                    f"{badge_html(f'{len(ev_ids)} Mission Observation(s)', 'blue')}"
                    + (badge_html(f"{vis_count} Vision Record(s)", "blue") if vis_count > 0 else "")
                    + badge_html(f"{len(matched_alerts)} Unverified Alert(s)", "amber" if matched_alerts else "green")
                )
                if ev_ids and vis_count:
                    obs_summary = (
                        f"{len(ev_ids)} telemetry-correlated mission observation(s) and "
                        f"{vis_count} vision record(s) retrieved from stored mission records."
                    )
                elif ev_ids:
                    obs_summary = (
                        f"{len(ev_ids)} telemetry-correlated mission observation(s) retrieved from stored mission records."
                    )
                elif vis_count:
                    obs_summary = (
                        f"{vis_count} vision image record(s) retrieved from stored mission records "
                        "(0 telemetry-correlated mission observations)."
                    )
                elif obs_list:
                    obs_summary = f"{len(obs_list)} supporting finding(s) retrieved from stored mission records."
                else:
                    obs_summary = "No matching telemetry-correlated mission observations found in stored mission records."

            st.markdown(
                f'<div class="sg-card sg-card-info" style="margin-bottom:6px;">'
                f'<div style="margin-bottom:8px;">{summary_badges}</div>'
                f'<div style="font-size:0.74rem; color:#60A5FA; font-weight:600; text-transform:uppercase;">1. Direct Answer</div>'
                f'<div style="font-size:0.95rem; color:#F8FAFC; margin:4px 0 10px 0; line-height:1.5;">{html.escape(sanitize_operator_text(resp["direct_answer"]))}</div>'
                f'<div style="font-size:0.74rem; color:#94A3B8; font-weight:600; text-transform:uppercase;">2. What the System Observed:</div>'
                f'<div style="font-size:0.86rem; color:#CBD5E1; margin:4px 0 10px 0;">{html.escape(obs_summary)}</div>'
                f'<div style="font-size:0.74rem; color:#60A5FA; font-weight:600; text-transform:uppercase;">3. Why It Matters</div>'
                f'<div style="font-size:0.86rem; color:#CBD5E1; margin:4px 0 10px 0; line-height:1.45;">{html.escape(sanitize_operator_text(why_matters))}</div>'
                f'<div style="font-size:0.74rem; color:#6EE7B7; font-weight:600; text-transform:uppercase;">4. Recommended Next Step</div>'
                f'<div style="font-size:0.86rem; color:#E2E8F0; margin-top:4px; line-height:1.45;">{html.escape(sanitize_operator_text(resp.get("recommended_next_action", "Continue routine monitoring.")))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            # Compact Alert Findings when alerts exist
            if matched_alerts:
                for al in matched_alerts:
                    tone = "red" if al.get("classification") == "security_threat" or al.get("severity") == "HIGH" else "amber"
                    card_cls = "sg-card-threat" if tone == "red" else "sg-card-warning"
                    st.markdown(
                        f'<div class="sg-card {card_cls}" style="padding:10px 14px; margin-bottom:6px;">'
                        f'<div>{badge_html(al["severity"], tone)}{badge_html(al["zone"], "blue")} <strong>{html.escape(al["title"])}</strong></div>'
                        f'<div style="font-size:0.83rem; color:#CBD5E1; margin-top:4px;">{html.escape(sanitize_operator_text(al["description"]))}</div>'
                        f'<div style="font-size:0.76rem; color:#94A3B8; margin-top:4px;">Flagged at {html.escape(format_timestamp(al["timestamp"]))}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            # Collapsed Detailed Observations
            obs_expander_label = (
                f"View Video Frame Observations ({len(obs_list)})"
                if is_video_response
                else f"View Detailed Observations ({len(obs_list)})"
            )
            with st.expander(obs_expander_label):
                if obs_list:
                    for obs_item in obs_list:
                        st.markdown(f"- {sanitize_operator_text(obs_item)}")
                else:
                    st.caption("No matching observations in stored records.")

            # 5. Supporting Evidence (readable summaries + nested technical identifiers)
            ev_expander_label = (
                f"5. Supporting Evidence (Video Observations: {len(vis_ids)} | Mission Observations: {len(ev_ids)} | Alerts: {len(al_ids)})"
                if is_video_response
                else f"5. Supporting Evidence (Vision Records: {vis_count} | Mission Observations: {len(ev_ids)} | Alerts: {len(al_ids)})"
            )
            with st.expander(ev_expander_label):
                if ev_ids:
                    st.markdown("**Mission Observations (Telemetry-Correlated)**")
                    for eid in ev_ids:
                        ev = all_events.get(eid)
                        if ev:
                            st.markdown(f"- **{format_timestamp(ev['timestamp'])}** ({ev['zone']}): {ev['description']}")
                if matched_alerts:
                    st.markdown("**Alert Records**")
                    for al in matched_alerts:
                        st.markdown(f"- **{al['title']}** ({al['severity']}, {al['zone']}): {sanitize_operator_text(al['description'])}")
                if vis_ev:
                    st.markdown("**Video Observations (Sampled Frames)**" if is_video_response else "**Vision Observations**")
                    for ve in vis_ev:
                        st.markdown(f"- {ve}")
                st.caption(
                    f"Technical Details — Mission Observations: {', '.join(ev_ids) if ev_ids else 'None'} | "
                    f"Alerts: {', '.join(al_ids) if al_ids else 'None'} | "
                    f"{'Video Frames' if is_video_response else 'Vision'}: {', '.join(vis_ids) if vis_ids else 'None'} | "
                    f"Limitations: {resp.get('confidence_and_limitations', 'N/A')}"
                )

    # Bottom Follow-up Question Input
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.form("analyst_chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Follow-up Investigation",
            placeholder="Ask a follow-up question about this mission...",
            key="analyst_chat_input",
        )
        c_ask, c_reset, _ = st.columns([1, 1, 2])
        submitted = c_ask.form_submit_button("Investigate", type="primary")
        cleared = c_reset.form_submit_button("Clear Session Memory")

    if cleared:
        memory.clear()
        chat_history.clear()
        st.rerun()

    if submitted and user_input.strip():
        q_text = user_input.strip()
        video_input: Any = persisted_videos if persisted_videos else video_evidence
        response = analyst_agent.ask(q_text, video_evidence=video_input)
        asked_at = datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")
        chat_history.append({"question": q_text, "asked_at": asked_at, "response": response})
        st.rerun()


def render_system_information_page(
    db: SkyguardDatabase,
    mission_id: str = DEFAULT_MISSION_ID,
) -> None:
    """System Information: architecture, data & processing counts, stack, attribution, and limitations."""
    st.title("System Information")
    st.caption(
        "Platform architecture, active mission storage summary, technology stack, dataset attribution, and operational boundaries."
    )
    st.markdown('<div class="sg-header-rule"></div>', unsafe_allow_html=True)

    try:
        mission_rec = db.get_mission(mission_id)
        counts = db.get_table_counts(mission_id=mission_id)
    except Exception as exc:
        st.error(f"Unable to load system storage summary: {exc}")
        mission_rec = None
        counts = {}

    cfg = AlertConfig()
    mission_name = (mission_rec or {}).get("name", mission_id)
    mission_status = str((mission_rec or {}).get("status", "ready")).upper()
    mission_source = str((mission_rec or {}).get("source_type", "unknown")).replace("_", " ").title()

    # 1. Application Overview
    st.subheader("Application Overview")
    st.markdown(
        f'<div class="sg-card sg-card-healthy">'
        f'<div>{badge_html("SKYGUARD v1.0", "blue")}{badge_html("Prototype Mode", "amber")}{badge_html(f"Mission: {mission_status}", "green" if mission_status == "READY" else "amber")}</div>'
        f'<div style="font-size:0.9rem; color:#F8FAFC; font-weight:600; margin-top:8px;">Agentic Drone Security Operations &amp; Intelligence Platform</div>'
        f'<div style="font-size:0.86rem; color:#CBD5E1; margin-top:6px; line-height:1.55;">'
        f"<strong>Purpose:</strong> Correlate drone patrol observations and flight telemetry, evaluate rule-based security alerts, "
        f"analyse aerial imagery with BLIP and CLIP, and answer operator questions grounded strictly in stored mission records.<br/>"
        f"<strong>Active Mission Context:</strong> {html.escape(mission_name)} (<code>{html.escape(mission_id)}</code> &bull; Source: {html.escape(mission_source)})"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # 2. Data & Processing (actual mission-scoped counts)
    st.subheader("Data & Processing")
    d1, d2, d3 = st.columns(3)
    render_kpi_card(d1, "Observations", counts.get("frames", 0), "Drone patrol frame records stored.", f"Mission: {mission_name}")
    render_kpi_card(d2, "Telemetry Records", counts.get("telemetry", 0), "Correlated drone flight data records.", "Altitude, battery, signal")
    render_kpi_card(d3, "Tracked Objects", counts.get("tracked_entities", 0), "Linked & unconfirmed object tracks.", "Cross-frame tracking")
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    d4, d5, d6 = st.columns(3)
    render_kpi_card(d4, "Evaluated Alerts", counts.get("alerts", 0), "Rule-triggered alerts requiring review.", "Pattern evaluation")
    render_kpi_card(d5, "Vision Records", counts.get("vision_observations", 0), "Images processed by BLIP & CLIP.", "CPU inference")
    render_kpi_card(
        d6,
        "Mission Readiness",
        mission_status,
        "Current operational readiness state.",
        f"Source: {mission_source}",
        accent="green" if mission_status == "READY" else "amber",
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 3. Architecture Overview & 4. Technology Stack
    arch_col, stack_col = st.columns([1.05, 1.0], gap="large")
    with arch_col:
        st.subheader("Architecture Overview")
        st.markdown(
            '<div class="sg-card sg-card-info">'
            '<div style="font-size:0.86rem; color:#CBD5E1; line-height:1.7;">'
            "<strong>1. Streamlit Frontend:</strong> Native multipage UI (<code>st.navigation</code>) with mission-isolated session state.<br/>"
            "<strong>2. Python Event Engine:</strong> <code>EventProcessor</code>, <code>EntityTracker</code>, and <code>AlertEngine</code> correlate telemetry and flag patterns.<br/>"
            "<strong>3. Vision Models:</strong> Lazy-loaded <code>BLIP</code> (captioning) and <code>CLIP</code> (text-image similarity) running on CPU.<br/>"
            "<strong>4. SQLite Persistence:</strong> Mission-scoped tables with foreign-key enforcement and parameterized queries.<br/>"
            "<strong>5. Security Analyst Agent:</strong> <code>AgentToolkit</code> + <code>SecurityAnalystAgent</code> answer questions strictly from stored mission evidence."
            "</div></div>",
            unsafe_allow_html=True,
        )

    with stack_col:
        st.subheader("Technology Stack")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Layer": "Runtime & Language", "Component": "Python 3.10.11"},
                    {"Layer": "Web Interface", "Component": "Streamlit 1.47.0 + Altair"},
                    {"Layer": "Database", "Component": "SQLite 3 (mission-isolated schema)"},
                    {"Layer": "Image Captioning", "Component": BLIP_MODEL_NAME},
                    {"Layer": "Scene Similarity", "Component": CLIP_MODEL_NAME},
                    {"Layer": "Testing", "Component": "Pytest + Streamlit AppTest"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    # 5. Dataset Attribution & 6. Operational Limitations
    attr_col, lim_col = st.columns([1.0, 1.0], gap="large")
    with attr_col:
        st.subheader("Dataset Attribution")
        st.markdown(
            '<div class="sg-card sg-card-info">'
            '<div style="font-size:0.86rem; color:#CBD5E1; line-height:1.6;">'
            "<strong>Synthetic Demonstration Records:</strong> Baseline patrol frames, telemetry, entities, events, and alerts are synthetic records created for prototype evaluation.<br/><br/>"
            "<strong>External Image Samples:</strong> Offline evaluation images are sourced from <strong>VisDrone2019-DET</strong> under the <strong>CC BY-NC-SA 3.0</strong> licence and are stored separately from synthetic patrol logs.<br/><br/>"
            "<strong>Operator Uploads:</strong> Custom missions imported via Mission Datasets remain isolated under their own mission identifier."
            "</div></div>",
            unsafe_allow_html=True,
        )

    with lim_col:
        st.subheader("Operational Limitations")
        st.markdown(
            '<div class="sg-card sg-card-warning">'
            '<div style="font-size:0.86rem; color:#CBD5E1; line-height:1.6;">'
            "&bull; <strong>No Live Drone Feed:</strong> Stored patrol observations and telemetry are synthetic or uploaded datasets, not live UAV streams.<br/>"
            "&bull; <strong>Local CPU Vision Inference:</strong> BLIP and CLIP run locally on CPU without external paid APIs.<br/>"
            "&bull; <strong>Uncalibrated CLIP Scores:</strong> CLIP outputs relative similarity scores, not calibrated probabilities or object-detection confidences.<br/>"
            "&bull; <strong>Decision Support Only:</strong> SKYGUARD does not issue flight commands or control physical drones."
            "</div></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Technical Details & Terminology Guide"):
        st.markdown(
            f"- **Operator Display Timezone:** IST (`Asia/Kolkata`) | **Alert Evaluation Timezone:** `{cfg.evaluation_timezone}` (stored in UTC)\n"
            f"- **Loitering Threshold:** `{cfg.loitering_min_observations}` observations over `>= {cfg.loitering_min_duration_minutes}` min (`max gap {cfg.loitering_max_gap_minutes}` min)\n\n"
            "| Operator Term | Internal Term | Meaning |\n"
            "|---|---|---|\n"
            "| Video Observation | Frame | Drone camera frame description |\n"
            "| Drone Flight Data | Telemetry | Altitude, battery, coordinates, and signal status |\n"
            "| Detected Activity | Event | Structured activity extracted from an observation |\n"
            "| Tracked Object | Entity | Person or vehicle observed across patrols |\n"
            "| Image Analysis Result | Vision Observation | BLIP caption & CLIP similarity ranking |"
        )
