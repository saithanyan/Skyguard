"""Landing Page (Home) and Mission Datasets Management UI for SKYGUARD."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.components import (
    render_empty_state,
    render_error_state,
    render_page_header,
    render_technical_details,
)
from dashboard.theme import badge_html, format_timestamp
from dashboard.views_intel import _get_lazy_vision_pipeline
from database.db import SkyguardDatabase
from engine.mission_importer import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_FILE_BYTES,
    MAX_ZIP_FILES,
    MAX_ZIP_UNCOMPRESSED_BYTES,
    MissionImportError,
    MissionImporter,
)
from vision.video_helper import (
    ALLOWED_VIDEO_EXTENSIONS,
    DuplicateVideoError,
    MAX_VIDEO_BYTES,
    VideoValidationError,
    persist_video_analysis,
)


def render_landing_page(
    db: SkyguardDatabase,
    mission_id: str | None = None,
    active_mission: dict[str, Any] | None = None,
) -> None:
    """Professional product landing and operations entry point (no raw DB dumps)."""
    hero_col, summary_col = st.columns([1.45, 1.0], gap="large")

    with hero_col:
        st.markdown(
            """
            <div style="padding: 8px 0 14px 0;">
                <div style="font-size:0.78rem; color:#60A5FA; font-weight:700; letter-spacing:0.10em; text-transform:uppercase;">
                    SKYGUARD &bull; DRONE SECURITY OPERATIONS
                </div>
                <h1 style="margin:8px 0 10px 0; font-size:2.15rem; line-height:1.18; color:#F8FAFC;">
                    Intelligent Drone Security Operations.
                </h1>
                <p style="font-size:0.98rem; color:#CBD5E1; line-height:1.6; margin:0 0 18px 0; max-width:620px;">
                    Correlate aerial patrol observations and flight telemetry, evaluate rule-based
                    security alerts, analyse imagery with BLIP and CLIP, and investigate mission
                    evidence in plain English.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_act1, c_act2, _ = st.columns([1.15, 1.0, 0.5])
        if c_act1.button("Open Operations Dashboard", type="primary", key="landing_open_mission"):
            st.switch_page("pages/overview.py")
        if c_act2.button("Create New Mission", key="landing_create_mission"):
            st.switch_page("pages/mission-datasets.py")

    with summary_col:
        st.subheader("Selected Mission Overview")
        refreshed_mission = db.get_mission(mission_id) if mission_id else active_mission
        persisted_videos = db.query_video_evidence(mission_id=mission_id) if mission_id else []
        video_frames_total = sum(int(v.get("frame_count", 0)) for v in persisted_videos)
        if refreshed_mission:
            status = refreshed_mission.get("status", "ready").upper()
            tone = "green" if status == "READY" else ("amber" if status == "PROCESSING" else "red")
            last_proc = format_timestamp(refreshed_mission.get("created_at"))
            source_label = str(refreshed_mission.get("source_type", "unknown")).replace("_", " ").title()
            location_label = html.escape((refreshed_mission.get("location") or "").strip() or "Not specified")
            st.markdown(
                f"""
                <div class="sg-card sg-card-info" style="padding:18px 20px;">
                    <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">
                        <strong style="font-size:1.02rem; color:#F8FAFC;">{html.escape(refreshed_mission['name'])}</strong>
                        {badge_html(status, tone)}
                    </div>
                    <div style="font-size:0.80rem; color:#60A5FA; margin-bottom:6px;">
                        Location: {location_label}
                    </div>
                    <div style="font-size:0.86rem; color:#CBD5E1; line-height:1.45; margin-bottom:14px;">
                        {html.escape(refreshed_mission['description'])}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; border-top:1px solid #1E293B; padding-top:12px;">
                        <div>
                            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">Observations</div>
                            <div style="font-size:0.88rem; color:#F8FAFC; font-weight:600; margin-top:2px;">{refreshed_mission.get('frame_count', 0)}</div>
                        </div>
                        <div>
                            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">Flagged Alerts</div>
                            <div style="font-size:0.88rem; color:#F8FAFC; font-weight:600; margin-top:2px;">{refreshed_mission.get('alert_count', 0)}</div>
                        </div>
                        <div>
                            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">Images / Videos (Frames)</div>
                            <div style="font-size:0.88rem; color:#F8FAFC; font-weight:600; margin-top:2px;">{refreshed_mission.get('vision_count', 0)} / {len(persisted_videos)} ({video_frames_total})</div>
                        </div>
                        <div>
                            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">Dataset Type &bull; Updated</div>
                            <div style="font-size:0.80rem; color:#F8FAFC; font-weight:600; margin-top:2px;">{source_label} &bull; {last_proc}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_empty_state(
                "No Mission Selected",
                "Create or upload a mission dataset to begin monitoring.",
            )

    st.divider()

    # Unified Home Upload Experience
    _render_home_upload_section(db, mission_id, refreshed_mission)

    st.divider()

    # Platform Capabilities
    st.subheader("Platform Capabilities")
    k1, k2, k3, k4 = st.columns(4)
    capabilities = [
        ("📡 Flight & Observation Intelligence", "Correlate drone patrol frames, flight telemetry, and zones in IST."),
        ("👁️ Vision Intelligence", "Generate BLIP image captions and CLIP similarity rankings on aerial imagery."),
        ("🚨 Automated Alert Evaluation", "Detect restricted-zone loitering, unusual vehicles, and telemetry issues."),
        ("🛡️ Security Analyst", "Ask plain-English questions grounded strictly in verified mission records."),
    ]
    for col, (title, desc) in zip((k1, k2, k3, k4), capabilities):
        col.markdown(
            f"""
            <div class="sg-card" style="height:100%; padding:14px 16px;">
                <div style="font-size:0.86rem; font-weight:600; color:#F8FAFC; margin-bottom:6px;">{title}</div>
                <div style="font-size:0.83rem; color:#94A3B8; line-height:1.45;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Getting Started
    st.subheader("Getting Started")
    s1, s2, s3 = st.columns(3)
    steps = [
        ("1. Select or create a mission", "Choose an active mission in the sidebar or create one in Mission Datasets."),
        ("2. Import telemetry and imagery", "Upload JSON/CSV telemetry, aerial images, or ZIP archives with validation."),
        ("3. Monitor and investigate alerts", "Inspect Overview, Alert Centre, and Security Analyst with linked evidence."),
    ]
    for col, (step_title, step_desc) in zip((s1, s2, s3), steps):
        col.markdown(
            f"""
            <div class="sg-card sg-card-info" style="padding:12px 16px;">
                <strong style="font-size:0.88rem; color:#F8FAFC;">{step_title}</strong>
                <div style="font-size:0.82rem; color:#94A3B8; margin-top:4px; line-height:1.4;">{step_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _classify_home_upload(ext: str) -> tuple[str, str]:
    """Return (pipeline_route, display_type) for an uploaded file extension."""
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return "video", "Video Evidence (MP4)"
    if ext in {".json", ".csv"}:
        return "dataset", f"Telemetry ({ext.upper().lstrip('.')})"
    if ext == ".zip":
        return "dataset", "Archive (ZIP)"
    if ext in ALLOWED_UPLOAD_EXTENSIONS:
        return "dataset", f"Drone Image ({ext.upper().lstrip('.')})"
    return "unsupported", f"Unsupported ({ext or 'none'})"


def _render_home_upload_section(
    db: SkyguardDatabase,
    mission_id: str | None,
    active_mission: dict[str, Any] | None,
) -> None:
    """Unified operator upload workflow on Home for telemetry, imagery, ZIPs, and MP4 videos."""
    st.subheader("Upload Mission Evidence")
    if not mission_id or not active_mission:
        render_empty_state(
            "Select or Create a Mission First",
            "Create a mission in Mission Datasets or select one in the sidebar before uploading evidence.",
        )
        return

    st.markdown(
        f"""
        <div class="sg-notice" style="margin-bottom:12px;">
            <strong>Target Mission:</strong> {html.escape(active_mission['name'])}<br/>
            <strong>Supported Formats:</strong>
            Telemetry (<code>.json</code>, <code>.csv</code>) &bull;
            Drone Imagery (<code>.jpg</code>, <code>.jpeg</code>, <code>.png</code>, <code>.bmp</code>, <code>.webp</code>) &bull;
            Archives (<code>.zip</code>) &bull;
            Video Evidence (<code>.mp4</code>)<br/>
            <strong>Limits:</strong> Up to <strong>{MAX_FILE_BYTES // (1024 * 1024)} MB</strong> per file
            (ZIP up to <strong>{MAX_ZIP_FILES} files</strong> / <strong>{MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MB</strong> uncompressed;
            MP4 up to <strong>{MAX_VIDEO_BYTES // (1024 * 1024)} MB</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Drag and drop telemetry, imagery, ZIP archives, or MP4 video evidence",
        type=["json", "csv", "jpg", "jpeg", "png", "bmp", "webp", "zip", "mp4"],
        accept_multiple_files=True,
        key=f"home_evidence_uploader_{mission_id}",
    )

    dataset_files: list[tuple[str, bytes]] = []
    video_files: list[tuple[str, bytes]] = []
    preview_rows: list[dict[str, str]] = []
    has_invalid = False

    if uploaded_files:
        for f in uploaded_files:
            ext = Path(f.name).suffix.lower()
            raw = f.getvalue()
            size_bytes = len(raw)
            route, type_label = _classify_home_upload(ext)
            limit = MAX_VIDEO_BYTES if route == "video" else MAX_FILE_BYTES
            if route == "unsupported":
                status_str = "Failed (Unsupported format)"
                has_invalid = True
            elif size_bytes == 0:
                status_str = "Failed (Empty file)"
                has_invalid = True
            elif size_bytes > limit:
                status_str = f"Failed (Exceeds {limit // (1024 * 1024)} MB limit)"
                has_invalid = True
            else:
                status_str = "Uploaded"
                if route == "video":
                    video_files.append((f.name, raw))
                else:
                    dataset_files.append((f.name, raw))

            preview_rows.append(
                {
                    "Filename": f.name,
                    "Classified Type": type_label,
                    "Size": _format_file_size(size_bytes),
                    "Status": status_str,
                }
            )
        st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    run_vision = st.checkbox(
        "Run BLIP + CLIP vision analysis on uploaded images and videos (CPU)",
        value=True,
        key=f"home_run_vision_{mission_id}",
    )

    if st.button(
        "Process & Save Mission Evidence",
        type="primary",
        key="home_process_evidence_btn",
        disabled=not uploaded_files or (not dataset_files and not video_files and has_invalid),
    ):
        file_statuses: list[dict[str, str]] = []
        summary_counts = {"frames": 0, "alerts": 0, "images": 0, "videos": 0, "video_frames": 0}
        progress = st.progress(0, text="Processing uploaded mission evidence...")

        # 1. Route dataset files (JSON, CSV, imagery, ZIP) through MissionImporter
        if dataset_files:
            importer = MissionImporter(db=db)
            try:
                res = importer.ingest_into_mission(
                    mission_id=mission_id,
                    uploaded_files=dataset_files,
                    is_synthetic=False,
                    run_vision=run_vision,
                )
                added = res["added"]
                summary_counts["frames"] += added["frames"]
                summary_counts["alerts"] += added["alerts"]
                summary_counts["images"] += added["vision_observations"]
                for fname, _ in dataset_files:
                    file_statuses.append({"Filename": fname, "Pipeline": "Mission Dataset Importer", "Status": "Completed", "Details": f"{added['frames']} obs, {added['vision_observations']} image(s)"})
            except MissionImportError as exc:
                for fname, _ in dataset_files:
                    file_statuses.append({"Filename": fname, "Pipeline": "Mission Dataset Importer", "Status": "Failed", "Details": str(exc)})
            except Exception as exc:
                for fname, _ in dataset_files:
                    file_statuses.append({"Filename": fname, "Pipeline": "Mission Dataset Importer", "Status": "Failed", "Details": str(exc)})

        progress.progress(45, text="Processing video evidence..." if video_files else "Finalising...")

        # 2. Route MP4 files through video_helper.py pipeline and persist
        if video_files:
            pipeline = _get_lazy_vision_pipeline(str(db.db_path)) if run_vision else None
            for idx, (vname, vbytes) in enumerate(video_files, start=1):
                if not run_vision or pipeline is None:
                    file_statuses.append({"Filename": vname, "Pipeline": "Video Evidence Pipeline", "Status": "Failed", "Details": "Enable BLIP + CLIP vision analysis to process MP4 video evidence."})
                    continue
                try:
                    vres = persist_video_analysis(
                        db=db,
                        mission_id=mission_id,
                        filename=vname,
                        video_bytes=vbytes,
                        pipeline=pipeline,
                    )
                    st.session_state.setdefault("uploaded_video_analysis", {})[mission_id] = vres
                    summary_counts["videos"] += 1
                    summary_counts["video_frames"] += vres["frame_count"]
                    file_statuses.append({"Filename": vname, "Pipeline": "Video Evidence Pipeline (1 FPS BLIP+CLIP)", "Status": "Completed", "Details": f"{vres['frame_count']} sampled frame(s) persisted"})
                except DuplicateVideoError as exc:
                    if exc.existing_record is not None:
                        st.session_state.setdefault("uploaded_video_analysis", {})[mission_id] = exc.existing_record
                    file_statuses.append({"Filename": vname, "Pipeline": "Video Evidence Pipeline", "Status": "Already Exists", "Details": "Duplicate detected (SHA-256). Existing persisted analysis is available in Vision Intelligence."})
                except VideoValidationError as exc:
                    file_statuses.append({"Filename": vname, "Pipeline": "Video Evidence Pipeline", "Status": "Failed", "Details": str(exc)})
                except Exception as exc:
                    file_statuses.append({"Filename": vname, "Pipeline": "Video Evidence Pipeline", "Status": "Failed", "Details": str(exc)})
                progress.progress(45 + int((idx / len(video_files)) * 55), text=f"Processed video {idx}/{len(video_files)}")

        progress.progress(100, text="Evidence processing finished.")
        st.session_state.setdefault("home_upload_results", {})[mission_id] = {
            "statuses": file_statuses,
            "summary": summary_counts,
        }
        st.rerun()

    # Show persisted processing summary for the active mission if available
    last_res = st.session_state.get("home_upload_results", {}).get(mission_id)
    if last_res:
        st.markdown("**Processing Summary**")
        st.dataframe(pd.DataFrame(last_res["statuses"]), use_container_width=True, hide_index=True)
        sc = last_res["summary"]
        st.caption(
            f"Added to '{active_mission['name']}': {sc['frames']} observation(s), "
            f"{sc['alerts']} alert(s), {sc['images']} image(s), "
            f"{sc['videos']} video(s) ({sc['video_frames']} sampled frame(s))."
        )
        if st.button("Open Vision Intelligence", key="home_open_vision_btn"):
            st.switch_page("pages/vision-intelligence.py")


def _format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _classify_upload_type(ext: str) -> str:
    if ext in {".json", ".csv"}:
        return f"Telemetry ({ext.upper().lstrip('.')})"
    if ext == ".zip":
        return "Archive (ZIP)"
    if ext in ALLOWED_UPLOAD_EXTENSIONS:
        return f"Drone Image ({ext.upper().lstrip('.')})"
    return f"Unsupported ({ext or 'none'})"


def render_mission_datasets_page(
    db: SkyguardDatabase,
    mission_id: str | None = None,
) -> None:
    """Structured Mission Management & Dataset Import workflow."""
    render_page_header(
        "Mission Datasets",
        "Create isolated drone security missions from JSON/CSV telemetry, aerial imagery, or ZIP archives.",
    )

    # 1. Mission Information
    st.subheader("1. Mission Information")
    c1, c2 = st.columns([1.2, 1.0])
    mission_name = c1.text_input(
        "Mission Name *",
        placeholder="e.g., North Warehouse Morning Sweep",
        key="upload_mission_name",
    )
    mission_location = c2.text_input(
        "Property / Location *",
        placeholder="e.g., North Perimeter Gate",
        key="upload_mission_location",
    )
    mission_desc = st.text_area(
        "Mission Description (optional)",
        placeholder="Brief description of patrol area, timeframe, or evaluation purpose...",
        key="upload_mission_desc",
        height=80,
    )
    is_synthetic = st.checkbox(
        "Mark observations as synthetic/simulated",
        value=False,
        key="upload_is_synthetic",
        help="Keeps synthetic evaluation datasets explicitly labelled across dashboards and analyst responses.",
    )

    if st.button("Create New Mission", type="primary", key="create_mission_only_btn"):
        try:
            created = db.create_operator_mission(
                name=mission_name,
                location=mission_location,
                description=mission_desc,
                is_synthetic=is_synthetic,
            )
            st.session_state["pending_mission_id"] = created["mission_id"]
            st.switch_page("pages/overview.py")
        except ValueError as exc:
            st.error(str(exc))

    st.caption(
        "Create a mission above right away to upload videos in Vision Intelligence, "
        "or attach telemetry/imagery files below to create and ingest a dataset in one step."
    )

    # 2. Dataset Upload
    st.subheader("2. Dataset Upload")
    st.markdown(
        f"""
        <div class="sg-notice" style="margin-bottom:12px;">
            <strong>Supported Formats:</strong> Telemetry (<code>.json</code>, <code>.csv</code>),
            Drone Imagery (<code>.jpg</code>, <code>.jpeg</code>, <code>.png</code>, <code>.bmp</code>, <code>.webp</code>),
            and Archives (<code>.zip</code>).<br/>
            <strong>Limits:</strong> Up to <strong>{MAX_FILE_BYTES // (1024 * 1024)} MB</strong> per file;
            ZIP archives up to <strong>{MAX_ZIP_FILES} files</strong> and
            <strong>{MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MB</strong> uncompressed.
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        "Drag and drop telemetry, imagery, or ZIP archive files",
        type=["json", "csv", "jpg", "jpeg", "png", "bmp", "webp", "zip"],
        accept_multiple_files=True,
        key="upload_mission_files",
    )

    # 3. Validation
    st.subheader("3. Validation")
    validation_errors: list[str] = []
    has_images_or_zip = False
    if not uploaded_files:
        render_empty_state(
            "Awaiting Dataset Files",
            "Files must be selected in Step 2 before pre-flight validation can begin.",
        )
    else:
        file_rows: list[dict[str, str]] = []
        for f in uploaded_files:
            ext = Path(f.name).suffix.lower()
            size_bytes = len(f.getvalue())
            if ext not in ALLOWED_UPLOAD_EXTENSIONS:
                status_str = "Unsupported format"
                validation_errors.append(f"'{f.name}' has unsupported extension '{ext or 'none'}'.")
            elif size_bytes == 0:
                status_str = "Empty file"
                validation_errors.append(f"'{f.name}' is empty (0 bytes).")
            elif size_bytes > MAX_FILE_BYTES:
                status_str = "Exceeds 50 MB limit"
                validation_errors.append(
                    f"'{f.name}' ({_format_file_size(size_bytes)}) exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
                )
            else:
                status_str = "Valid"
            if ext in ALLOWED_UPLOAD_EXTENSIONS - {".json", ".csv"}:
                has_images_or_zip = True
            file_rows.append(
                {
                    "Filename": f.name,
                    "Detected Type": _classify_upload_type(ext),
                    "Size": _format_file_size(size_bytes),
                    "Validation": status_str,
                }
            )
        st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

        if validation_errors:
            render_error_state("Pre-Flight Validation Issues", " ".join(validation_errors))
        else:
            st.success(f"{len(file_rows)} file(s) passed pre-flight format and size checks.")

    # 4. Processing
    st.subheader("4. Processing")
    st.markdown(
        """
        <div class="sg-card" style="padding:12px 16px; margin-bottom:10px;">
            <div style="font-size:0.84rem; font-weight:600; color:#F8FAFC; margin-bottom:4px;">
                Processing Pipeline Stages
            </div>
            <div style="font-size:0.82rem; color:#94A3B8; line-height:1.5;">
                1. <strong>Upload validation</strong> &rarr;
                2. <strong>Telemetry processing</strong> &rarr;
                3. <strong>Image analysis</strong> (when enabled) &rarr;
                4. <strong>Database persistence</strong> &rarr;
                5. <strong>Mission finalisation</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    run_vision = st.checkbox(
        "Run BLIP + CLIP vision analysis on uploaded images (CPU)",
        value=True,
        key="upload_run_vision",
        help="CPU inference analyses each image sequentially and may take longer for large batches.",
    )
    if run_vision and has_images_or_zip:
        st.caption("BLIP captioning and CLIP similarity ranking run on CPU; duration scales with image count.")

    submitted = st.button(
        "Create & Process Mission",
        type="primary",
        key="create_process_mission_btn",
        disabled=bool(validation_errors),
    )

    # 5. Import Results
    if submitted:
        st.subheader("5. Import Results")
        existing_names = {m["name"].strip().lower() for m in db.list_missions()}
        if not mission_name or not mission_name.strip():
            st.error("Please enter a Mission Name before importing.")
        elif not mission_location or not mission_location.strip():
            st.error("Please enter a Property / Location before importing.")
        elif mission_name.strip().lower() in existing_names:
            st.error(f"A mission named '{mission_name.strip()}' already exists. Please choose a unique name.")
        elif not uploaded_files:
            st.error("Please upload at least one JSON, CSV, image, or ZIP file.")
        else:
            file_tuples = [(f.name, f.getvalue()) for f in uploaded_files]
            progress_bar = st.progress(0, text="Stage 1/5: Upload validation...")
            with st.status("Processing mission dataset...", expanded=True) as status_box:
                st.write("Stage 1/5: Upload validation — checking archive safety and schemas...")
                progress_bar.progress(20, text="Stage 2/5: Telemetry processing...")
                st.write("Stage 2/5: Telemetry processing — correlating frames, events, entities, and alerts...")

                def _on_progress(current: int, total: int, filename: str) -> None:
                    pct = 35 + int((current / max(total, 1)) * 40)
                    progress_bar.progress(
                        pct,
                        text=f"Stage 3/5: Image analysis ({current}/{total}) — {filename}",
                    )

                if run_vision:
                    st.write("Stage 3/5: Image analysis — running BLIP & CLIP on CPU...")
                else:
                    st.write("Stage 3/5: Image analysis — skipped (vision analysis disabled).")

                try:
                    importer = MissionImporter(db=db)
                    result = importer.import_mission(
                        name=mission_name.strip(),
                        uploaded_files=file_tuples,
                        description=mission_desc.strip(),
                        is_synthetic=is_synthetic,
                        run_vision=run_vision,
                        on_progress=_on_progress,
                        location=mission_location.strip(),
                    )
                    progress_bar.progress(90, text="Stage 4/5: Database persistence & Stage 5/5: Mission finalisation...")
                    st.write("Stage 4/5: Database persistence — committed isolated mission records.")
                    st.write("Stage 5/5: Mission finalisation — verified staged assets and marked mission Ready.")
                    progress_bar.progress(100, text="Mission import complete.")
                    status_box.update(label="Mission import complete", state="complete", expanded=False)
                    st.session_state["last_imported_mission_id"] = result["mission_id"]
                    st.session_state["pending_mission_id"] = result["mission_id"]
                    st.switch_page("pages/overview.py")
                except MissionImportError as exc:
                    progress_bar.empty()
                    status_box.update(label="Mission import failed", state="error", expanded=True)
                    render_error_state("Mission Import Failed", str(exc))
                except Exception as exc:
                    progress_bar.empty()
                    status_box.update(label="Mission import failed", state="error", expanded=True)
                    render_error_state("Unexpected Import Error", str(exc))

    last_mid = st.session_state.get("last_imported_mission_id")
    if last_mid:
        if st.button("Open Newly Imported Mission", key="open_last_imported_btn"):
            st.session_state["pending_mission_id"] = last_mid
            st.switch_page("pages/overview.py")

    st.divider()
    st.subheader("Stored Missions")
    try:
        missions = db.list_missions()
    except Exception as exc:
        st.error(f"Unable to load stored missions: {exc}")
        return

    if not missions:
        render_empty_state("No Missions Available", "Upload a dataset above to create your first mission.")
        return

    for m in missions:
        status = m.get("status", "ready")
        tone = "green" if status == "ready" else ("amber" if status == "processing" else "red")
        card_cls = "sg-card-healthy" if status == "ready" else ("sg-card-warning" if status == "processing" else "sg-card-threat")
        is_active = m["mission_id"] == mission_id
        active_badge = badge_html("Active", "blue") if is_active else ""
        dataset_type = "Synthetic" if m.get("is_synthetic") else "Operator"
        loc_txt = (m.get("location") or "").strip()
        loc_html = f'<div style="font-size:0.80rem; color:#60A5FA; margin-top:4px;">Location: {html.escape(loc_txt)}</div>' if loc_txt else ""

        st.markdown(
            f"""
            <div class="sg-card {card_cls}">
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">
                    <div>
                        {active_badge}
                        {badge_html(status.upper(), tone)}
                        {badge_html(dataset_type, "blue")}
                        <strong>{html.escape(m['name'])}</strong>
                    </div>
                    <div style="font-size:0.80rem; color:#94A3B8;">Created: {format_timestamp(m.get('created_at'))}</div>
                </div>
                {loc_html}
                <div style="font-size:0.86rem; color:#CBD5E1; margin-top:6px;">{html.escape(m['description'])}</div>
                <div style="font-size:0.81rem; color:#94A3B8; margin-top:6px;">
                    Observations: <strong>{m.get('frame_count', 0)}</strong> &bull;
                    Alerts: <strong>{m.get('alert_count', 0)}</strong> &bull;
                    Analysed Images: <strong>{m.get('vision_count', 0)}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_open, c_tech = st.columns([1, 3])
        if c_open.button("Open Mission", key=f"open_msn_{m['mission_id']}"):
            st.session_state["pending_mission_id"] = m["mission_id"]
            st.switch_page("pages/overview.py")
        with c_tech:
            render_technical_details(
                f"Technical Details — {m['name']}",
                {
                    "Mission ID": m["mission_id"],
                    "Source Type": m.get("source_type"),
                    "Status": status,
                    "Dataset Type": dataset_type,
                },
            )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
