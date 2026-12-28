"""Phase 10 tests: dynamic MP4 video validation, 1 FPS frame extraction, cleanup, and analyst integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from agents.security_analyst_agent import SecurityAnalystAgent
from config.settings import DEFAULT_MISSION_ID
from database.db import SkyguardDatabase
from vision.video_helper import (
    VideoValidationError,
    analyze_video_frames,
    extract_frames_at_1fps,
    validate_and_inspect_video,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_mp4(path: Path, width: int = 320, height: int = 240, fps: int = 10, seconds: int = 2) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened()
    for i in range(fps * seconds):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Distinct BGR colors per second so extracted frames differ
        if i < fps:
            frame[:, :] = (200, 80, 30)  # blueish
        else:
            frame[:, :] = (40, 180, 60)  # greenish
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_validate_extract_and_cleanup_temp_files(tmp_path: Path) -> None:
    mp4_path = tmp_path / "dynamic_test.mp4"
    mp4_bytes = _make_sample_mp4(mp4_path, width=320, height=240, fps=10, seconds=2)

    meta = validate_and_inspect_video("dynamic_test.mp4", mp4_bytes)
    assert meta["filename"] == "dynamic_test.mp4"
    assert meta["resolution"] == "320x240"
    assert meta["fps"] == pytest.approx(10.0)
    assert meta["duration_sec"] == pytest.approx(2.0, abs=0.2)

    frames = extract_frames_at_1fps(mp4_bytes, max_frames=10)
    assert len(frames) == 2
    assert frames[0]["timestamp_label"] == "00:00"
    assert frames[1]["timestamp_label"] == "00:01"
    assert frames[0]["image"].size == (320, 240)
    assert len(frames[0]["thumbnail_bytes"]) > 0


def test_invalid_and_corrupted_video_rejected() -> None:
    with pytest.raises(VideoValidationError, match="Unsupported video format"):
        validate_and_inspect_video("notes.txt", b"hello")

    with pytest.raises(VideoValidationError, match="empty"):
        validate_and_inspect_video("empty.mp4", b"")

    with pytest.raises(VideoValidationError):
        validate_and_inspect_video("corrupt.mp4", b"not-a-real-mp4-stream-12345")


def test_analyze_video_frames_and_security_analyst_integration(tmp_path: Path) -> None:
    mp4_bytes = _make_sample_mp4(tmp_path / "gate_clip.mp4", fps=5, seconds=2)
    frames = extract_frames_at_1fps(mp4_bytes, max_frames=10)

    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.side_effect = [
        {"caption": "a blue pickup truck near an entrance gate", "model_name": "blip-mock"},
        {"caption": "a person standing near a building entrance", "model_name": "blip-mock"},
    ]
    mock_pipeline.clip_analyzer.rank_descriptions.side_effect = [
        {
            "top_match": "aerial view of a truck or delivery vehicle",
            "ranked_candidates": [
                {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 28.4}
            ],
            "model_name": "clip-mock",
        },
        {
            "top_match": "aerial view of pedestrians walking near buildings",
            "ranked_candidates": [
                {"rank": 1, "description": "aerial view of pedestrians walking near buildings", "similarity_score": 27.1}
            ],
            "model_name": "clip-mock",
        },
    ]

    result = analyze_video_frames(frames, pipeline=mock_pipeline, filename="gate_clip.mp4")
    assert result["filename"] == "gate_clip.mp4"
    assert result["frame_count"] == 2
    assert "gate_clip.mp4" in result["summary"]
    assert result["frames"][0]["caption"] == "a blue pickup truck near an entrance gate"
    assert result["frames"][1]["timestamp_label"] == "00:01"

    db = SkyguardDatabase(db_path=tmp_path / "analyst_vid.db")
    agent = SecurityAnalystAgent(db=db, mission_id=DEFAULT_MISSION_ID)

    ans_visible = agent.ask("What is visible in this video?", video_evidence=result)
    assert "gate_clip.mp4" in ans_visible["direct_answer"]
    assert "cannot establish continuous movement" in ans_visible["why_it_matters"].lower()

    ans_vehicle = agent.ask("Describe the vehicle activity in the video.", video_evidence=result)
    assert "blue pickup truck" in " ".join(ans_vehicle["relevant_observations"]).lower()


def test_vision_intelligence_ui_empty_video_upload_state(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "ui_vid.db"
    SkyguardDatabase(db_path=db_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert any(s.value == "Upload Video Evidence" for s in at.subheader)
    assert any("No Video Uploaded" in m.value for m in at.main.markdown)


def test_video_context_routing_followups_mission_isolation_and_clear(tmp_path: Path) -> None:
    from engine.event_processor import EventProcessor
    from engine.entity_tracker import EntityTracker
    from engine.alert_engine import AlertEngine

    db = SkyguardDatabase(db_path=tmp_path / "routing.db")
    db.create_mission("msn-other", "Other Mission", "Isolated mission", "uploaded_csv", status="ready")
    frames = [
        {
            "frame_id": "FRM-1",
            "timestamp": "2026-12-27T08:00:00+00:00",
            "drone_id": "DRONE-1",
            "zone": "Main Gate",
            "raw_description": "White sedan at Main Gate.",
            "detected_objects": [
                {"object_id": "OBJ-1", "category": "vehicle", "label": "white_sedan", "tracking_hint": "VEH-W1"}
            ],
            "activity": "vehicle_passing",
            "is_synthetic": True,
        }
    ]
    telemetry = [
        {
            "telemetry_id": "TEL-1",
            "frame_id": "FRM-1",
            "timestamp": "2026-12-27T08:00:00+00:00",
            "drone_id": "DRONE-1",
            "zone": "Main Gate",
            "altitude_m": 45.0,
            "battery_pct": 85.0,
            "speed_mps": 4.0,
            "flight_mode": "patrol",
            "latitude": 12.97,
            "longitude": 77.59,
            "signal_strength_dbm": -65,
            "is_synthetic": True,
        }
    ]
    processed = EventProcessor().process_observations(frames, telemetry)
    events, entities = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine().evaluate(events, entities)
    db.upsert_frames(frames, mission_id=DEFAULT_MISSION_ID)
    db.upsert_telemetry(telemetry, mission_id=DEFAULT_MISSION_ID)
    db.upsert_tracked_entities(entities, mission_id=DEFAULT_MISSION_ID)
    db.upsert_events(events, mission_id=DEFAULT_MISSION_ID)
    db.upsert_alerts(alerts, mission_id=DEFAULT_MISSION_ID)

    mp4_bytes = _make_sample_mp4(tmp_path / "Blue-pickup.mp4", fps=5, seconds=2)
    extracted = extract_frames_at_1fps(mp4_bytes, max_frames=10)
    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.side_effect = [
        {"caption": "a blue pickup truck parked on asphalt", "model_name": "blip-mock"},
        {"caption": "a blue pickup truck near a barrier", "model_name": "blip-mock"},
    ]
    mock_pipeline.clip_analyzer.rank_descriptions.side_effect = [
        {
            "top_match": "aerial view of a truck or delivery vehicle",
            "ranked_candidates": [{"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.1}],
            "model_name": "clip-mock",
        },
        {
            "top_match": "aerial view of a truck or delivery vehicle",
            "ranked_candidates": [{"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 28.7}],
            "model_name": "clip-mock",
        },
    ]
    video_evidence = analyze_video_frames(extracted, pipeline=mock_pipeline, filename="Blue-pickup.mp4")

    agent = SecurityAnalystAgent(db=db, mission_id=DEFAULT_MISSION_ID)

    # 1. Ask what is visible in the uploaded Blue-pickup video
    r1 = agent.ask("What is visible in the uploaded Blue-pickup video?", video_evidence=video_evidence)
    assert "Blue-pickup.mp4" in r1["direct_answer"]
    assert r1["supporting_event_ids"] == []
    assert agent.memory.last_evidence_source == "video"

    # 2. Ask which timestamps show the vehicle
    r2 = agent.ask("Which timestamps show the vehicle?", video_evidence=video_evidence)
    assert "00:00" in r2["direct_answer"] and "00:01" in r2["direct_answer"]
    assert r2["supporting_event_ids"] == []

    # 3. Follow up with "Did it enter the facility?" and "Can you confirm whether the vehicle entered the facility?"
    for q_followup in (
        "Did it enter the facility?",
        "Can you confirm whether the vehicle entered the facility?",
    ):
        rf = agent.ask(q_followup, video_evidence=video_evidence)
        assert "cannot confirm" in rf["direct_answer"].lower()
        assert "Blue-pickup.mp4" in rf["direct_answer"]
        assert rf["supporting_event_ids"] == []
        assert "white_sedan" not in rf["direct_answer"].lower()

    # 4. Separate mission-wide question still uses SQLite database records
    r_db = agent.ask("What activity was observed near the Main Gate across the entire mission?", video_evidence=video_evidence)
    assert len(r_db["supporting_event_ids"]) == 1
    assert agent.memory.last_evidence_source == "database"

    # 5. Clearing video context prevents stale video evidence from being reused
    agent.reset_memory()
    assert agent.memory.last_evidence_source is None
    r_after_clear = agent.ask("Can you confirm whether the vehicle entered the facility?", video_evidence=None)
    assert "Blue-pickup.mp4" not in r_after_clear["direct_answer"]

    # 6. Switching missions resets memory and does not leak video context
    agent.ask("What is visible in this video?", video_evidence=video_evidence)
    assert agent.memory.last_evidence_source == "video"
    agent.set_mission("msn-other")
    assert agent.memory.last_evidence_source is None
    assert agent.memory.last_video_filename is None


def test_home_unified_upload_persistence_and_mission_isolation(tmp_path: Path, monkeypatch) -> None:
    import io
    from PIL import Image
    from engine.mission_importer import MissionImportError, MissionImporter
    from vision.video_helper import load_mission_video_evidence, persist_video_analysis

    db_path = tmp_path / "home_unified.db"
    db = SkyguardDatabase(db_path=db_path)

    # 1. Create two isolated missions
    m1 = db.create_operator_mission("North Gate Sweep", "North Gate", "Morning check")
    m2 = db.create_operator_mission("South Dock Sweep", "South Dock", "Evening check")
    mid1 = m1["mission_id"]
    mid2 = m2["mission_id"]

    # 2. Ingest CSV + JPEG image into m1 via MissionImporter.ingest_into_mission
    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a blue pickup truck near North Gate",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.0}
        ],
        "model_name": "clip-mock",
    }
    mock_pipeline.analyze_image.return_value = {
        "vision_id": "VIS-OBS-1",
        "image_id": "VIS-0001",
        "image_path": "unused.jpg",
        "caption": "aerial view of North Gate",
        "clip_candidates": [{"rank": 1, "description": "aerial view of a gate", "similarity_score": 28.0}],
        "top_matching_description": "aerial view of a gate",
        "model_name": "blip+clip",
        "analysis_timestamp": "2026-12-28T10:00:00+00:00",
        "is_synthetic": False,
    }

    img_buf = io.BytesIO()
    Image.new("RGB", (160, 120), color=(30, 70, 110)).save(img_buf, format="JPEG")
    csv_bytes = (
        "timestamp,zone,drone_id,description,object_category,object_label\n"
        "2026-12-28T10:00:00+00:00,North Gate,DRONE-1,Blue truck parked,vehicle,blue_truck\n"
    ).encode("utf-8")

    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions", vision_pipeline=mock_pipeline)
    ingest_res = importer.ingest_into_mission(
        mission_id=mid1,
        uploaded_files=[("north.csv", csv_bytes), ("north.jpg", img_buf.getvalue())],
        is_synthetic=False,
        run_vision=True,
    )
    assert ingest_res["added"]["frames"] == 1
    assert ingest_res["added"]["vision_observations"] == 1

    # Duplicate image rejected in same mission
    with pytest.raises(MissionImportError, match="Duplicate image"):
        importer.ingest_into_mission(
            mission_id=mid1,
            uploaded_files=[("north.jpg", img_buf.getvalue())],
            is_synthetic=False,
            run_vision=True,
        )

    # 3. Persist MP4 video analysis into m1 via video_helper.persist_video_analysis
    mp4_bytes = _make_sample_mp4(tmp_path / "north_gate.mp4", fps=5, seconds=2)
    vres = persist_video_analysis(
        db=db,
        mission_id=mid1,
        filename="north_gate.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )
    assert vres["filename"] == "north_gate.mp4"
    assert vres["frame_count"] == 2
    assert Path(vres["video_path"]).exists()

    # Duplicate MP4 rejected in same mission
    with pytest.raises(VideoValidationError, match="Duplicate video"):
        persist_video_analysis(
            db=db,
            mission_id=mid1,
            filename="north_gate.mp4",
            video_bytes=mp4_bytes,
            pipeline=mock_pipeline,
            missions_dir=tmp_path / "missions",
        )

    # 4. Restart Streamlit (fresh AppTest) -> Home shows Upload Mission Evidence,
    #    Vision Intelligence hydrates persisted video for m1, and m2 remains isolated!
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert any(s.value == "Upload Mission Evidence" for s in at.subheader)

    at.sidebar.selectbox(key="mission_selector_box").select(mid1).run(timeout=15)
    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert any("north_gate.mp4" in m.value for m in at.main.markdown)
    assert not any("session-scoped" in c.value.lower() for c in at.caption)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Images Analysed"] == "1"
    assert metrics["Uploaded Videos"] == "1"
    assert metrics["Analysed Video Frames"] == "2"
    assert metrics["Latest Analysis Status"] == "Complete"

    # Security Analyst sees persisted video evidence after restart
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at.exception
    assert any("north_gate.mp4" in c.value for c in at.caption)

    # Switch to m2 -> no video evidence or frames from m1
    assert load_mission_video_evidence(db, mid2) == []
    at.sidebar.selectbox(key="mission_selector_box").select(mid2).run(timeout=15)
    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert not any("north_gate.mp4" in m.value for m in at.main.markdown)
    m2_metrics = {m.label: m.value for m in at.metric}
    assert m2_metrics["Images Analysed"] == "0"
    assert m2_metrics["Uploaded Videos"] == "0"
    assert m2_metrics["Analysed Video Frames"] == "0"


def test_security_analyst_terminology_and_evidence_counts(tmp_path: Path, monkeypatch) -> None:
    from engine.mission_importer import MissionImporter
    from vision.video_helper import persist_video_analysis

    db_path = tmp_path / "analyst_counts.db"
    db = SkyguardDatabase(db_path=db_path)

    m_vid = db.create_operator_mission("Video Only Mission", "Main Gate")
    m_tel = db.create_operator_mission("Telemetry Only Mission", "North Perimeter")
    m_both = db.create_operator_mission("Hybrid Mission", "Warehouse Bay")

    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a blue pickup truck near the gate",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.0}
        ],
        "model_name": "clip-mock",
    }

    mp4_bytes = _make_sample_mp4(tmp_path / "Blue-pickup.mp4", fps=5, seconds=2)
    persist_video_analysis(
        db=db,
        mission_id=m_vid["mission_id"],
        filename="Blue-pickup.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )
    persist_video_analysis(
        db=db,
        mission_id=m_both["mission_id"],
        filename="Blue-pickup.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )

    csv_bytes = (
        "timestamp,zone,drone_id,description,object_category,object_label\n"
        "2026-12-28T10:00:00+00:00,North Perimeter,DRONE-1,Patrol SUV passing,vehicle,patrol_suv\n"
    ).encode("utf-8")
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")
    importer.ingest_into_mission(m_tel["mission_id"], [("tel.csv", csv_bytes)], run_vision=False)
    importer.ingest_into_mission(m_both["mission_id"], [("tel.csv", csv_bytes)], run_vision=False)

    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    # 1. Video-only mission after fresh Streamlit start
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.sidebar.selectbox(key="mission_selector_box").select(m_vid["mission_id"]).run(timeout=15)
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at.exception
    assert any(
        "Mission Observations (telemetry-correlated): 0" in c.value
        and "Video Observations: 2 frame(s) (1 video)" in c.value
        for c in at.caption
    )

    at.text_input(key="analyst_chat_input").set_value("What is visible in this video?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    md_text = "\n".join(m.value for m in at.main.markdown)
    assert "2 Video Observation(s)" in md_text
    assert "0 Mission Observation(s)" in md_text
    assert "2 analysed video frame(s) used from" in md_text
    assert "Blue-pickup.mp4" in md_text
    assert "00:00" in md_text and "00:01" in md_text
    assert "supporting observation(s) retrieved from stored mission records" not in md_text

    # 2. Telemetry-only mission
    at.sidebar.selectbox(key="mission_selector_box").select(m_tel["mission_id"]).run(timeout=15)
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert any(
        "Mission Observations (telemetry-correlated): 1" in c.value
        and "Video Observations: 0 frame(s) (0 video)" in c.value
        for c in at.caption
    )
    at.text_input(key="analyst_chat_input").set_value("What vehicles appeared today?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    md_tel = "\n".join(m.value for m in at.main.markdown)
    assert "1 Mission Observation(s)" in md_tel
    assert "1 telemetry-correlated mission observation(s) retrieved from stored mission records." in md_tel

    # 3. Mission with both sources displays both counts separately
    at.sidebar.selectbox(key="mission_selector_box").select(m_both["mission_id"]).run(timeout=15)
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert any(
        "Mission Observations (telemetry-correlated): 1" in c.value
        and "Video Observations: 2 frame(s) (1 video)" in c.value
        for c in at.caption
    )


def test_system_wide_persistence_restoration_and_missing_asset_handling(tmp_path: Path, monkeypatch) -> None:
    from engine.mission_importer import MissionImporter
    from vision.video_helper import DuplicateVideoError, load_mission_video_evidence, persist_video_analysis

    db_path = tmp_path / "full_persist.db"
    db = SkyguardDatabase(db_path=db_path)

    m1 = db.create_operator_mission("Alpha Site", "North Gate")
    m2 = db.create_operator_mission("Beta Site", "South Gate")
    mid1 = m1["mission_id"]
    mid2 = m2["mission_id"]

    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a blue pickup truck near Alpha Gate",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.0}
        ],
        "model_name": "clip-mock",
    }

    mp4_bytes = _make_sample_mp4(tmp_path / "Alpha-clip.mp4", fps=5, seconds=2)
    vres = persist_video_analysis(
        db=db,
        mission_id=mid1,
        filename="Alpha-clip.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )

    # Duplicate upload raises DuplicateVideoError carrying existing_record
    with pytest.raises(DuplicateVideoError) as exc_info:
        persist_video_analysis(
            db=db,
            mission_id=mid1,
            filename="Alpha-clip.mp4",
            video_bytes=mp4_bytes,
            pipeline=mock_pipeline,
            missions_dir=tmp_path / "missions",
        )
    assert exc_info.value.existing_record is not None
    assert exc_info.value.existing_record["video_id"] == vres["video_id"]

    # Telemetry persisted into mid1
    csv_bytes = (
        "timestamp,zone,drone_id,description,object_category,object_label\n"
        "2026-12-28T11:00:00+00:00,North Gate,DRONE-A,Routine patrol,vehicle,patrol_suv\n"
    ).encode("utf-8")
    MissionImporter(db=db, missions_dir=tmp_path / "missions").ingest_into_mission(
        mid1, [("alpha.csv", csv_bytes)], run_vision=False
    )

    # Select mid1 in Streamlit, then simulate a full Streamlit restart (new AppTest)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at1 = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at1.sidebar.selectbox(key="mission_selector_box").select(mid1).run(timeout=15)
    assert db.get_app_state("last_active_mission_id") == mid1

    # Fresh Streamlit instance restores last_active_mission_id automatically
    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at2.exception
    assert at2.session_state["active_mission_id"] == mid1

    # Navigate Overview -> Vision Intelligence -> Security Analyst without re-upload
    at2.switch_page("pages/overview.py").run(timeout=15)
    assert not at2.exception

    # Simulate missing thumbnail on disk -> Vision Intelligence handles gracefully
    thumb_to_remove = Path(vres["video_path"]).parent / "frames" / "frame_0001.jpg"
    if thumb_to_remove.exists():
        thumb_to_remove.unlink()
    at2.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at2.exception
    assert any("Alpha-clip.mp4" in m.value for m in at2.main.markdown)

    # Security Analyst answers video question from persisted evidence after restart
    at2.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at2.exception
    at2.text_input(key="analyst_chat_input").set_value("What is visible in this video?")
    at2.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at2.exception
    assert "Alpha-clip.mp4" in at2.session_state["chat_history"][-1]["response"]["direct_answer"]

    # Switch to mid2 -> isolated
    at2.sidebar.selectbox(key="mission_selector_box").select(mid2).run(timeout=15)
    assert load_mission_video_evidence(db, mid2) == []
    at2.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at2.exception
    assert not any("Alpha-clip.mp4" in m.value for m in at2.main.markdown)


def test_exact_filename_video_routing_and_regression_cases(tmp_path: Path, monkeypatch) -> None:
    from engine.mission_importer import MissionImporter
    from vision.video_helper import load_mission_video_evidence, persist_video_analysis

    db_path = tmp_path / "filename_routing.db"
    db = SkyguardDatabase(db_path=db_path)

    m1 = db.create_operator_mission("Site One", "Main Gate")
    m2 = db.create_operator_mission("Site Two", "East Fence")
    mid1 = m1["mission_id"]
    mid2 = m2["mission_id"]

    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a blue pickup truck parked on asphalt",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.0}
        ],
        "model_name": "clip-mock",
    }

    mp4_10s = _make_sample_mp4(tmp_path / "Blue-pickup.mp4", fps=2, seconds=10)
    persist_video_analysis(
        db=db,
        mission_id=mid1,
        filename="Blue-pickup.mp4",
        video_bytes=mp4_10s,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )

    # 1. Exact filename question after fresh Streamlit start (no prior chat context)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.sidebar.selectbox(key="mission_selector_box").select(mid1).run(timeout=15)
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at.exception

    at.text_input(key="analyst_chat_input").set_value("What is visible in Blue-pickup.mp4?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    md_text = "\n".join(m.value for m in at.main.markdown)
    assert "10 Video Observation(s)" in md_text
    assert "0 Mission Observation(s)" in md_text
    assert "Blue-pickup.mp4" in md_text
    assert "00:00" in md_text and "00:09" in md_text

    # 2. Follow-up on the same video
    at.text_input(key="analyst_chat_input").set_value("Did it enter the facility?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert "cannot confirm" in at.session_state["chat_history"][-1]["response"]["direct_answer"].lower()

    # 3. Direct agent checks: case-insensitive filename, single-video no-filename, missing video
    persisted = load_mission_video_evidence(db, mid1)
    agent = SecurityAnalystAgent(db=db, mission_id=mid1)

    r_case = agent.ask("What is visible in blue-pickup.MP4?", video_evidence=persisted)
    assert r_case["video_filename"] == "Blue-pickup.mp4"
    assert r_case["video_frame_count"] == 10

    r_nofname = agent.ask("What is visible?", video_evidence=persisted)
    assert r_nofname["video_filename"] == "Blue-pickup.mp4"
    assert r_nofname["video_frame_count"] == 10

    r_missing = agent.ask("What is visible in missing-clip.mp4?", video_evidence=persisted)
    assert "No persisted video named 'missing-clip.mp4'" in r_missing["direct_answer"]

    # 4. Multiple videos + ambiguous question + explicit mission-wide question
    mock_pipeline2 = MagicMock()
    mock_pipeline2.blip_captioner.generate_caption.return_value = {
        "caption": "a person walking near a fence",
        "model_name": "blip-mock",
    }
    mock_pipeline2.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of pedestrians walking near buildings",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of pedestrians walking near buildings", "similarity_score": 28.0}
        ],
        "model_name": "clip-mock",
    }
    mp4_other = _make_sample_mp4(tmp_path / "Man-loitering.mp4", fps=5, seconds=2)
    persist_video_analysis(
        db=db,
        mission_id=mid1,
        filename="Man-loitering.mp4",
        video_bytes=mp4_other,
        pipeline=mock_pipeline2,
        missions_dir=tmp_path / "missions",
    )
    persisted_multi = load_mission_video_evidence(db, mid1)
    agent_fresh = SecurityAnalystAgent(db=db, mission_id=mid1)

    r_ambig = agent_fresh.ask("What is visible in the video?", video_evidence=persisted_multi)
    assert "Multiple uploaded videos exist" in r_ambig["direct_answer"]
    assert "Blue-pickup.mp4" in r_ambig["direct_answer"] and "Man-loitering.mp4" in r_ambig["direct_answer"]

    r_named = agent_fresh.ask("What is visible in man-loitering.mp4?", video_evidence=persisted_multi)
    assert r_named["video_filename"] == "Man-loitering.mp4"
    assert "a person walking near a fence" in " ".join(r_named["relevant_observations"])

    # 5. Explicit mission-wide question routes to SQLite telemetry/events
    csv_bytes = (
        "timestamp,zone,drone_id,description,object_category,object_label\n"
        "2026-12-28T12:00:00+00:00,Main Gate,DRONE-1,Patrol SUV at Main Gate,vehicle,patrol_suv\n"
    ).encode("utf-8")
    MissionImporter(db=db, missions_dir=tmp_path / "missions").ingest_into_mission(
        mid1, [("gate.csv", csv_bytes)], run_vision=False
    )
    r_db = agent_fresh.ask("What activity was observed near the Main Gate across the entire mission?", video_evidence=persisted_multi)
    assert len(r_db["supporting_event_ids"]) == 1

    # 6. Mission isolation: mid2 has no video evidence
    agent_m2 = SecurityAnalystAgent(db=db, mission_id=mid2)
    r_m2 = agent_m2.ask("What is visible in Blue-pickup.mp4?", video_evidence=load_mission_video_evidence(db, mid2))
    assert "No persisted video named 'Blue-pickup.mp4'" in r_m2["direct_answer"]
