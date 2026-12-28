"""Phase 2D UI tests: Landing page, Mission Datasets, Map, Gallery, Filters, and Isolation."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import AlertConfig, DEFAULT_MISSION_ID
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor
from engine.mission_importer import MissionImporter


def _seed_ui_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "m6_ui_2d.db"
    db = SkyguardDatabase(db_path=db_path)

    processed = EventProcessor().process_from_files()
    tracked_events, entities = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine(config=AlertConfig(evaluation_timezone="UTC")).evaluate(tracked_events)
    db.upsert_frames(processed["frames"], mission_id=DEFAULT_MISSION_ID)
    db.upsert_telemetry(processed["telemetry"], mission_id=DEFAULT_MISSION_ID)
    db.upsert_tracked_entities(entities, mission_id=DEFAULT_MISSION_ID)
    db.upsert_events(tracked_events, mission_id=DEFAULT_MISSION_ID)
    db.upsert_alerts(alerts, mission_id=DEFAULT_MISSION_ID)
    db.upsert_vision_observation(
        {
            "vision_id": "VIS-OBS-94884A86F1",
            "image_id": "VIS-0001",
            "image_path": "data/vision_samples/visdrone_sample_01.jpg",
            "caption": "a view of a street with cars and buildings",
            "clip_candidates": [
                {
                    "rank": 1,
                    "description": "aerial view of pedestrians walking near buildings",
                    "similarity_score": 31.0279,
                }
            ],
            "top_matching_description": "aerial view of pedestrians walking near buildings",
            "model_name": "Salesforce/blip-image-captioning-base + openai/clip-vit-base-patch32",
            "analysis_timestamp": "2026-12-27T12:00:00+00:00",
            "is_synthetic": False,
        },
        mission_id=DEFAULT_MISSION_ID,
    )
    return db_path


def test_landing_page_navigation_buttons(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_ui_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert any(s.value == "Selected Mission Overview" for s in at.subheader)

    # Click "Open Mission Dashboard" -> navigates to Overview
    at.button(key="landing_open_mission").click().run(timeout=15)
    assert not at.exception
    assert any(t.value == "Mission Overview" for t in at.title)

    # Go back to Home and click "Create New Mission" -> navigates to Mission Datasets
    at.switch_page("pages/home.py").run(timeout=15)
    at.button(key="landing_create_mission").click().run(timeout=15)
    assert not at.exception
    assert any("Mission Datasets" in m.value for m in at.markdown)
    assert any(s.value == "1. Mission Information" for s in at.subheader)


def test_mission_datasets_page_validation_and_mission_open(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_ui_db(tmp_path)
    db = SkyguardDatabase(db_path=db_path)
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")
    csv_bytes = (
        "timestamp,zone,drone_id,description,object_category,object_label\n"
        "2026-12-28T09:00:00+00:00,East Dock,DRONE-E1,Blue van parked,vehicle,blue_van\n"
    ).encode("utf-8")
    importer.import_mission("East Dock Sweep", [("east.csv", csv_bytes)], mission_id="msn-east", run_vision=False)

    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/mission-datasets.py").run(timeout=15)
    assert not at.exception

    assert any(s.value == "1. Mission Information" for s in at.subheader)
    assert any(s.value == "2. Dataset Upload" for s in at.subheader)
    assert any(s.value == "3. Validation" for s in at.subheader)
    assert any(s.value == "4. Processing" for s in at.subheader)

    # Submitting empty upload form shows clear validation error
    at.button(key="create_process_mission_btn").click().run(timeout=15)
    assert any("Please enter a Mission Name" in e.value for e in at.error)
    assert any(s.value == "5. Import Results" for s in at.subheader)

    # Clicking "Open Mission" on East Dock Sweep switches active mission & opens Overview
    at.button(key="open_msn_msn-east").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["active_mission_id"] == "msn-east"
    assert any(t.value == "Mission Overview" for t in at.title)


def test_monitoring_timeline_without_map(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_ui_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert any(s.value == "Selected Mission Overview" for s in at.subheader)
    assert any(s.value == "Platform Capabilities" for s in at.subheader)
    assert any(s.value == "Getting Started" for s in at.subheader)

    at.switch_page("pages/monitoring.py").run(timeout=15)
    assert not at.exception
    assert not any(s.value == "Geographic Observation Map" for s in at.subheader)
    assert not any(s.value == "Location Telemetry" for s in at.subheader)
    assert any(s.value == "Observation Timeline" for s in at.subheader)
    assert any(s.value == "Observation Feed" for s in at.subheader)
    assert any(s.value == "Observation Detail" for s in at.subheader)
    at.selectbox(key="mon_time_range").set_value("Night / Midnight (22:00–05:00 IST)").run(timeout=15)
    assert not at.exception
    at.button(key="mon_clear_filters").click().run(timeout=15)
    assert not at.exception
    assert at.selectbox(key="mon_time_range").value == "All Times"
    at.selectbox(key="mon_drone").set_value("SG-DRONE-01").run(timeout=15)
    assert not at.exception


def test_alert_centre_sorting_and_vision_without_gallery(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_ui_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/alert-centre.py").run(timeout=15)
    assert not at.exception
    assert any(s.value == "Alert Queue" for s in at.subheader)
    assert any(s.value == "Alert Investigation" for s in at.subheader)
    # Regression guard: no Markdown block should contain indented HTML code-block artifacts
    # or raw HTML badge/div tags leaked as plain text
    for md in at.main.markdown:
        assert not md.value.startswith(("    <", "\t<"))
        assert "\n    <" not in md.value
        assert "\n                <div" not in md.value
        assert "\n                    <div" not in md.value
    at.selectbox(key="alert_level_filter").set_value("HIGH").run(timeout=15)
    at.selectbox(key="alert_zone_filter").set_value("All Locations").run(timeout=15)
    at.selectbox(key="alert_sort_by").set_value("Newest First").run(timeout=15)
    assert not at.exception

    at.switch_page("pages/entity-tracking.py").run(timeout=15)
    assert not at.exception
    assert any(s.value == "Tracked Object Directory" for s in at.subheader)
    assert any(s.value == "Entity Detail" for s in at.subheader)
    at.selectbox(key="entity_category_filter").set_value("All Categories").run(timeout=15)
    assert not at.exception

    at.switch_page("pages/incident-management.py").run(timeout=15)
    assert not at.exception
    assert any(s.value == "Grouped Alert Investigations" for s in at.subheader)
    assert any(s.value == "Full Chronological Activity Stream" for s in at.subheader)

    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Vision Intelligence" for t in at.title)
    assert any(s.value == "Upload Video Evidence" for s in at.subheader)

    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at.exception
    for s_idx in range(5):
        at.button(key=f"analyst_suggest_{s_idx}").click().run(timeout=15)
        assert not at.exception
    assert len(at.session_state["chat_history"]) == 5

    at.switch_page("pages/system-information.py").run(timeout=15)
    assert not at.exception
    sys_subs = [s.value for s in at.subheader]
    for expected in (
        "Application Overview",
        "Data & Processing",
        "Architecture Overview",
        "Technology Stack",
        "Dataset Attribution",
        "Operational Limitations",
    ):
        assert expected in sys_subs


def test_url_routes_match_specification() -> None:
    from app import PAGE_GROUPED_SPECS, PAGE_SPECS

    assert set(PAGE_SPECS) == {
        ("pages/home.py", "Home", None, True),
        ("pages/mission-datasets.py", "Mission Datasets", "mission-datasets", False),
        ("pages/overview.py", "Overview", "overview", False),
        ("pages/monitoring.py", "Monitoring", "monitoring", False),
        ("pages/alert-centre.py", "Alert Centre", "alert-centre", False),
        ("pages/entity-tracking.py", "Entity Tracking", "entity-tracking", False),
        ("pages/vision-intelligence.py", "Vision Intelligence", "vision-intelligence", False),
        ("pages/security-analyst.py", "Security Analyst", "security-analyst", False),
        ("pages/incident-management.py", "Incident Management", "incident-management", False),
        ("pages/system-information.py", "System Information", "system-information", False),
    }
    assert {g for *_, g in PAGE_GROUPED_SPECS} == {"OPERATIONS", "INTELLIGENCE", "MANAGEMENT"}


def test_operator_mission_creation_persistence_and_isolation(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_ui_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    # 1. Start at Home and click "Create New Mission"
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    at.button(key="landing_create_mission").click().run(timeout=15)
    assert not at.exception
    assert any(s.value == "1. Mission Information" for s in at.subheader)

    # Navigate explicitly in AppTest so subsequent widget interactions target mission-datasets.py
    at.switch_page("pages/mission-datasets.py").run(timeout=15)

    # 2. Validation: empty name and empty location rejected
    at.button(key="create_mission_only_btn").click().run(timeout=15)
    assert any("Mission name is required" in e.value for e in at.error)

    at.text_input(key="upload_mission_name").set_value("West Gate Patrol")
    at.button(key="create_mission_only_btn").click().run(timeout=15)
    assert any("Property / location is required" in e.value for e in at.error)

    # 3. Create valid mission without uploading dataset files -> auto-selects & opens Overview
    at.text_input(key="upload_mission_location").set_value("West Gate Facility")
    at.text_area(key="upload_mission_desc").set_value("Night perimeter check")
    at.button(key="create_mission_only_btn").click().run(timeout=15)
    assert not at.exception
    new_mid = at.session_state["active_mission_id"]
    assert new_mid != "demo-mission-01"
    assert any(t.value == "Mission Overview" for t in at.title)

    # 4. Duplicate mission name rejected
    at.switch_page("pages/mission-datasets.py").run(timeout=15)
    at.text_input(key="upload_mission_name").set_value("west gate patrol")
    at.text_input(key="upload_mission_location").set_value("West Gate Facility")
    at.button(key="create_mission_only_btn").click().run(timeout=15)
    assert any("already exists" in e.value for e in at.error)

    # 5. Restart Streamlit (fresh AppTest) -> new mission persists in SQLite and is selectable
    at_restart = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at_restart.exception
    options = at_restart.sidebar.selectbox(key="mission_selector_box").options
    assert "West Gate Patrol" in options
    assert "Baseline Perimeter Patrol Demo" in options

    # 6. Switch to new mission -> isolated empty states (0 records from demo-mission-01)
    at_restart.sidebar.selectbox(key="mission_selector_box").select(new_mid).run(timeout=15)
    assert at_restart.session_state["active_mission_id"] == new_mid
    at_restart.switch_page("pages/monitoring.py").run(timeout=15)
    assert not at_restart.exception
    assert any("No Observations Stored" in m.value for m in at_restart.main.markdown)

    # 7. Vision Intelligence uses mission-scoped video uploader key and empty state
    at_restart.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at_restart.exception
    assert any(s.value == "Upload Video Evidence" for s in at_restart.subheader)
