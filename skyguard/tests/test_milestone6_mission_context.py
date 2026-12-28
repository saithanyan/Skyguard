"""Phase 2C tests: Mission-aware backend, agent isolation, switching, and UI state."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.security_analyst_agent import SecurityAnalystAgent
from agents.tools import AgentToolkit
from config.settings import AlertConfig, DEFAULT_MISSION_ID
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor
from engine.mission_importer import MissionImporter


def _seed_two_missions(tmp_path: Path) -> Path:
    db_path = tmp_path / "m6_context.db"
    db = SkyguardDatabase(db_path=db_path)

    # Seed baseline demo-mission-01
    processed = EventProcessor().process_from_files()
    tracked_events, entities = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine(config=AlertConfig(evaluation_timezone="UTC")).evaluate(tracked_events)
    db.upsert_frames(processed["frames"], mission_id=DEFAULT_MISSION_ID)
    db.upsert_telemetry(processed["telemetry"], mission_id=DEFAULT_MISSION_ID)
    db.upsert_tracked_entities(entities, mission_id=DEFAULT_MISSION_ID)
    db.upsert_events(tracked_events, mission_id=DEFAULT_MISSION_ID)
    db.upsert_alerts(alerts, mission_id=DEFAULT_MISSION_ID)

    # Import second isolated mission with distinct vehicle & zone
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")
    csv_b = (
        "timestamp,zone,drone_id,frame_id,telemetry_id,description,object_category,object_label,synthetic_entity_id\n"
        "2026-12-28T10:00:00+00:00,South Dock,DRONE-B1,FRM-B1,TEL-B1,Red forklift unloading crates,vehicle,red_forklift,SYN-FL-1\n"
        "2026-12-28T10:15:00+00:00,South Dock,DRONE-B1,FRM-B2,TEL-B2,Red forklift moving pallets,vehicle,red_forklift,SYN-FL-1\n"
    ).encode("utf-8")
    importer.import_mission(
        name="South Dock Patrol",
        uploaded_files=[("south_dock.csv", csv_b)],
        mission_id="msn-south-dock",
        run_vision=False,
    )
    return db_path


def test_agent_toolkit_and_analyst_strict_mission_isolation(tmp_path: Path) -> None:
    db_path = _seed_two_missions(tmp_path)
    db = SkyguardDatabase(db_path=db_path)

    tk_demo = AgentToolkit(db, mission_id=DEFAULT_MISSION_ID)
    tk_south = AgentToolkit(db, mission_id="msn-south-dock")

    assert tk_demo.get_database_summary()["data"]["table_counts"]["frames"] == 24
    assert tk_south.get_database_summary()["data"]["table_counts"]["frames"] == 2

    # Demo toolkit must never see red_forklift; South Dock toolkit must never see blue_pickup_truck
    demo_events = tk_demo.search_events()["data"]
    south_events = tk_south.search_events()["data"]
    assert all(e["object_label"] != "red_forklift" for e in demo_events)
    assert all(e["object_label"] == "red_forklift" for e in south_events)

    # SecurityAnalystAgent follow-up isolation across mission switch
    agent = SecurityAnalystAgent(db=db, mission_id=DEFAULT_MISSION_ID)
    r_demo = agent.ask("What vehicles were observed?")
    assert "blue pickup truck" in r_demo["direct_answer"].lower()
    assert "red forklift" not in r_demo["direct_answer"].lower()

    # Switch mission and ask follow-up: must NOT bleed Blue Pickup Truck from demo
    agent.set_mission("msn-south-dock")
    r_followup_after_switch = agent.ask("How many times was it observed?")
    assert "blue pickup truck" not in r_followup_after_switch["direct_answer"].lower()

    r_south = agent.ask("What vehicles were observed?")
    assert "red forklift" in r_south["direct_answer"].lower()
    assert "blue pickup truck" not in r_south["direct_answer"].lower()


def test_ui_mission_switching_isolates_pages_and_chat(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_two_missions(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert at.session_state["active_mission_id"] == DEFAULT_MISSION_ID

    # Ask in demo mission
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    at.text_input(key="analyst_chat_input").set_value("What vehicles were observed?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert len(at.session_state["chat_history"]) == 1
    assert "blue pickup truck" in at.session_state["chat_history"][0]["response"]["direct_answer"].lower()

    # Switch to msn-south-dock via sidebar mission selector
    at.sidebar.selectbox(key="mission_selector_box").set_value("msn-south-dock").run(timeout=15)
    assert not at.exception
    assert at.session_state["active_mission_id"] == "msn-south-dock"
    # Chat history for msn-south-dock starts empty (isolated from demo mission!)
    assert len(at.session_state["chat_history"]) == 0

    # Ask in msn-south-dock
    at.text_input(key="analyst_chat_input").set_value("What vehicles were observed?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert "red forklift" in at.session_state["chat_history"][0]["response"]["direct_answer"].lower()

    # Monitoring page shows only South Dock observations
    at.switch_page("pages/monitoring.py").run(timeout=15)
    assert not at.exception
    assert "South Dock" in " ".join(m.value for m in at.markdown)
    assert "Warehouse Loading Bay" not in " ".join(m.value for m in at.markdown)


def test_empty_processing_failed_and_deleted_missions_handled_safely(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "states.db"
    db = SkyguardDatabase(db_path=db_path)
    db.create_mission("msn-empty", "Empty Ready Mission", "No data", "uploaded_csv", status="ready")
    db.create_mission("msn-proc", "Processing Mission", "In progress", "uploaded_zip", status="processing")
    db.create_mission("msn-fail", "Failed Mission", "Errored", "uploaded_zip", status="failed")
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    # Stale/deleted active_mission_id in session state falls back safely to a valid mission
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.session_state["active_mission_id"] = "deleted-mission-xyz"
    at.run(timeout=15)
    assert not at.exception
    assert at.session_state["active_mission_id"] == DEFAULT_MISSION_ID

    # Navigate to Overview operational page, then select processing mission -> displays warning
    at.switch_page("pages/overview.py").run(timeout=15)
    at.sidebar.selectbox(key="mission_selector_box").set_value("msn-proc").run(timeout=15)
    assert any("currently **processing**" in w.value for w in at.warning)

    # Select failed mission -> displays error banner
    at.sidebar.selectbox(key="mission_selector_box").set_value("msn-fail").run(timeout=15)
    assert any("has status **failed**" in e.value for e in at.error)

    # Select empty ready mission -> Monitoring shows empty state, not demo mission data
    at.sidebar.selectbox(key="mission_selector_box").set_value("msn-empty").run(timeout=15)
    at.switch_page("pages/monitoring.py").run(timeout=15)
    assert any(
        "No Observations Stored" in m.value or "No video observations" in m.value
        for m in list(at.markdown) + list(at.info)
    )
