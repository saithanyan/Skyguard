"""Milestone 5 UI, UX, terminology, analyst, and DB integrity tests for SKYGUARD."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.security_analyst_agent import SecurityAnalystAgent
from config.settings import AlertConfig
from dashboard.theme import format_timestamp, format_utc_timestamp, humanize_alert_category, humanize_label
from dashboard.views_ops import render_alert_centre_page, render_overview_page
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor


def _seed_temp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "m5_ui_test.db"
    processed = EventProcessor().process_from_files()
    tracked_events, entities = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine(config=AlertConfig(evaluation_timezone="UTC")).evaluate(
        tracked_events
    )

    db = SkyguardDatabase(db_path=db_path)
    db.upsert_frames(processed["frames"])
    db.upsert_telemetry(processed["telemetry"])
    db.upsert_tracked_entities(entities)
    db.upsert_events(tracked_events)
    db.upsert_alerts(alerts)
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
        }
    )
    return db_path


def test_ist_formatting_and_terminology_helpers() -> None:
    ist = format_timestamp("2026-12-26T23:52:00+00:00")
    assert "IST" in ist
    assert "05:22 AM" in ist

    utc = format_utc_timestamp("2026-12-26T23:52:00+00:00")
    assert utc == "26 Dec 2026, 23:52 UTC"

    assert humanize_label("blue_pickup_truck") == "Blue Pickup Truck"
    assert humanize_alert_category("security_threat") == "Security Concern"
    assert humanize_alert_category("unusual_activity") == "Unusual Activity"
    assert humanize_alert_category("operational") == "Drone Operational Issue"


def test_clear_all_clears_all_six_tables(tmp_path: Path) -> None:
    db_path = _seed_temp_db(tmp_path)
    db = SkyguardDatabase(db_path=db_path)
    before = db.get_table_counts()
    assert before["frames"] == 24
    assert before["vision_observations"] == 1

    db.clear_all()
    after = db.get_table_counts()
    assert all(v == 0 for v in after.values())


def test_analyst_natural_operator_questions(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=_seed_temp_db(tmp_path))
    agent = SecurityAnalystAgent(db=db)

    r_night = agent.ask("What happened during the night patrol?")
    assert len(r_night["supporting_event_ids"]) >= 4
    assert "why_it_matters" in r_night

    r_gate = agent.ask("Were there any suspicious activities near the Main Gate?")
    assert len(r_gate["related_alert_ids"]) >= 1

    r_first_img = agent.ask("What did the vision system observe in the first analysed image?")
    assert len(r_first_img["vision_evidence"]) == 1
    assert "street with cars and buildings" in r_first_img["vision_evidence"][0]

    r_ops = agent.ask("Are there any drone operational issues?")
    assert "no battery, signal, altitude, or flight-data issues" in r_ops["direct_answer"].lower()

    r_prio = agent.ask("What should the security team investigate first?")
    assert "Main Gate" in r_prio["direct_answer"]

    r_none = agent.ask("What happened on the rooftop helipad?")
    assert "no matching monitoring observations were found for the rooftop helipad" in r_none["direct_answer"].lower()


def test_overview_default_landing_and_all_navigation_pages(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_temp_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    # 1. Default landing page: Home, then navigate to Overview
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert any(s.value == "Selected Mission Overview" for s in at.subheader)

    at.switch_page("pages/overview.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Mission Overview" for t in at.title)

    # 2. Monitoring
    at.switch_page("pages/monitoring.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Perimeter Monitoring" for t in at.title)
    at.selectbox(key="mon_zone").set_value("Main Gate").run(timeout=15)
    assert not at.exception

    # 3. Alert Centre
    at.switch_page("pages/alert-centre.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Alert Centre" for t in at.title)
    at.selectbox(key="alert_sev_filter").set_value("Security Concern").run(timeout=15)
    assert not at.exception

    # 4. Entity Tracking (operator title: Tracked Objects)
    at.switch_page("pages/entity-tracking.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Tracked Objects" for t in at.title)
    at.text_input(key="entity_search_input").set_value("Blue Pickup Truck").run(timeout=15)
    assert not at.exception

    # 5. Vision Intelligence (clean workspace with Upload Video Evidence)
    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Vision Intelligence" for t in at.title)
    subheaders = [s.value for s in at.subheader]
    assert "Upload Video Evidence" in subheaders

    # 6. Incident Management
    at.switch_page("pages/incident-management.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Incident Management" for t in at.title)
    at.selectbox(key="inc_mgmt_zone").set_value("Main Gate").run(timeout=15)
    assert not at.exception

    # 7. System Information
    at.switch_page("pages/system-information.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "System Information" for t in at.title)
    assert len(at.dataframe) >= 1


def test_security_analyst_page_and_follow_up_memory(tmp_path: Path, monkeypatch) -> None:
    db_path = _seed_temp_db(tmp_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/security-analyst.py").run(timeout=15)
    assert not at.exception
    assert any(t.value == "Security Analyst" for t in at.title)

    # Turn 1
    at.text_input(key="analyst_chat_input").set_value("What vehicles appeared today?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 1

    # Turn 2
    at.text_input(key="analyst_chat_input").set_value("Which one appeared most frequently?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    assert "blue pickup truck" in at.session_state["chat_history"][-1]["response"]["direct_answer"].lower()

    # Turn 3 (follow-up "it" resolved via ConversationMemory)
    at.text_input(key="analyst_chat_input").set_value("Where was it observed?")
    at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
    assert not at.exception
    last_resp = at.session_state["chat_history"][-1]["response"]
    assert len(last_resp["supporting_event_ids"]) == 3
    assert "North Perimeter" in last_resp["direct_answer"]


def test_dashboard_handles_empty_database_gracefully(tmp_path: Path, monkeypatch) -> None:
    empty_db_path = tmp_path / "empty_skyguard.db"
    SkyguardDatabase(db_path=empty_db_path)
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(empty_db_path))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/overview.py").run(timeout=15)
    assert not at.exception
    info_texts = " ".join(i.value for i in at.info)
    assert "No security concerns" in info_texts or "No monitoring observations" in info_texts


def test_dashboard_handles_database_errors_gracefully(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "err.db")
    with patch.object(db, "get_table_counts", side_effect=RuntimeError("DB locked")):
        with patch("dashboard.views_ops.st.error") as mock_err:
            render_overview_page(db)
            assert mock_err.called

    with patch.object(db, "query_alerts", side_effect=RuntimeError("DB locked")):
        with patch("dashboard.views_ops.st.error") as mock_err:
            render_alert_centre_page(db)
            assert mock_err.called


def test_security_analyst_ui_vision_queries_all_four_ids(tmp_path: Path, monkeypatch) -> None:
    """Verify global plain-English vision answers and 1-5 section ordering for VIS-0001..VIS-0005."""
    db_path = _seed_temp_db(tmp_path)
    db = SkyguardDatabase(db_path=db_path)
    extra_records = [
        (
            "VIS-OBS-90425DFAC6",
            "VIS-0002",
            "a view of a street with cars and people",
            "aerial view of pedestrians walking near buildings",
            30.2356,
        ),
        (
            "VIS-OBS-DDAC275A84",
            "VIS-0003",
            "a view of a street with cars and people",
            "aerial view of pedestrians walking near buildings",
            30.1120,
        ),
        (
            "VIS-OBS-DEB5886907",
            "VIS-0005",
            "a view of a city from above",
            "aerial view of parked cars in a parking lot",
            32.4376,
        ),
    ]
    for vid, iid, cap, top_desc, score in extra_records:
        db.upsert_vision_observation(
            {
                "vision_id": vid,
                "image_id": iid,
                "image_path": f"data/vision_samples/{iid}.jpg",
                "caption": cap,
                "clip_candidates": [
                    {"rank": 1, "description": top_desc, "similarity_score": score}
                ],
                "top_matching_description": top_desc,
                "model_name": "Salesforce/blip-image-captioning-base + openai/clip-vit-base-patch32",
                "analysis_timestamp": "2026-12-27T12:05:00+00:00",
                "is_synthetic": False,
            }
        )

    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.switch_page("pages/security-analyst.py").run(timeout=15)

    for iid, expected_cap in [
        ("VIS-0001", "a view of a street with cars and buildings"),
        ("VIS-0002", "a view of a street with cars and people"),
        ("VIS-0003", "a view of a street with cars and people"),
        ("VIS-0005", "a view of a city from above"),
    ]:
        at.text_input(key="analyst_chat_input").set_value(
            f"What did the vision system observe in {iid}?"
        )
        at.button(key="FormSubmitter:analyst_chat_form-Investigate").click().run(timeout=15)
        assert not at.exception

        resp = at.session_state["chat_history"][-1]["response"]
        assert expected_cap in resp["direct_answer"]
        assert "not a probability" in resp["direct_answer"]
        assert "retrieved 1 stored vision observation" not in resp["direct_answer"].lower()
        assert "vision_observations" not in resp["direct_answer"].lower()
        assert not resp["direct_answer"].lower().startswith("retrieved ")

        # Section 2 must be readable explanations without raw internal Vision Record IDs
        obs_text = " ".join(resp["relevant_observations"])
        assert "VIS-OBS-" not in obs_text

        rendered_md = "\n".join(m.value for m in at.markdown)
        i1 = rendered_md.index("1. Direct Answer")
        i2 = rendered_md.index("2. What the System Observed:")
        i3 = rendered_md.index("3. Why It Matters")
        i4 = rendered_md.index("4. Recommended Next Step")
        assert i1 < i2 < i3 < i4

        expander_labels = [e.label for e in at.expander]
        assert any(
            "5. Supporting Evidence (Vision Records: 1 | Mission Observations: 0 | Alerts: 0)" in lbl
            for lbl in expander_labels
        )


def test_all_13_validation_questions_operator_friendly_and_grounded(tmp_path: Path) -> None:
    """Validate all 13 required operator questions for readability, IST, and zero raw DB jargon."""
    db = SkyguardDatabase(db_path=_seed_temp_db(tmp_path))
    db.upsert_vision_observation(
        {
            "vision_id": "VIS-OBS-90425DFAC6",
            "image_id": "VIS-0002",
            "image_path": "data/vision_samples/visdrone_sample_02.jpg",
            "caption": "a view of a street with cars and people",
            "clip_candidates": [
                {
                    "rank": 1,
                    "description": "aerial view of pedestrians walking near buildings",
                    "similarity_score": 30.2356,
                }
            ],
            "top_matching_description": "aerial view of pedestrians walking near buildings",
            "model_name": "Salesforce/blip-image-captioning-base + openai/clip-vit-base-patch32",
            "analysis_timestamp": "2026-12-27T12:05:00+00:00",
            "is_synthetic": False,
        }
    )

    agent = SecurityAnalystAgent(db=db)
    questions = [
        "What vehicles were observed?",
        "Where was the blue pickup truck seen?",
        "How many times was it observed?",
        "Were there suspicious activities near the Main Gate?",
        "What should the security team investigate first?",
        "What happened during the night patrol?",
        "What activity was observed near the Warehouse Loading Bay?",
        "Is the drone operating normally?",
        "Were there any battery or signal issues?",
        "What did the vision system observe in VIS-0001?",
        "What did the vision system observe in VIS-0002?",
        "What happened on the rooftop helipad?",
    ]

    forbidden_terms = ("blue_pickup_truck", "trk-", "evt-", "alt-", "security_threat")
    for q in questions:
        resp = agent.ask(q)
        main_text = (resp["direct_answer"] + " " + " ".join(resp["relevant_observations"])).lower()
        for bad in forbidden_terms:
            assert bad not in main_text, f"Found raw DB term '{bad}' in response to: {q}"
        if resp["relevant_observations"] and "No supporting evidence" not in resp["direct_answer"]:
            assert not resp["direct_answer"].lower().startswith("retrieved ")

    # Question 13: follow-up "Which vehicle appeared most frequently?"
    r_vehicles = agent.ask("What vehicles were observed?")
    assert len(r_vehicles["supporting_event_ids"]) >= 8
    r_freq = agent.ask("Which vehicle appeared most frequently?")
    assert "blue pickup truck" in r_freq["direct_answer"].lower()
    assert "ist" in r_freq["direct_answer"].lower()
    assert len(r_freq["supporting_event_ids"]) >= 3


def test_targeted_logic_and_neighbouring_intent_fixes(tmp_path: Path) -> None:
    """Verify count follow-up, negative operational answer, zone summary, and unknown location."""
    db = SkyguardDatabase(db_path=_seed_temp_db(tmp_path))
    agent = SecurityAnalystAgent(db=db)

    # 1. Follow-up count resolution (must answer count, not "most frequently")
    r_loc = agent.ask("Where was the blue pickup truck seen?")
    assert "north perimeter" in r_loc["direct_answer"].lower()
    r_count = agent.ask("How many times was it observed?")
    assert "observed 3 times" in r_count["direct_answer"].lower()
    assert "most frequently" not in r_count["direct_answer"].lower()

    # 2. Negative operational answer
    r_neg_ops = agent.ask("Were there any battery or signal issues?")
    assert r_neg_ops["direct_answer"].startswith("No battery, signal, altitude, or flight-data issues")
    assert not r_neg_ops["direct_answer"].startswith("Yes,")

    # Positive operational answer still works
    r_pos_ops = agent.ask("Is the drone operating normally?")
    assert r_pos_ops["direct_answer"].startswith("Yes, the drone fleet is operating normally.")

    # 3. Zone activity summary includes actual chronological activities
    r_wh = agent.ask("What activity was observed near the Warehouse Loading Bay?")
    assert "delivery van" in r_wh["direct_answer"].lower()
    assert "warehouse worker" in r_wh["direct_answer"].lower()
    assert "blue pickup truck" in r_wh["direct_answer"].lower()

    # 4. Unknown location no-evidence response
    r_helipad = agent.ask("What happened on the rooftop helipad?")
    assert (
        r_helipad["direct_answer"]
        == "No matching monitoring observations were found for the rooftop helipad in the currently stored records."
    )

    # 5. Timeline neighbouring intent
    r_tl = agent.ask("Show incident timeline for Main Gate.")
    assert "ist" in r_tl["direct_answer"].lower()
    assert len(r_tl["supporting_event_ids"]) >= 6
