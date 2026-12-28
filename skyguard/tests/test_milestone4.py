"""Milestone 4 tests for SKYGUARD Agentic Reasoning, Tools, Workflow, and Memory."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.security_analyst_agent import SecurityAnalystAgent
from config.settings import AlertConfig
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor


def _build_seeded_db(tmp_path: Path) -> SkyguardDatabase:
    db_path = tmp_path / "m4_test.db"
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
            "vision_id": "VIS-OBS-TEST01",
            "image_id": "VIS-0001",
            "image_path": "data/vision_samples/visdrone_sample_01.jpg",
            "caption": "a view of a street with cars and buildings",
            "clip_candidates": [
                {
                    "rank": 1,
                    "description": "aerial view of pedestrians walking near buildings",
                    "similarity_score": 31.02,
                }
            ],
            "top_matching_description": "aerial view of pedestrians walking near buildings",
            "model_name": "Salesforce/blip-image-captioning-base + openai/clip-vit-base-patch32",
            "analysis_timestamp": "2026-12-27T12:00:00+00:00",
            "is_synthetic": False,
        }
    )
    return db


def test_vehicle_history_query(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("What vehicles appeared today?")
    assert len(res["supporting_event_ids"]) >= 8
    assert "blue pickup truck" in " ".join(res["relevant_observations"]).lower()
    assert "synthetic" in res["confidence_and_limitations"].lower()


def test_alert_retrieval_by_severity(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("Show me high severity alerts.")
    assert len(res["related_alert_ids"]) == 1
    assert len(res["supporting_event_ids"]) == 4
    assert "HIGH" in " ".join(res["relevant_observations"])


def test_entity_history_retrieval(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("Show history for blue truck.")
    assert "blue pickup truck" in res["direct_answer"].lower()
    assert len(res["supporting_event_ids"]) == 3


def test_vision_observation_retrieval(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("What did vision analysis see in VIS-0001?")
    assert len(res["vision_evidence"]) == 1
    assert "street with cars and buildings" in res["vision_evidence"][0]
    assert "uncalibrated" in res["confidence_and_limitations"].lower()


def test_incident_timeline_generation(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("Show incident timeline for Main Gate.")
    assert len(res["supporting_event_ids"]) >= 6
    assert len(res["related_alert_ids"]) >= 1
    assert "timeline" in res["direct_answer"].lower()


def test_follow_up_conversation_context(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    r1 = agent.ask("What vehicles appeared today?")
    assert len(r1["supporting_event_ids"]) >= 8

    r2 = agent.ask("Which one appeared most frequently?")
    assert "blue pickup truck" in r2["direct_answer"].lower()
    assert "3 time(s)" in r2["direct_answer"]

    r3 = agent.ask("Where was it observed?")
    assert "North Perimeter" in " ".join(r3["relevant_observations"])
    assert "Warehouse Loading Bay" in " ".join(r3["relevant_observations"])
    assert "Main Gate" in " ".join(r3["relevant_observations"])
    assert len(r3["supporting_event_ids"]) == 3


def test_unrelated_question_and_no_evidence_responses(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    unrelated = agent.ask("What is the weather forecast in Paris tomorrow?")
    assert "No supporting evidence found" in unrelated["direct_answer"]
    assert unrelated["supporting_event_ids"] == []
    assert unrelated["related_alert_ids"] == []

    missing_entity = agent.ask("Show events for TRK-9999.")
    assert "No supporting evidence found" in missing_entity["direct_answer"]
    assert missing_entity["supporting_event_ids"] == []


def test_no_hallucinated_event_or_alert_ids(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    valid_event_ids = {ev["event_id"] for ev in db.query_events()}
    valid_alert_ids = {al["alert_id"] for al in db.query_alerts()}

    for q in (
        "Show me all alerts.",
        "What happened at Warehouse Loading Bay?",
        "Show incident timeline for Main Gate.",
    ):
        res = agent.ask(q)
        assert set(res["supporting_event_ids"]).issubset(valid_event_ids)
        assert set(res["related_alert_ids"]).issubset(valid_alert_ids)


def test_unconfirmed_identity_handling(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    res = agent.ask("What people were seen near Warehouse Loading Bay?")
    joined = " ".join(res["relevant_observations"])
    assert "unconfirmed" in joined.lower()
    assert "unconfirmed" in res["confidence_and_limitations"].lower()


def test_database_retrieval_failure_handled_gracefully(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)
    agent = SecurityAnalystAgent(db=db)

    with patch.object(db, "query_events", side_effect=RuntimeError("disk I/O error")):
        res = agent.ask("What vehicles appeared today?")
        assert "Database retrieval failed" in res["direct_answer"]
        assert res["supporting_event_ids"] == []
        assert res["related_alert_ids"] == []


def test_mocked_llm_synthesizer_receives_grounded_context(tmp_path: Path) -> None:
    db = _build_seeded_db(tmp_path)

    def fake_llm(question: str, grounded_context: dict) -> str:
        return (
            f"[Mocked LLM] Verified {len(grounded_context['supporting_event_ids'])} "
            f"events for '{question}'."
        )

    agent = SecurityAnalystAgent(db=db, llm_synthesizer=fake_llm)
    res = agent.ask("Show me high severity alerts.")
    assert res["direct_answer"].startswith("[Mocked LLM] Verified 4 events")
    assert len(res["supporting_event_ids"]) == 4
