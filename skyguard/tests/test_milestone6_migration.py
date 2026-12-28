"""Phase 2A tests: Safe SQLite mission migration, backup, rollback, and mission isolation."""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_MISSION_ID
from database.db import CORE_DATA_TABLES, MigrationError, SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor


def _create_legacy_unmigrated_db(db_path: Path) -> None:
    """Create a genuine pre-Phase-2A SQLite database without `missions` or `mission_id`."""
    processed = EventProcessor().process_from_files()
    tracked_events, entities = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine().evaluate(tracked_events)

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE frames (
                frame_id TEXT PRIMARY KEY, telemetry_id TEXT, timestamp TEXT NOT NULL,
                drone_id TEXT NOT NULL, zone TEXT NOT NULL, frame_description TEXT NOT NULL,
                detected_objects_json TEXT NOT NULL, activity TEXT NOT NULL, lighting TEXT,
                is_synthetic INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE telemetry (
                telemetry_id TEXT PRIMARY KEY, frame_id TEXT, timestamp TEXT NOT NULL,
                drone_id TEXT NOT NULL, zone TEXT NOT NULL, latitude REAL, longitude REAL,
                altitude_m REAL, speed_mps REAL, heading_deg INTEGER, battery_pct REAL,
                flight_mode TEXT, signal_strength_dbm INTEGER, is_synthetic INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE tracked_entities (
                track_id TEXT PRIMARY KEY, synthetic_entity_id TEXT, tracking_mode TEXT NOT NULL,
                object_category TEXT NOT NULL, object_label TEXT NOT NULL, first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL, observation_count INTEGER NOT NULL, zones_json TEXT NOT NULL,
                is_synthetic INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY, frame_id TEXT NOT NULL, telemetry_id TEXT,
                timestamp TEXT NOT NULL, drone_id TEXT NOT NULL, zone TEXT NOT NULL,
                object_category TEXT NOT NULL, object_label TEXT NOT NULL, attributes_json TEXT NOT NULL,
                activity TEXT NOT NULL, confidence REAL, track_id TEXT, tracking_mode TEXT NOT NULL,
                telemetry_status TEXT NOT NULL, description TEXT NOT NULL, is_synthetic INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE alerts (
                alert_id TEXT PRIMARY KEY, rule_name TEXT NOT NULL,
                classification TEXT NOT NULL DEFAULT 'unusual_activity', severity TEXT NOT NULL,
                title TEXT NOT NULL, description TEXT NOT NULL, timestamp TEXT NOT NULL,
                zone TEXT NOT NULL, supporting_event_ids_json TEXT NOT NULL,
                recommendation TEXT NOT NULL, is_synthetic INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE vision_observations (
                vision_id TEXT PRIMARY KEY, image_id TEXT NOT NULL, image_path TEXT NOT NULL,
                caption TEXT NOT NULL, clip_candidates_json TEXT NOT NULL,
                top_matching_description TEXT NOT NULL, model_name TEXT NOT NULL,
                analysis_timestamp TEXT NOT NULL, is_synthetic INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        import json

        conn.executemany(
            "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    f["frame_id"], f.get("telemetry_id"), f["timestamp"], f["drone_id"], f["zone"],
                    f.get("frame_description", ""), json.dumps(f.get("detected_objects", [])),
                    f.get("activity", "unknown"), f.get("lighting"), 1,
                )
                for f in processed["frames"]
            ],
        )
        conn.executemany(
            "INSERT INTO telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    t["telemetry_id"], t.get("frame_id"), t["timestamp"], t["drone_id"], t["zone"],
                    t.get("latitude"), t.get("longitude"), t.get("altitude_m"), t.get("speed_mps"),
                    t.get("heading_deg"), t.get("battery_pct"), t.get("flight_mode"),
                    t.get("signal_strength_dbm"), 1,
                )
                for t in processed["telemetry"]
            ],
        )
        conn.executemany(
            "INSERT INTO tracked_entities VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    e["track_id"], e.get("synthetic_entity_id"), e["tracking_mode"], e["object_category"],
                    e["object_label"], e["first_seen"], e["last_seen"], e["observation_count"],
                    json.dumps(e.get("zones", [])), 1,
                )
                for e in entities
            ],
        )
        conn.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    ev["event_id"], ev["frame_id"], ev.get("telemetry_id"), ev["timestamp"],
                    ev["drone_id"], ev["zone"], ev["object_category"], ev["object_label"],
                    json.dumps(ev.get("attributes", {})), ev["activity"], ev.get("confidence"),
                    ev.get("track_id"), ev["tracking_mode"], ev["telemetry_status"],
                    ev["description"], 1,
                )
                for ev in tracked_events
            ],
        )
        conn.executemany(
            "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    a["alert_id"], a["rule_name"], a.get("classification", "unusual_activity"),
                    a["severity"], a["title"], a["description"], a["timestamp"], a["zone"],
                    json.dumps(a.get("supporting_event_ids", [])), a["recommendation"], 1,
                )
                for a in alerts
            ],
        )
        conn.execute(
            "INSERT INTO vision_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "VIS-OBS-94884A86F1", "VIS-0001", "data/vision_samples/visdrone_sample_01.jpg",
                "a view of a street with cars and buildings", "[]",
                "aerial view of pedestrians walking near buildings",
                "Salesforce/blip-image-captioning-base + openai/clip-vit-base-patch32",
                "2026-12-27T12:00:00+00:00", 0,
            ),
        )


def test_migrate_temp_copy_of_production_db_preserves_all_records(tmp_path: Path) -> None:
    """Migrate a pre-Phase-2A SQLite database in tmp_path and verify integrity + IDs."""
    temp_db = tmp_path / "skyguard_copy.db"
    _create_legacy_unmigrated_db(temp_db)

    with sqlite3.connect(temp_db) as pre_conn:
        pre_counts = {
            t: pre_conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in CORE_DATA_TABLES
        }

    db = SkyguardDatabase(db_path=temp_db)
    assert db.last_backup_path is not None
    assert db.last_backup_path.exists()

    post_counts = db.get_table_counts(mission_id=DEFAULT_MISSION_ID)
    assert post_counts == pre_counts

    with sqlite3.connect(temp_db) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"

    missions = db.list_missions()
    assert len(missions) == 1
    assert missions[0]["mission_id"] == DEFAULT_MISSION_ID
    assert missions[0]["status"] == "ready"

    # Original demonstration IDs preserved
    events = db.query_events(mission_id=DEFAULT_MISSION_ID)
    assert any(e["frame_id"] == "FRM-0001" for e in events)
    assert any(e["event_id"] == "EVT-FRM-0001-01" for e in events)
    vision = db.query_vision_observations(mission_id=DEFAULT_MISSION_ID)
    assert any(v["image_id"] == "VIS-0001" for v in vision)


def test_migration_rollback_on_failure_restores_original_db(tmp_path: Path) -> None:
    """A failed migration must restore the pre-migration database from backup."""
    temp_db = tmp_path / "rollback_test.db"
    _create_legacy_unmigrated_db(temp_db)

    with sqlite3.connect(temp_db) as pre_conn:
        pre_counts = {
            t: pre_conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in CORE_DATA_TABLES
        }

    with patch.object(
        SkyguardDatabase,
        "_refresh_mission_counts",
        side_effect=RuntimeError("Simulated mid-migration crash"),
    ):
        with pytest.raises(MigrationError):
            SkyguardDatabase(db_path=temp_db)

    with sqlite3.connect(temp_db) as conn:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "missions" not in tables
        post_counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in CORE_DATA_TABLES
        }
        assert post_counts == pre_counts


def test_mission_isolation_and_foreign_key_enforcement(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "isolated.db")
    db.create_mission("msn-a", "Mission A", "First test mission", "uploaded_json", status="ready")
    db.create_mission("msn-b", "Mission B", "Second test mission", "uploaded_csv", status="ready")

    db.upsert_events(
        [
            {
                "event_id": "msn-a::EVT-1",
                "frame_id": "msn-a::FRM-1",
                "telemetry_id": "msn-a::TEL-1",
                "timestamp": "2026-12-28T01:00:00+00:00",
                "drone_id": "DRONE-A",
                "zone": "Main Gate",
                "object_category": "vehicle",
                "object_label": "sedan",
                "attributes": {},
                "activity": "vehicle_entering",
                "confidence": 0.9,
                "track_id": None,
                "tracking_mode": "unconfirmed",
                "telemetry_status": "ok",
                "description": "Mission A vehicle",
                "is_synthetic": True,
            }
        ],
        mission_id="msn-a",
    )
    db.upsert_events(
        [
            {
                "event_id": "msn-b::EVT-1",
                "frame_id": "msn-b::FRM-1",
                "telemetry_id": "msn-b::TEL-1",
                "timestamp": "2026-12-28T02:00:00+00:00",
                "drone_id": "DRONE-B",
                "zone": "East Fence",
                "object_category": "person",
                "object_label": "pedestrian",
                "attributes": {},
                "activity": "person_walking",
                "confidence": 0.85,
                "track_id": None,
                "tracking_mode": "unconfirmed",
                "telemetry_status": "ok",
                "description": "Mission B person",
                "is_synthetic": True,
            }
        ],
        mission_id="msn-b",
    )

    ev_a = db.query_events(mission_id="msn-a")
    ev_b = db.query_events(mission_id="msn-b")
    assert len(ev_a) == 1 and ev_a[0]["description"] == "Mission A vehicle"
    assert len(ev_b) == 1 and ev_b[0]["description"] == "Mission B person"

    # Reject empty or None mission_id
    with pytest.raises(ValueError):
        db.query_events(mission_id="")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        db.get_table_counts(mission_id=None)  # type: ignore[arg-type]

    # Foreign-key enforcement rejects unknown mission_id
    with pytest.raises(sqlite3.IntegrityError):
        db.upsert_events(ev_a, mission_id="nonexistent-mission")

    # Scoped clear_all only removes mission A
    db.clear_all(mission_id="msn-a")
    assert db.get_table_counts(mission_id="msn-a")["events"] == 0
    assert db.get_table_counts(mission_id="msn-b")["events"] == 1
