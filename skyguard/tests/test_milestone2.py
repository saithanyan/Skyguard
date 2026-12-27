"""Milestone 2 tests for SKYGUARD Event Intelligence Engine, Tracking, Memory, Alerts, and SQLite."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.memory_agent import MemoryManager
from config.settings import AlertConfig
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor


def _run_full_pipeline_from_files(db_path: Path, config: AlertConfig | None = None):
    processor = EventProcessor()
    processed = processor.process_from_files()

    tracker = EntityTracker()
    tracked_events, entities = tracker.track_events(processed["events"])

    alert_engine = AlertEngine(config=config)
    alerts = alert_engine.evaluate(tracked_events)

    db = SkyguardDatabase(db_path=db_path)
    memory = MemoryManager(db)
    memory.store_session_artifacts(
        frames=processed["frames"],
        telemetry=processed["telemetry"],
        tracked_entities=entities,
        events=tracked_events,
        alerts=alerts,
    )
    return processed, tracked_events, entities, alerts, db, memory


def test_event_generation_from_synthetic_dataset(tmp_path: Path) -> None:
    db_path = tmp_path / "test_skyguard.db"
    processed, tracked_events, _, _, _, _ = _run_full_pipeline_from_files(db_path)

    assert len(processed["frames"]) == 24
    assert len(tracked_events) == 24
    assert processed["duplicate_frame_ids"] == []

    event_ids = [ev["event_id"] for ev in tracked_events]
    assert len(set(event_ids)) == 24

    for ev in tracked_events:
        assert ev["frame_id"].startswith("FRM-")
        assert ev["telemetry_id"].startswith("TEL-")
        assert ev["telemetry_status"] == "ok"
        assert ev["is_synthetic"] is True


def test_blue_truck_repeated_observations_and_alert(tmp_path: Path) -> None:
    db_path = tmp_path / "test_skyguard.db"
    _, _, entities, alerts, _, memory = _run_full_pipeline_from_files(db_path)

    blue_trucks = [
        e for e in entities if e.get("synthetic_entity_id") == "SYN-VEH-BLUE-TRUCK-01"
    ]
    assert len(blue_trucks) == 1
    truck = blue_trucks[0]
    assert truck["tracking_mode"] == "confirmed"
    assert truck["observation_count"] == 3
    assert set(truck["zones"]) == {"North Perimeter", "Warehouse Loading Bay", "Main Gate"}

    repeated_vehicles = memory.get_repeated_appearances(
        min_count=2, object_category="vehicle", confirmed_only=True
    )
    assert any(v["track_id"] == truck["track_id"] for v in repeated_vehicles)

    vehicle_alerts = [a for a in alerts if a["rule_name"] == "unusual_vehicle_activity"]
    assert len(vehicle_alerts) == 1
    assert len(vehicle_alerts[0]["supporting_event_ids"]) == 3


def test_entity_identity_does_not_merge_matching_descriptions() -> None:
    """Two people with identical descriptions but no synthetic_entity_id must stay separate."""
    frames = [
        {
            "frame_id": "FRM-T1",
            "telemetry_id": "TEL-T1",
            "timestamp": "2026-12-27T00:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Main Gate",
            "frame_description": "Person in dark jacket near gate.",
            "detected_objects": [
                {
                    "category": "person",
                    "label": "unknown_pedestrian",
                    "attributes": {"clothing": "dark_jacket"},
                    "confidence": 0.90,
                }
            ],
            "activity": "person_loitering",
            "is_synthetic": True,
        },
        {
            "frame_id": "FRM-T2",
            "telemetry_id": "TEL-T2",
            "timestamp": "2026-12-27T00:10:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Main Gate",
            "frame_description": "Person in dark jacket near gate.",
            "detected_objects": [
                {
                    "category": "person",
                    "label": "unknown_pedestrian",
                    "attributes": {"clothing": "dark_jacket"},
                    "confidence": 0.90,
                }
            ],
            "activity": "person_loitering",
            "is_synthetic": True,
        },
    ]
    telemetry = [
        {
            "telemetry_id": "TEL-T1",
            "frame_id": "FRM-T1",
            "timestamp": "2026-12-27T00:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Main Gate",
            "latitude": 37.422,
            "longitude": -122.084,
            "altitude_m": 25.0,
            "battery_pct": 90.0,
        },
        {
            "telemetry_id": "TEL-T2",
            "frame_id": "FRM-T2",
            "timestamp": "2026-12-27T00:10:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Main Gate",
            "latitude": 37.422,
            "longitude": -122.084,
            "altitude_m": 25.0,
            "battery_pct": 89.0,
        },
    ]

    processed = EventProcessor().process_observations(frames, telemetry)
    tracked_events, entities = EntityTracker().track_events(processed["events"])

    assert len(entities) == 2
    assert all(e["tracking_mode"] == "unconfirmed" for e in entities)
    assert all(e["observation_count"] == 1 for e in entities)
    assert tracked_events[0]["track_id"] != tracked_events[1]["track_id"]


def test_person_loitering_alert_and_configurable_threshold(tmp_path: Path) -> None:
    db_path = tmp_path / "test_skyguard.db"
    utc_config = AlertConfig(evaluation_timezone="UTC")
    _, tracked_events, _, alerts, _, _ = _run_full_pipeline_from_files(
        db_path, config=utc_config
    )

    loitering_alerts = [
        a for a in alerts if a["rule_name"] == "midnight_main_gate_loitering"
    ]
    assert len(loitering_alerts) == 1
    alert = loitering_alerts[0]
    assert alert["severity"] == "HIGH"
    assert alert["classification"] == "security_threat"
    assert alert["zone"] == "Main Gate"
    assert len(alert["supporting_event_ids"]) == 4

    # Raising min observations threshold to 5 must suppress the alert
    strict_engine = AlertEngine(
        config=AlertConfig(evaluation_timezone="UTC", loitering_min_observations=5)
    )
    strict_alerts = strict_engine.evaluate(tracked_events)
    assert not any(a["rule_name"] == "midnight_main_gate_loitering" for a in strict_alerts)


def test_asia_kolkata_midnight_window_2358_to_0020_with_utc_storage() -> None:
    """UTC-stored timestamps corresponding to 23:58-00:20 Asia/Kolkata must trigger midnight loitering."""
    utc_timestamps = [
        "2026-12-26T18:28:00+00:00",  # 23:58:00 IST
        "2026-12-26T18:36:00+00:00",  # 00:06:00 IST
        "2026-12-26T18:50:00+00:00",  # 00:20:00 IST
    ]
    frames = []
    telemetry = []
    for idx, ts in enumerate(utc_timestamps, start=1):
        frames.append(
            {
                "frame_id": f"FRM-IST-{idx}",
                "telemetry_id": f"TEL-IST-{idx}",
                "timestamp": ts,
                "drone_id": "SG-DRONE-01",
                "zone": "Main Gate",
                "frame_description": "Person loitering near Main Gate.",
                "detected_objects": [
                    {
                        "category": "person",
                        "label": "unknown_pedestrian",
                        "synthetic_entity_id": "SYN-PER-IST-01",
                        "attributes": {},
                        "confidence": 0.91,
                    }
                ],
                "activity": "person_loitering",
                "is_synthetic": True,
            }
        )
        telemetry.append(
            {
                "telemetry_id": f"TEL-IST-{idx}",
                "frame_id": f"FRM-IST-{idx}",
                "timestamp": ts,
                "drone_id": "SG-DRONE-01",
                "zone": "Main Gate",
                "latitude": 37.422,
                "longitude": -122.084,
                "altitude_m": 25.0,
                "battery_pct": 90.0,
            }
        )

    processed = EventProcessor().process_observations(frames, telemetry)
    tracked_events, _ = EntityTracker().track_events(processed["events"])

    # Default AlertConfig evaluates in Asia/Kolkata while storing UTC timestamps
    alerts = AlertEngine().evaluate(tracked_events)
    loitering = [a for a in alerts if a["rule_name"] == "midnight_main_gate_loitering"]
    assert len(loitering) == 1
    assert loitering[0]["timestamp"].endswith("+00:00")
    assert len(loitering[0]["supporting_event_ids"]) == 3


def test_repeated_daytime_vehicle_not_classified_as_threat_and_all_alerts_have_support(
    tmp_path: Path,
) -> None:
    """Repeated normal daytime vehicle observations must not be flagged as security threats."""
    frames = [
        {
            "frame_id": "FRM-DAY-V1",
            "telemetry_id": "TEL-DAY-V1",
            "timestamp": "2026-12-27T06:00:00+00:00",  # 11:30 IST
            "drone_id": "SG-DRONE-01",
            "zone": "Parking Lot",
            "frame_description": "White contractor pickup entering Parking Lot.",
            "detected_objects": [
                {
                    "category": "vehicle",
                    "label": "contractor_pickup",
                    "synthetic_entity_id": "SYN-VEH-CONT-01",
                    "attributes": {"color": "white"},
                    "confidence": 0.94,
                }
            ],
            "activity": "vehicle_entering",
            "is_synthetic": True,
        },
        {
            "frame_id": "FRM-DAY-V2",
            "telemetry_id": "TEL-DAY-V2",
            "timestamp": "2026-12-27T08:00:00+00:00",  # 13:30 IST
            "drone_id": "SG-DRONE-01",
            "zone": "Parking Lot",
            "frame_description": "White contractor pickup leaving Parking Lot.",
            "detected_objects": [
                {
                    "category": "vehicle",
                    "label": "contractor_pickup",
                    "synthetic_entity_id": "SYN-VEH-CONT-01",
                    "attributes": {"color": "white"},
                    "confidence": 0.95,
                }
            ],
            "activity": "vehicle_leaving",
            "is_synthetic": True,
        },
    ]
    telemetry = [
        {
            "telemetry_id": "TEL-DAY-V1",
            "frame_id": "FRM-DAY-V1",
            "timestamp": "2026-12-27T06:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Parking Lot",
            "latitude": 37.421,
            "longitude": -122.084,
            "altitude_m": 30.0,
            "battery_pct": 92.0,
        },
        {
            "telemetry_id": "TEL-DAY-V2",
            "frame_id": "FRM-DAY-V2",
            "timestamp": "2026-12-27T08:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "Parking Lot",
            "latitude": 37.421,
            "longitude": -122.084,
            "altitude_m": 30.0,
            "battery_pct": 88.0,
        },
    ]
    processed = EventProcessor().process_observations(frames, telemetry)
    tracked_events, _ = EntityTracker().track_events(processed["events"])
    day_alerts = AlertEngine().evaluate(tracked_events)
    assert day_alerts == []

    # Also verify every alert from the full dataset has non-empty supporting_event_ids
    # and unusual_vehicle_activity is classified as 'unusual_activity', not 'security_threat'
    db_path = tmp_path / "test_skyguard.db"
    _, _, _, full_alerts, _, _ = _run_full_pipeline_from_files(
        db_path, config=AlertConfig(evaluation_timezone="UTC")
    )
    assert len(full_alerts) >= 3
    for alert in full_alerts:
        assert len(alert["supporting_event_ids"]) >= 1
        if alert["rule_name"] == "unusual_vehicle_activity":
            assert alert["classification"] == "unusual_activity"


def test_database_idempotency_and_restart_persistence(tmp_path: Path) -> None:
    """Re-processing the same batch and restarting DB must not duplicate or wipe records."""
    db_path = tmp_path / "persist_skyguard.db"
    _run_full_pipeline_from_files(db_path)

    db_first = SkyguardDatabase(db_path=db_path)
    counts_first = db_first.get_table_counts()

    # Process the exact same observation batch a second time
    _run_full_pipeline_from_files(db_path)
    counts_second = db_first.get_table_counts()
    assert counts_second == counts_first

    # Simulate application restart by instantiating a fresh SkyguardDatabase handle
    db_restarted = SkyguardDatabase(db_path=db_path)
    counts_restarted = db_restarted.get_table_counts()
    assert counts_restarted == counts_first
    assert counts_restarted["events"] == 24


def test_no_false_loitering_alert_for_unrelated_people() -> None:
    """Multiple unrelated people at Main Gate around midnight must NOT trigger loitering."""
    timestamps = [
        "2026-12-26T23:50:00+00:00",
        "2026-12-27T00:02:00+00:00",
        "2026-12-27T00:15:00+00:00",
        "2026-12-27T00:25:00+00:00",
    ]
    frames = []
    telemetry = []
    for idx, ts in enumerate(timestamps, start=1):
        frames.append(
            {
                "frame_id": f"FRM-U{idx}",
                "telemetry_id": f"TEL-U{idx}",
                "timestamp": ts,
                "drone_id": "SG-DRONE-01",
                "zone": "Main Gate",
                "frame_description": "Person in dark jacket walking past Main Gate.",
                "detected_objects": [
                    {
                        "category": "person",
                        "label": "unknown_pedestrian",
                        "attributes": {"clothing": "dark_jacket"},
                        "confidence": 0.88,
                    }
                ],
                "activity": "person_walking",
                "is_synthetic": True,
            }
        )
        telemetry.append(
            {
                "telemetry_id": f"TEL-U{idx}",
                "frame_id": f"FRM-U{idx}",
                "timestamp": ts,
                "drone_id": "SG-DRONE-01",
                "zone": "Main Gate",
                "latitude": 37.422,
                "longitude": -122.084,
                "altitude_m": 25.0,
                "battery_pct": 90.0,
            }
        )

    processed = EventProcessor().process_observations(frames, telemetry)
    tracked_events, _ = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine().evaluate(tracked_events)

    assert not any(a["rule_name"] == "midnight_main_gate_loitering" for a in alerts)
    assert not any(a["rule_name"] == "restricted_zone_unidentified_person" for a in alerts)


def test_missing_telemetry_preserved_and_alerts_operationally() -> None:
    frames = [
        {
            "frame_id": "FRM-MISS-1",
            "telemetry_id": "TEL-MISS-1",
            "timestamp": "2026-12-27T04:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "East Fence",
            "frame_description": "Person near East Fence while telemetry link dropped.",
            "detected_objects": [
                {
                    "category": "person",
                    "label": "unknown_pedestrian",
                    "attributes": {},
                    "confidence": 0.85,
                }
            ],
            "activity": "person_walking",
            "is_synthetic": True,
        }
    ]
    processed = EventProcessor().process_observations(frames, telemetry_records=[])
    assert len(processed["events"]) == 1
    assert processed["events"][0]["telemetry_status"] == "missing"

    tracked_events, _ = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine().evaluate(tracked_events)

    op_alerts = [a for a in alerts if a["rule_name"] == "telemetry_operational_alert"]
    assert len(op_alerts) == 1
    assert "missing" in op_alerts[0]["description"]


def test_duplicate_frame_ids_and_timestamp_mismatch() -> None:
    frames = [
        {
            "frame_id": "FRM-DUP-1",
            "telemetry_id": "TEL-DUP-1",
            "timestamp": "2026-12-27T05:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "North Perimeter",
            "frame_description": "Routine sweep.",
            "detected_objects": [],
            "activity": "routine_patrol_clear",
            "is_synthetic": True,
        },
        {
            "frame_id": "FRM-DUP-1",
            "telemetry_id": "TEL-DUP-1",
            "timestamp": "2026-12-27T05:00:00+00:00",
            "drone_id": "SG-DRONE-01",
            "zone": "North Perimeter",
            "frame_description": "Duplicate frame.",
            "detected_objects": [],
            "activity": "routine_patrol_clear",
            "is_synthetic": True,
        },
    ]
    telemetry = [
        {
            "telemetry_id": "TEL-DUP-1",
            "frame_id": "FRM-DUP-1",
            "timestamp": "2026-12-27T05:02:00+00:00",  # 120s skew > 5s threshold
            "drone_id": "SG-DRONE-01",
            "zone": "North Perimeter",
            "latitude": 37.423,
            "longitude": -122.083,
            "altitude_m": 30.0,
            "battery_pct": 88.0,
        }
    ]

    processed = EventProcessor().process_observations(frames, telemetry)
    assert processed["duplicate_frame_ids"] == ["FRM-DUP-1"]
    assert len(processed["events"]) == 1
    assert processed["events"][0]["telemetry_status"] == "timestamp_mismatch"

    tracked_events, _ = EntityTracker().track_events(processed["events"])
    alerts = AlertEngine().evaluate(tracked_events)
    assert len(alerts) == 1
    assert alerts[0]["rule_name"] == "telemetry_operational_alert"
    assert "timestamp mismatch" in alerts[0]["description"]


def test_database_queries_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "test_skyguard.db"
    _, _, _, _, db, memory = _run_full_pipeline_from_files(
        db_path, config=AlertConfig(evaluation_timezone="UTC")
    )

    counts = db.get_table_counts()
    assert counts["frames"] == 24
    assert counts["telemetry"] == 24
    assert counts["events"] == 24
    assert counts["alerts"] >= 3

    # Query by zone, category, and timerange
    gate_events = memory.get_observations_by_zone("Main Gate")
    assert len(gate_events) >= 6

    vehicle_events = memory.get_observations_by_category("vehicle")
    assert len(vehicle_events) >= 8

    midnight_events = memory.get_observations_by_timerange(
        "2026-12-26T23:45:00+00:00", "2026-12-27T00:30:00+00:00"
    )
    assert len(midnight_events) == 6

    # Verify required indexes exist in SQLite
    with sqlite3.connect(db_path) as conn:
        index_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    expected_indexes = {
        "idx_events_timestamp",
        "idx_events_category",
        "idx_events_zone",
        "idx_events_track_id",
    }
    assert expected_indexes.issubset(index_names)
