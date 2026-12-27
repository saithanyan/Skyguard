"""SQLite persistence layer for SKYGUARD frames, telemetry, events, entities, and alerts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from config.settings import DB_PATH


class SkyguardDatabase:
    """Manages SQLite schema, indexes, and structured queries for SKYGUARD."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_schema(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    telemetry_id TEXT,
                    timestamp TEXT NOT NULL,
                    drone_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    frame_description TEXT NOT NULL,
                    detected_objects_json TEXT NOT NULL,
                    activity TEXT NOT NULL,
                    lighting TEXT,
                    is_synthetic INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS telemetry (
                    telemetry_id TEXT PRIMARY KEY,
                    frame_id TEXT,
                    timestamp TEXT NOT NULL,
                    drone_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    altitude_m REAL,
                    speed_mps REAL,
                    heading_deg INTEGER,
                    battery_pct REAL,
                    flight_mode TEXT,
                    signal_strength_dbm INTEGER,
                    is_synthetic INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS tracked_entities (
                    track_id TEXT PRIMARY KEY,
                    synthetic_entity_id TEXT,
                    tracking_mode TEXT NOT NULL,
                    object_category TEXT NOT NULL,
                    object_label TEXT NOT NULL,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    observation_count INTEGER NOT NULL,
                    zones_json TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    telemetry_id TEXT,
                    timestamp TEXT NOT NULL,
                    drone_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    object_category TEXT NOT NULL,
                    object_label TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    activity TEXT NOT NULL,
                    confidence REAL,
                    track_id TEXT,
                    tracking_mode TEXT NOT NULL,
                    telemetry_status TEXT NOT NULL,
                    description TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    rule_name TEXT NOT NULL,
                    classification TEXT NOT NULL DEFAULT 'unusual_activity',
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    supporting_event_ids_json TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS vision_observations (
                    vision_id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    clip_candidates_json TEXT NOT NULL,
                    top_matching_description TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    analysis_timestamp TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
                CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
                CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp);
                CREATE INDEX IF NOT EXISTS idx_telemetry_zone ON telemetry(zone);
                CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
                CREATE INDEX IF NOT EXISTS idx_events_category ON events(object_category);
                CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone);
                CREATE INDEX IF NOT EXISTS idx_events_track_id ON events(track_id);
                CREATE INDEX IF NOT EXISTS idx_tracked_entities_category ON tracked_entities(object_category);
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_zone ON alerts(zone);
                CREATE INDEX IF NOT EXISTS idx_vision_image_id ON vision_observations(image_id);
                CREATE INDEX IF NOT EXISTS idx_vision_timestamp ON vision_observations(analysis_timestamp);
                """
            )
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(alerts)").fetchall()
            }
            if "classification" not in cols:
                conn.execute(
                    "ALTER TABLE alerts ADD COLUMN classification TEXT NOT NULL DEFAULT 'unusual_activity'"
                )

    def clear_all(self) -> None:
        """Remove all rows from all tables (useful for clean test or session reloads)."""
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM alerts;
                DELETE FROM events;
                DELETE FROM tracked_entities;
                DELETE FROM telemetry;
                DELETE FROM frames;
                """
            )

    def upsert_frames(self, frames: list[dict[str, Any]]) -> None:
        """Insert or update raw simulated frame records."""
        rows = [
            (
                f["frame_id"],
                f.get("telemetry_id"),
                f["timestamp"],
                f["drone_id"],
                f["zone"],
                f.get("frame_description", ""),
                json.dumps(f.get("detected_objects", [])),
                f.get("activity", "unknown"),
                f.get("lighting"),
                int(bool(f.get("is_synthetic", True))),
            )
            for f in frames
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, telemetry_id, timestamp, drone_id, zone,
                    frame_description, detected_objects_json, activity, lighting, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_telemetry(self, telemetry_records: list[dict[str, Any]]) -> None:
        """Insert or update raw simulated telemetry records."""
        rows = [
            (
                t["telemetry_id"],
                t.get("frame_id"),
                t["timestamp"],
                t["drone_id"],
                t["zone"],
                t.get("latitude"),
                t.get("longitude"),
                t.get("altitude_m"),
                t.get("speed_mps"),
                t.get("heading_deg"),
                t.get("battery_pct"),
                t.get("flight_mode"),
                t.get("signal_strength_dbm"),
                int(bool(t.get("is_synthetic", True))),
            )
            for t in telemetry_records
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO telemetry (
                    telemetry_id, frame_id, timestamp, drone_id, zone,
                    latitude, longitude, altitude_m, speed_mps, heading_deg,
                    battery_pct, flight_mode, signal_strength_dbm, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_tracked_entities(self, entities: list[dict[str, Any]]) -> None:
        """Insert or update tracked entity summaries."""
        rows = [
            (
                e["track_id"],
                e.get("synthetic_entity_id"),
                e["tracking_mode"],
                e["object_category"],
                e["object_label"],
                e["first_seen"],
                e["last_seen"],
                e["observation_count"],
                json.dumps(e.get("zones", [])),
                int(bool(e.get("is_synthetic", True))),
            )
            for e in entities
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO tracked_entities (
                    track_id, synthetic_entity_id, tracking_mode, object_category,
                    object_label, first_seen, last_seen, observation_count, zones_json, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_events(self, events: list[dict[str, Any]]) -> None:
        """Insert or update structured security events."""
        rows = [
            (
                ev["event_id"],
                ev["frame_id"],
                ev.get("telemetry_id"),
                ev["timestamp"],
                ev["drone_id"],
                ev["zone"],
                ev["object_category"],
                ev["object_label"],
                json.dumps(ev.get("attributes", {})),
                ev["activity"],
                ev.get("confidence"),
                ev.get("track_id"),
                ev["tracking_mode"],
                ev["telemetry_status"],
                ev["description"],
                int(bool(ev.get("is_synthetic", True))),
            )
            for ev in events
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO events (
                    event_id, frame_id, telemetry_id, timestamp, drone_id, zone,
                    object_category, object_label, attributes_json, activity, confidence,
                    track_id, tracking_mode, telemetry_status, description, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def upsert_alerts(self, alerts: list[dict[str, Any]]) -> None:
        """Insert or update generated security and operational alerts."""
        rows = [
            (
                a["alert_id"],
                a["rule_name"],
                a.get("classification", "unusual_activity"),
                a["severity"],
                a["title"],
                a["description"],
                a["timestamp"],
                a["zone"],
                json.dumps(a.get("supporting_event_ids", [])),
                a["recommendation"],
                int(bool(a.get("is_synthetic", True))),
            )
            for a in alerts
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, rule_name, classification, severity, title, description,
                    timestamp, zone, supporting_event_ids_json, recommendation, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def query_events(
        self,
        start_time: str | None = None,
        end_time: str | None = None,
        zone: str | None = None,
        object_category: str | None = None,
        track_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query structured events by time range, zone, object category, or track ID."""
        clauses: list[str] = []
        params: list[Any] = []

        if start_time:
            clauses.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("timestamp <= ?")
            params.append(end_time)
        if zone:
            clauses.append("zone = ?")
            params.append(zone)
        if object_category:
            clauses.append("object_category = ?")
            params.append(object_category)
        if track_id:
            clauses.append("track_id = ?")
            params.append(track_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where_sql} ORDER BY timestamp ASC, event_id ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["attributes"] = json.loads(item.pop("attributes_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def query_tracked_entities(
        self,
        object_category: str | None = None,
        min_observations: int | None = None,
        confirmed_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Query tracked entities with optional category, count, and confirmation filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if object_category:
            clauses.append("object_category = ?")
            params.append(object_category)
        if min_observations is not None:
            clauses.append("observation_count >= ?")
            params.append(min_observations)
        if confirmed_only:
            clauses.append("tracking_mode = 'confirmed'")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM tracked_entities {where_sql} ORDER BY observation_count DESC, first_seen ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["zones"] = json.loads(item.pop("zones_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def query_alerts(
        self,
        severity: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query generated alerts with optional severity or zone filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if zone:
            clauses.append("zone = ?")
            params.append(zone)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts {where_sql} ORDER BY timestamp ASC, alert_id ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["supporting_event_ids"] = json.loads(item.pop("supporting_event_ids_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def upsert_vision_observation(self, obs: dict[str, Any]) -> None:
        """Insert or update a single vision observation record."""
        self.upsert_vision_observations([obs])

    def upsert_vision_observations(self, observations: list[dict[str, Any]]) -> None:
        """Insert or update vision observation records from BLIP + CLIP analysis."""
        rows = [
            (
                o["vision_id"],
                o["image_id"],
                o["image_path"],
                o["caption"],
                json.dumps(o.get("clip_candidates", [])),
                o["top_matching_description"],
                o["model_name"],
                o["analysis_timestamp"],
                int(bool(o.get("is_synthetic", False))),
            )
            for o in observations
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO vision_observations (
                    vision_id, image_id, image_path, caption, clip_candidates_json,
                    top_matching_description, model_name, analysis_timestamp, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def query_vision_observations(
        self,
        image_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query stored vision observations, optionally filtered by image_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if image_id:
            clauses.append("image_id = ?")
            params.append(image_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM vision_observations {where_sql} ORDER BY analysis_timestamp ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["clip_candidates"] = json.loads(item.pop("clip_candidates_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def get_table_counts(self) -> dict[str, int]:
        """Return row counts for all core tables."""
        tables = (
            "frames",
            "telemetry",
            "tracked_entities",
            "events",
            "alerts",
            "vision_observations",
        )
        counts: dict[str, int] = {}
        with self._connect() as conn:
            for table in tables:
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return counts
