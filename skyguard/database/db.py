"""SQLite and PostgreSQL persistence layer for SKYGUARD with mission isolation."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config.settings import DB_PATH, DEFAULT_MISSION_ID, get_configured_database_url

CORE_DATA_TABLES: tuple[str, ...] = (
    "frames",
    "telemetry",
    "tracked_entities",
    "events",
    "alerts",
    "vision_observations",
)


class MigrationError(Exception):
    """Raised when a SQLite schema migration or integrity verification fails."""


def _validate_mission_id(mission_id: str) -> str:
    if not isinstance(mission_id, str) or not mission_id.strip():
        raise ValueError("mission_id must be a non-empty string.")
    return mission_id.strip()


class SkyguardDatabase:
    """Manages SQLite/PostgreSQL schema, safe migrations, and mission-isolated queries."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        database_url: str | None = None,
        pg_connect: Callable[[str], Any] | None = None,
    ) -> None:
        resolved_pg_url = (database_url or "").strip() or (
            get_configured_database_url() if db_path is None else None
        )
        self.database_url: str | None = resolved_pg_url
        self.pg_connect = pg_connect
        self.backend: str = "postgres" if self.database_url else "sqlite"

        self.db_path = Path(db_path if db_path is not None else DB_PATH)
        if self.backend == "sqlite":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_backup_path: Path | None = None
        self.initialize_schema()

    def _connect(self, foreign_keys: bool = True) -> Any:
        if self.backend == "postgres":
            assert self.database_url is not None
            if self.pg_connect is not None:
                return self.pg_connect(self.database_url)
            import psycopg
            from psycopg.rows import dict_row

            return psycopg.connect(self.database_url, row_factory=dict_row)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        if foreign_keys:
            conn.execute("PRAGMA foreign_keys = ON;")
        else:
            conn.execute("PRAGMA foreign_keys = OFF;")
        return conn

    def _adapt_sql(self, sql: str) -> str:
        if self.backend == "postgres":
            return sql.replace("?", "%s")
        return sql

    def _exec(self, conn: Any, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        return conn.execute(self._adapt_sql(sql), params)

    def _execmany(self, conn: Any, sql: str, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        adapted = self._adapt_sql(sql)
        if self.backend == "postgres":
            with conn.cursor() as cur:
                cur.executemany(adapted, rows)
        else:
            conn.executemany(adapted, rows)

    def _upsert_sql(self, table: str, columns: list[str], pk: str) -> str:
        cols_csv = ", ".join(columns)
        placeholders = ", ".join("?" for _ in columns)
        if self.backend == "postgres":
            update_cols = [c for c in columns if c != pk]
            set_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
            return (
                f"INSERT INTO {table} ({cols_csv}) VALUES ({placeholders}) "
                f"ON CONFLICT ({pk}) DO UPDATE SET {set_clause}"
            )
        return f"INSERT OR REPLACE INTO {table} ({cols_csv}) VALUES ({placeholders})"

    @staticmethod
    def _scalar(row: Any, key: str = "cnt") -> Any:
        if row is None:
            return None
        if isinstance(row, dict):
            return row[key]
        try:
            return row[key]
        except (KeyError, IndexError, TypeError):
            return row[0]

    def create_backup(self, suffix: str | None = None) -> Path:
        """Create a consistent SQLite backup file and verify its integrity."""
        ts = suffix or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.db_path.with_name(f"{self.db_path.name}.bak.{ts}")
        with sqlite3.connect(self.db_path) as src, sqlite3.connect(backup_path) as dst:
            src.backup(dst)
        with sqlite3.connect(backup_path) as check_conn:
            integrity = check_conn.execute("PRAGMA integrity_check;").fetchone()[0]
            if integrity != "ok":
                raise MigrationError(f"Backup integrity check failed: {integrity}")
        self.last_backup_path = backup_path
        return backup_path

    def initialize_schema(self) -> None:
        """Create tables/indexes or safely migrate an existing pre-mission database."""
        if self.backend == "postgres":
            self._initialize_postgres_schema()
            return

        with self._connect(foreign_keys=False) as conn:
            existing_tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }

        needs_migration = False
        if existing_tables.intersection(CORE_DATA_TABLES) and "missions" not in existing_tables:
            needs_migration = True
        elif existing_tables.intersection(CORE_DATA_TABLES):
            with self._connect(foreign_keys=False) as conn:
                for tbl in existing_tables.intersection(CORE_DATA_TABLES):
                    cols = {
                        r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()
                    }
                    if "mission_id" not in cols:
                        needs_migration = True
                        break

        if needs_migration:
            self._migrate_existing_database()
        else:
            self._create_fresh_schema()

    def _create_fresh_schema(self) -> None:
        """Create full mission-aware schema on a new or already-migrated database."""
        with self._connect(foreign_keys=True) as conn:
            conn.executescript(self._full_ddl_sql())
            cols = {r[1] for r in conn.execute("PRAGMA table_info(missions)").fetchall()}
            if "location" not in cols:
                conn.execute("ALTER TABLE missions ADD COLUMN location TEXT NOT NULL DEFAULT ''")
            self._ensure_default_mission(conn)

    def _initialize_postgres_schema(self) -> None:
        """Create all 9 tables and indexes in PostgreSQL if not already present."""
        ddl_raw = (
            self._missions_ddl_sql()
            + "\n"
            + self._core_tables_ddl_sql().replace(" REAL", " DOUBLE PRECISION")
            + "\n"
            + self._indexes_ddl_sql()
        )
        statements = [s.strip() for s in ddl_raw.split(";") if s.strip()]
        with self._connect(foreign_keys=True) as conn:
            for stmt in statements:
                conn.execute(stmt)
            conn.execute(
                "ALTER TABLE missions ADD COLUMN IF NOT EXISTS location TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_default_mission(conn)
            conn.commit()

    def _migrate_existing_database(self) -> None:
        """Safely migrate a legacy database to include `missions` and `mission_id`."""
        backup_path = self.create_backup()
        pre_counts = self._read_raw_counts_any_tables()

        conn = self._connect(foreign_keys=False)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(self._missions_ddl_sql())
            self._ensure_default_mission(conn)

            # Ensure all 6 core tables exist before adding missing mission_id columns
            conn.executescript(self._core_tables_ddl_sql())

            for tbl in CORE_DATA_TABLES:
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "mission_id" not in cols:
                    conn.execute(
                        f"ALTER TABLE {tbl} ADD COLUMN mission_id TEXT NOT NULL "
                        f"DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id)"
                    )
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{tbl}_mission ON {tbl}(mission_id)"
                )

            # Also ensure alerts.classification exists for older DBs
            alert_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(alerts)").fetchall()
            }
            if "classification" not in alert_cols:
                conn.execute(
                    "ALTER TABLE alerts ADD COLUMN classification TEXT NOT NULL DEFAULT 'unusual_activity'"
                )

            conn.executescript(self._indexes_ddl_sql())
            self._refresh_mission_counts(conn, DEFAULT_MISSION_ID)
            conn.commit()
        except Exception as exc:
            conn.rollback()
            conn.close()
            shutil.copy2(backup_path, self.db_path)
            raise MigrationError(f"Migration failed and rolled back from backup: {exc}") from exc

        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
            integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            if fk_errors:
                raise MigrationError(f"Foreign key check failed: {fk_errors}")
            if integrity != "ok":
                raise MigrationError(f"Integrity check failed: {integrity}")

            post_counts = {
                tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                for tbl in CORE_DATA_TABLES
            }
            for tbl, old_cnt in pre_counts.items():
                if post_counts.get(tbl, 0) != old_cnt:
                    raise MigrationError(
                        f"Row count mismatch on {tbl}: expected {old_cnt}, got {post_counts.get(tbl)}"
                    )
        except Exception as exc:
            conn.close()
            shutil.copy2(backup_path, self.db_path)
            raise MigrationError(f"Post-migration verification failed; rolled back: {exc}") from exc
        finally:
            conn.close()

    def _read_raw_counts_any_tables(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._connect(foreign_keys=False) as conn:
            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for tbl in CORE_DATA_TABLES:
                if tbl in existing:
                    counts[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        return counts

    def _ensure_default_mission(self, conn: Any) -> None:
        sql = (
            """
            INSERT INTO missions (
                mission_id, name, description, source_type, status, is_synthetic, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (mission_id) DO NOTHING
            """
            if self.backend == "postgres"
            else """
            INSERT OR IGNORE INTO missions (
                mission_id, name, description, source_type, status, is_synthetic, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """
        )
        self._exec(
            conn,
            sql,
            (
                DEFAULT_MISSION_ID,
                "Baseline Perimeter Patrol Demo",
                "Synthetic 24-observation perimeter patrol and offline VisDrone evaluation samples.",
                "synthetic_demo",
                "ready",
                1,
                "2026-12-27T00:00:00+00:00",
            ),
        )

    def _refresh_mission_counts(self, conn: Any, mission_id: str) -> None:
        f_cnt = self._scalar(
            self._exec(conn, "SELECT COUNT(*) AS cnt FROM frames WHERE mission_id = ?", (mission_id,)).fetchone()
        )
        e_cnt = self._scalar(
            self._exec(conn, "SELECT COUNT(*) AS cnt FROM events WHERE mission_id = ?", (mission_id,)).fetchone()
        )
        a_cnt = self._scalar(
            self._exec(conn, "SELECT COUNT(*) AS cnt FROM alerts WHERE mission_id = ?", (mission_id,)).fetchone()
        )
        v_cnt = self._scalar(
            self._exec(conn, "SELECT COUNT(*) AS cnt FROM vision_observations WHERE mission_id = ?", (mission_id,)).fetchone()
        )
        self._exec(
            conn,
            """
            UPDATE missions
            SET frame_count = ?, event_count = ?, alert_count = ?, vision_count = ?
            WHERE mission_id = ?
            """,
            (f_cnt, e_cnt, a_cnt, v_cnt, mission_id),
        )

    @staticmethod
    def _missions_ddl_sql() -> str:
        return """
        CREATE TABLE IF NOT EXISTS missions (
            mission_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            location TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL,
            source_type TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ready',
            is_synthetic INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            frame_count INTEGER NOT NULL DEFAULT 0,
            event_count INTEGER NOT NULL DEFAULT 0,
            alert_count INTEGER NOT NULL DEFAULT 0,
            vision_count INTEGER NOT NULL DEFAULT 0
        );
        """

    @staticmethod
    def _core_tables_ddl_sql() -> str:
        return f"""
        CREATE TABLE IF NOT EXISTS frames (
            frame_id TEXT PRIMARY KEY,
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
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
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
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
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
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
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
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
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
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
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
            image_id TEXT NOT NULL,
            image_path TEXT NOT NULL,
            caption TEXT NOT NULL,
            clip_candidates_json TEXT NOT NULL,
            top_matching_description TEXT NOT NULL,
            model_name TEXT NOT NULL,
            analysis_timestamp TEXT NOT NULL,
            is_synthetic INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS video_evidence (
            video_id TEXT PRIMARY KEY,
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
            filename TEXT NOT NULL,
            file_sha256 TEXT NOT NULL,
            video_path TEXT NOT NULL,
            duration_sec REAL NOT NULL DEFAULT 0.0,
            duration_label TEXT NOT NULL DEFAULT '00:00',
            resolution TEXT NOT NULL DEFAULT '',
            fps REAL NOT NULL DEFAULT 0.0,
            frame_count INTEGER NOT NULL DEFAULT 0,
            time_span TEXT NOT NULL DEFAULT '',
            most_common_scene TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            frames_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS app_state (
            state_key TEXT PRIMARY KEY,
            state_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS video_detections (
            detection_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL REFERENCES video_evidence(video_id),
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
            frame_index INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            timestamp_label TEXT NOT NULL,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_json TEXT NOT NULL,
            image_width INTEGER NOT NULL,
            image_height INTEGER NOT NULL,
            track_id TEXT
        );
        CREATE TABLE IF NOT EXISTS video_tracks (
            track_record_id TEXT PRIMARY KEY,
            track_id TEXT NOT NULL,
            video_id TEXT NOT NULL REFERENCES video_evidence(video_id),
            mission_id TEXT NOT NULL DEFAULT '{DEFAULT_MISSION_ID}' REFERENCES missions(mission_id),
            class_name TEXT NOT NULL,
            tracking_mode TEXT NOT NULL DEFAULT 'visual_unverified',
            first_seen_sec REAL NOT NULL,
            first_seen_label TEXT NOT NULL,
            last_seen_sec REAL NOT NULL,
            last_seen_label TEXT NOT NULL,
            frame_count INTEGER NOT NULL,
            max_confidence REAL NOT NULL,
            avg_confidence REAL NOT NULL
        );
        """

    @staticmethod
    def _indexes_ddl_sql() -> str:
        return """
        CREATE INDEX IF NOT EXISTS idx_frames_mission ON frames(mission_id);
        CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
        CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
        CREATE INDEX IF NOT EXISTS idx_telemetry_mission ON telemetry(mission_id);
        CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp);
        CREATE INDEX IF NOT EXISTS idx_telemetry_zone ON telemetry(zone);
        CREATE INDEX IF NOT EXISTS idx_tracked_entities_mission ON tracked_entities(mission_id);
        CREATE INDEX IF NOT EXISTS idx_tracked_entities_category ON tracked_entities(object_category);
        CREATE INDEX IF NOT EXISTS idx_events_mission ON events(mission_id);
        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_events_category ON events(object_category);
        CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone);
        CREATE INDEX IF NOT EXISTS idx_events_track_id ON events(track_id);
        CREATE INDEX IF NOT EXISTS idx_alerts_mission ON alerts(mission_id);
        CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
        CREATE INDEX IF NOT EXISTS idx_alerts_zone ON alerts(zone);
        CREATE INDEX IF NOT EXISTS idx_vision_mission ON vision_observations(mission_id);
        CREATE INDEX IF NOT EXISTS idx_vision_image_id ON vision_observations(image_id);
        CREATE INDEX IF NOT EXISTS idx_vision_timestamp ON vision_observations(analysis_timestamp);
        CREATE INDEX IF NOT EXISTS idx_video_evidence_mission ON video_evidence(mission_id);
        CREATE INDEX IF NOT EXISTS idx_video_evidence_sha ON video_evidence(mission_id, file_sha256);
        CREATE INDEX IF NOT EXISTS idx_video_detections_mission ON video_detections(mission_id, video_id);
        CREATE INDEX IF NOT EXISTS idx_video_tracks_mission ON video_tracks(mission_id, video_id);
        """

    def _full_ddl_sql(self) -> str:
        return self._missions_ddl_sql() + self._core_tables_ddl_sql() + self._indexes_ddl_sql()

    # ------------------------------------------------------------------
    # Administrative Mission Management (explicit cross-mission methods)
    # ------------------------------------------------------------------

    def create_mission(
        self,
        mission_id: str,
        name: str,
        description: str,
        source_type: str,
        status: str = "processing",
        is_synthetic: bool = True,
        location: str = "",
    ) -> None:
        """Create or update a mission record."""
        mid = _validate_mission_id(mission_id)
        sql = self._upsert_sql(
            "missions",
            ["mission_id", "name", "location", "description", "source_type", "status", "is_synthetic", "created_at"],
            "mission_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._exec(
                conn,
                sql,
                (
                    mid,
                    name,
                    location,
                    description,
                    source_type,
                    status,
                    int(bool(is_synthetic)),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def create_operator_mission(
        self,
        name: str,
        location: str,
        description: str = "",
        is_synthetic: bool = False,
    ) -> dict[str, Any]:
        """Validate, create, and return a new operator-created mission in the database."""
        clean_name = (name or "").strip()
        clean_location = (location or "").strip()
        clean_desc = (description or "").strip()
        if not clean_name:
            raise ValueError("Mission name is required.")
        if not clean_location:
            raise ValueError("Property / location is required.")

        with self._connect(foreign_keys=True) as conn:
            dup = self._exec(
                conn,
                "SELECT 1 AS ok FROM missions WHERE LOWER(TRIM(name)) = LOWER(?)",
                (clean_name,),
            ).fetchone()
            if dup is not None:
                raise ValueError(f"A mission named '{clean_name}' already exists.")

            mission_id = f"msn-{uuid.uuid4().hex[:8]}"
            while self._exec(conn, "SELECT 1 AS ok FROM missions WHERE mission_id = ?", (mission_id,)).fetchone() is not None:
                mission_id = f"msn-{uuid.uuid4().hex[:8]}"

            self._exec(
                conn,
                """
                INSERT INTO missions (
                    mission_id, name, location, description, source_type, status, is_synthetic, created_at
                ) VALUES (?, ?, ?, ?, 'operator_workspace', 'ready', ?, ?)
                """,
                (
                    mission_id,
                    clean_name,
                    clean_location,
                    clean_desc or f"Drone security mission at {clean_location}.",
                    int(bool(is_synthetic)),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        created = self.get_mission(mission_id)
        assert created is not None
        return created

    def update_mission_status(self, mission_id: str, status: str) -> None:
        """Update mission status and refresh its stored record counts."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            self._exec(
                conn,
                "UPDATE missions SET status = ? WHERE mission_id = ?",
                (status, mid),
            )
            self._refresh_mission_counts(conn, mid)

    def persist_mission_bundle(
        self,
        mission_id: str,
        name: str,
        description: str,
        source_type: str,
        is_synthetic: bool,
        frames: list[dict[str, Any]],
        telemetry: list[dict[str, Any]],
        tracked_entities: list[dict[str, Any]],
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        vision_observations: list[dict[str, Any]],
        location: str = "",
    ) -> None:
        """Stage 3: Persist mission (`status='processing'`) and all records in one atomic transaction."""
        mid = _validate_mission_id(mission_id)
        conn = self._connect(foreign_keys=True)
        try:
            if self.backend == "sqlite":
                conn.execute("BEGIN IMMEDIATE;")
            self._exec(
                conn,
                self._upsert_sql(
                    "missions",
                    ["mission_id", "name", "location", "description", "source_type", "status", "is_synthetic", "created_at"],
                    "mission_id",
                ),
                (
                    mid,
                    name,
                    location,
                    description,
                    source_type,
                    "processing",
                    int(bool(is_synthetic)),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            if frames:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "frames",
                        ["frame_id", "mission_id", "telemetry_id", "timestamp", "drone_id", "zone", "frame_description", "detected_objects_json", "activity", "lighting", "is_synthetic"],
                        "frame_id",
                    ),
                    [
                        (
                            f["frame_id"], mid, f.get("telemetry_id"), f["timestamp"], f["drone_id"],
                            f["zone"], f.get("frame_description", ""),
                            json.dumps(f.get("detected_objects", [])), f.get("activity", "unknown"),
                            f.get("lighting"), int(bool(f.get("is_synthetic", True))),
                        )
                        for f in frames
                    ],
                )
            if telemetry:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "telemetry",
                        ["telemetry_id", "mission_id", "frame_id", "timestamp", "drone_id", "zone", "latitude", "longitude", "altitude_m", "speed_mps", "heading_deg", "battery_pct", "flight_mode", "signal_strength_dbm", "is_synthetic"],
                        "telemetry_id",
                    ),
                    [
                        (
                            t["telemetry_id"], mid, t.get("frame_id"), t["timestamp"], t["drone_id"],
                            t["zone"], t.get("latitude"), t.get("longitude"), t.get("altitude_m"),
                            t.get("speed_mps"), t.get("heading_deg"), t.get("battery_pct"),
                            t.get("flight_mode"), t.get("signal_strength_dbm"),
                            int(bool(t.get("is_synthetic", True))),
                        )
                        for t in telemetry
                    ],
                )
            if tracked_entities:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "tracked_entities",
                        ["track_id", "mission_id", "synthetic_entity_id", "tracking_mode", "object_category", "object_label", "first_seen", "last_seen", "observation_count", "zones_json", "is_synthetic"],
                        "track_id",
                    ),
                    [
                        (
                            e["track_id"], mid, e.get("synthetic_entity_id"), e["tracking_mode"],
                            e["object_category"], e["object_label"], e["first_seen"], e["last_seen"],
                            e["observation_count"], json.dumps(e.get("zones", [])),
                            int(bool(e.get("is_synthetic", True))),
                        )
                        for e in tracked_entities
                    ],
                )
            if events:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "events",
                        ["event_id", "mission_id", "frame_id", "telemetry_id", "timestamp", "drone_id", "zone", "object_category", "object_label", "attributes_json", "activity", "confidence", "track_id", "tracking_mode", "telemetry_status", "description", "is_synthetic"],
                        "event_id",
                    ),
                    [
                        (
                            ev["event_id"], mid, ev["frame_id"], ev.get("telemetry_id"),
                            ev["timestamp"], ev["drone_id"], ev["zone"], ev["object_category"],
                            ev["object_label"], json.dumps(ev.get("attributes", {})),
                            ev["activity"], ev.get("confidence"), ev.get("track_id"),
                            ev["tracking_mode"], ev["telemetry_status"], ev["description"],
                            int(bool(ev.get("is_synthetic", True))),
                        )
                        for ev in events
                    ],
                )
            if alerts:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "alerts",
                        ["alert_id", "mission_id", "rule_name", "classification", "severity", "title", "description", "timestamp", "zone", "supporting_event_ids_json", "recommendation", "is_synthetic"],
                        "alert_id",
                    ),
                    [
                        (
                            a["alert_id"], mid, a["rule_name"],
                            a.get("classification", "unusual_activity"), a["severity"], a["title"],
                            a["description"], a["timestamp"], a["zone"],
                            json.dumps(a.get("supporting_event_ids", [])), a["recommendation"],
                            int(bool(a.get("is_synthetic", True))),
                        )
                        for a in alerts
                    ],
                )
            if vision_observations:
                self._execmany(
                    conn,
                    self._upsert_sql(
                        "vision_observations",
                        ["vision_id", "mission_id", "image_id", "image_path", "caption", "clip_candidates_json", "top_matching_description", "model_name", "analysis_timestamp", "is_synthetic"],
                        "vision_id",
                    ),
                    [
                        (
                            o["vision_id"], mid, o["image_id"], o["image_path"], o["caption"],
                            json.dumps(o.get("clip_candidates", [])),
                            o["top_matching_description"], o["model_name"],
                            o["analysis_timestamp"], int(bool(o.get("is_synthetic", False))),
                        )
                        for o in vision_observations
                    ],
                )
            self._refresh_mission_counts(conn, mid)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_mission(self, mission_id: str) -> dict[str, Any] | None:
        """Retrieve a single mission record by mission_id, or None if not found."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            row = self._exec(
                conn, "SELECT * FROM missions WHERE mission_id = ?", (mid,)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["is_synthetic"] = bool(item["is_synthetic"])
        return item

    def list_missions(self) -> list[dict[str, Any]]:
        """Administrative query: list all registered missions."""
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(
                conn, "SELECT * FROM missions ORDER BY created_at ASC, mission_id ASC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def get_admin_mission_comparison(self) -> list[dict[str, Any]]:
        """Administrative query: return per-mission summary counts across all missions."""
        return self.list_missions()

    def clear_all(self, mission_id: str | None = None) -> None:
        """Remove rows from all data tables (scoped to `mission_id` if provided)."""
        with self._connect(foreign_keys=True) as conn:
            if mission_id is not None:
                mid = _validate_mission_id(mission_id)
                self._exec(conn, "DELETE FROM video_detections WHERE mission_id = ?", (mid,))
                self._exec(conn, "DELETE FROM video_tracks WHERE mission_id = ?", (mid,))
                self._exec(conn, "DELETE FROM video_evidence WHERE mission_id = ?", (mid,))
                for tbl in CORE_DATA_TABLES:
                    self._exec(conn, f"DELETE FROM {tbl} WHERE mission_id = ?", (mid,))
                self._refresh_mission_counts(conn, mid)
            else:
                for tbl in ("video_detections", "video_tracks", "video_evidence", *reversed(CORE_DATA_TABLES)):
                    self._exec(conn, f"DELETE FROM {tbl}")
                for row in self._exec(conn, "SELECT mission_id FROM missions").fetchall():
                    self._refresh_mission_counts(conn, dict(row)["mission_id"])

    def append_mission_bundle(
        self,
        mission_id: str,
        frames: list[dict[str, Any]],
        telemetry: list[dict[str, Any]],
        tracked_entities: list[dict[str, Any]],
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        vision_observations: list[dict[str, Any]],
    ) -> None:
        """Append validated dataset records to an existing mission in one atomic transaction."""
        mid = _validate_mission_id(mission_id)
        if self.get_mission(mid) is None:
            raise ValueError(f"Mission '{mid}' does not exist.")
        if frames:
            self.upsert_frames(frames, mission_id=mid)
        if telemetry:
            self.upsert_telemetry(telemetry, mission_id=mid)
        if tracked_entities:
            self.upsert_tracked_entities(tracked_entities, mission_id=mid)
        if events:
            self.upsert_events(events, mission_id=mid)
        if alerts:
            self.upsert_alerts(alerts, mission_id=mid)
        if vision_observations:
            self.upsert_vision_observations(vision_observations, mission_id=mid)

    def upsert_video_evidence(self, record: dict[str, Any], mission_id: str) -> None:
        """Persist a video evidence analysis record for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        sql = self._upsert_sql(
            "video_evidence",
            ["video_id", "mission_id", "filename", "file_sha256", "video_path", "duration_sec", "duration_label", "resolution", "fps", "frame_count", "time_span", "most_common_scene", "summary", "frames_json", "created_at"],
            "video_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._exec(
                conn,
                sql,
                (
                    record["video_id"],
                    mid,
                    record["filename"],
                    record["file_sha256"],
                    record["video_path"],
                    float(record.get("duration_sec", 0.0)),
                    record.get("duration_label", "00:00"),
                    record.get("resolution", ""),
                    float(record.get("fps", 0.0)),
                    int(record.get("frame_count", 0)),
                    record.get("time_span", ""),
                    record.get("most_common_scene", ""),
                    record.get("summary", ""),
                    json.dumps(record.get("frames_meta", [])),
                    record.get("created_at") or datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get_app_state(self, key: str) -> str | None:
        """Retrieve a persisted application state value by key."""
        with self._connect(foreign_keys=True) as conn:
            row = self._exec(
                conn, "SELECT state_value FROM app_state WHERE state_key = ?", (key,)
            ).fetchone()
        return dict(row)["state_value"] if row is not None else None

    def set_app_state(self, key: str, value: str) -> None:
        """Persist an application state key-value pair in the database."""
        sql = self._upsert_sql("app_state", ["state_key", "state_value", "updated_at"], "state_key")
        with self._connect(foreign_keys=True) as conn:
            self._exec(
                conn,
                sql,
                (key, value, datetime.now(timezone.utc).isoformat()),
            )

    def has_video_sha256(self, mission_id: str, file_sha256: str) -> bool:
        """Return True if a video with `file_sha256` already exists in `mission_id`."""
        return self.get_video_by_sha256(mission_id=mission_id, file_sha256=file_sha256) is not None

    def get_video_by_sha256(self, mission_id: str, file_sha256: str) -> dict[str, Any] | None:
        """Return persisted video evidence matching `file_sha256` in `mission_id`, or None."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            row = self._exec(
                conn,
                "SELECT * FROM video_evidence WHERE mission_id = ? AND file_sha256 = ? LIMIT 1",
                (mid, file_sha256),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["frames_meta"] = json.loads(item.pop("frames_json", "[]"))
        return item

    def query_video_evidence(self, mission_id: str) -> list[dict[str, Any]]:
        """Retrieve persisted video evidence records for an explicit mission (newest first)."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(
                conn,
                "SELECT * FROM video_evidence WHERE mission_id = ? ORDER BY created_at DESC, video_id DESC",
                (mid,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["frames_meta"] = json.loads(item.pop("frames_json", "[]"))
            results.append(item)
        return results

    def delete_video_evidence(self, mission_id: str, video_id: str | None = None) -> None:
        """Delete persisted video evidence (and its video_visual mission records) for `mission_id`."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            if video_id is not None:
                prefix = f"{video_id}-%"
                self._exec(conn, "DELETE FROM events WHERE mission_id = ? AND event_id LIKE ?", (mid, prefix))
                self._exec(conn, "DELETE FROM frames WHERE mission_id = ? AND frame_id LIKE ?", (mid, prefix))
                self._exec(conn, "DELETE FROM tracked_entities WHERE mission_id = ? AND track_id LIKE ?", (mid, prefix))
                self._exec(
                    conn,
                    "DELETE FROM video_detections WHERE mission_id = ? AND video_id = ?",
                    (mid, video_id),
                )
                self._exec(
                    conn,
                    "DELETE FROM video_tracks WHERE mission_id = ? AND video_id = ?",
                    (mid, video_id),
                )
                self._exec(
                    conn,
                    "DELETE FROM video_evidence WHERE mission_id = ? AND video_id = ?",
                    (mid, video_id),
                )
            else:
                self._exec(conn, "DELETE FROM events WHERE mission_id = ? AND telemetry_status = 'video_visual'", (mid,))
                self._exec(conn, "DELETE FROM frames WHERE mission_id = ? AND frame_id LIKE 'VID-%'", (mid,))
                self._exec(conn, "DELETE FROM tracked_entities WHERE mission_id = ? AND tracking_mode = 'visual_unverified'", (mid,))
                self._exec(conn, "DELETE FROM video_detections WHERE mission_id = ?", (mid,))
                self._exec(conn, "DELETE FROM video_tracks WHERE mission_id = ?", (mid,))
                self._exec(conn, "DELETE FROM video_evidence WHERE mission_id = ?", (mid,))
            self._refresh_mission_counts(conn, mid)

    def upsert_video_detections_and_tracks(
        self,
        mission_id: str,
        video_id: str,
        detections: list[dict[str, Any]],
        tracks: list[dict[str, Any]],
    ) -> None:
        """Persist per-frame YOLO detections and visual_unverified tracks for a video."""
        mid = _validate_mission_id(mission_id)
        with self._connect(foreign_keys=True) as conn:
            if detections:
                det_sql = self._upsert_sql(
                    "video_detections",
                    ["detection_id", "video_id", "mission_id", "frame_index", "timestamp_sec", "timestamp_label", "class_name", "confidence", "bbox_json", "image_width", "image_height", "track_id"],
                    "detection_id",
                )
                self._execmany(
                    conn,
                    det_sql,
                    [
                        (
                            f"{video_id}-F{d['frame_index']}-D{idx:03d}",
                            video_id,
                            mid,
                            int(d["frame_index"]),
                            float(d["timestamp_sec"]),
                            str(d["timestamp_label"]),
                            str(d["class_name"]),
                            float(d["confidence"]),
                            json.dumps(d["bbox"]),
                            int(d["image_width"]),
                            int(d["image_height"]),
                            d.get("track_id"),
                        )
                        for idx, d in enumerate(detections, start=1)
                    ],
                )
            if tracks:
                trk_sql = self._upsert_sql(
                    "video_tracks",
                    ["track_record_id", "track_id", "video_id", "mission_id", "class_name", "tracking_mode", "first_seen_sec", "first_seen_label", "last_seen_sec", "last_seen_label", "frame_count", "max_confidence", "avg_confidence"],
                    "track_record_id",
                )
                self._execmany(
                    conn,
                    trk_sql,
                    [
                        (
                            f"{video_id}-{t['track_id']}",
                            str(t["track_id"]),
                            video_id,
                            mid,
                            str(t["class_name"]),
                            str(t.get("tracking_mode", "visual_unverified")),
                            float(t["first_seen_sec"]),
                            str(t["first_seen_label"]),
                            float(t["last_seen_sec"]),
                            str(t["last_seen_label"]),
                            int(t["frame_count"]),
                            float(t["max_confidence"]),
                            float(t["avg_confidence"]),
                        )
                        for t in tracks
                    ],
                )

    def query_video_detections(
        self,
        mission_id: str,
        video_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve persisted YOLO detections scoped to `mission_id` (and optionally `video_id`)."""
        mid = _validate_mission_id(mission_id)
        sql = "SELECT * FROM video_detections WHERE mission_id = ?"
        params: list[Any] = [mid]
        if video_id is not None:
            sql += " AND video_id = ?"
            params.append(video_id)
        sql += " ORDER BY frame_index ASC, detection_id ASC"
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["bbox"] = json.loads(item.pop("bbox_json", "[]"))
            results.append(item)
        return results

    def query_video_tracks(
        self,
        mission_id: str,
        video_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve persisted visual_unverified tracks scoped to `mission_id`."""
        mid = _validate_mission_id(mission_id)
        sql = "SELECT * FROM video_tracks WHERE mission_id = ?"
        params: list[Any] = [mid]
        if video_id is not None:
            sql += " AND video_id = ?"
            params.append(video_id)
        sql += " ORDER BY first_seen_sec ASC, track_id ASC"
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Mission-Isolated Upserts & Queries
    # ------------------------------------------------------------------

    def upsert_frames(
        self,
        frames: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update frame records for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                f["frame_id"],
                mid,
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
        sql = self._upsert_sql(
            "frames",
            ["frame_id", "mission_id", "telemetry_id", "timestamp", "drone_id", "zone", "frame_description", "detected_objects_json", "activity", "lighting", "is_synthetic"],
            "frame_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)
            self._refresh_mission_counts(conn, mid)

    def upsert_telemetry(
        self,
        telemetry_records: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update telemetry records for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                t["telemetry_id"],
                mid,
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
        sql = self._upsert_sql(
            "telemetry",
            ["telemetry_id", "mission_id", "frame_id", "timestamp", "drone_id", "zone", "latitude", "longitude", "altitude_m", "speed_mps", "heading_deg", "battery_pct", "flight_mode", "signal_strength_dbm", "is_synthetic"],
            "telemetry_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)

    def upsert_tracked_entities(
        self,
        entities: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update tracked entity summaries for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                e["track_id"],
                mid,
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
        sql = self._upsert_sql(
            "tracked_entities",
            ["track_id", "mission_id", "synthetic_entity_id", "tracking_mode", "object_category", "object_label", "first_seen", "last_seen", "observation_count", "zones_json", "is_synthetic"],
            "track_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)

    def upsert_events(
        self,
        events: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update structured security events for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                ev["event_id"],
                mid,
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
        sql = self._upsert_sql(
            "events",
            ["event_id", "mission_id", "frame_id", "telemetry_id", "timestamp", "drone_id", "zone", "object_category", "object_label", "attributes_json", "activity", "confidence", "track_id", "tracking_mode", "telemetry_status", "description", "is_synthetic"],
            "event_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)
            self._refresh_mission_counts(conn, mid)

    def upsert_alerts(
        self,
        alerts: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update generated alerts for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                a["alert_id"],
                mid,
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
        sql = self._upsert_sql(
            "alerts",
            ["alert_id", "mission_id", "rule_name", "classification", "severity", "title", "description", "timestamp", "zone", "supporting_event_ids_json", "recommendation", "is_synthetic"],
            "alert_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)
            self._refresh_mission_counts(conn, mid)

    def upsert_vision_observation(
        self,
        obs: dict[str, Any],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update a single vision observation record for an explicit mission."""
        self.upsert_vision_observations([obs], mission_id=mission_id)

    def upsert_vision_observations(
        self,
        observations: list[dict[str, Any]],
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        """Insert or update vision observation records for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        rows = [
            (
                o["vision_id"],
                mid,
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
        sql = self._upsert_sql(
            "vision_observations",
            ["vision_id", "mission_id", "image_id", "image_path", "caption", "clip_candidates_json", "top_matching_description", "model_name", "analysis_timestamp", "is_synthetic"],
            "vision_id",
        )
        with self._connect(foreign_keys=True) as conn:
            self._execmany(conn, sql, rows)
            self._refresh_mission_counts(conn, mid)

    def query_telemetry(
        self,
        frame_id: str | None = None,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> list[dict[str, Any]]:
        """Query stored telemetry records for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        clauses: list[str] = ["mission_id = ?"]
        params: list[Any] = [mid]
        if frame_id:
            clauses.append("frame_id = ?")
            params.append(frame_id)

        sql = (
            f"SELECT * FROM telemetry WHERE {' AND '.join(clauses)} "
            f"ORDER BY timestamp ASC, telemetry_id ASC"
        )
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def query_events(
        self,
        start_time: str | None = None,
        end_time: str | None = None,
        zone: str | None = None,
        object_category: str | None = None,
        track_id: str | None = None,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> list[dict[str, Any]]:
        """Query structured events for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        clauses: list[str] = ["mission_id = ?"]
        params: list[Any] = [mid]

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

        sql = (
            f"SELECT * FROM events WHERE {' AND '.join(clauses)} "
            f"ORDER BY timestamp ASC, event_id ASC"
        )
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()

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
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> list[dict[str, Any]]:
        """Query tracked entities for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        clauses: list[str] = ["mission_id = ?"]
        params: list[Any] = [mid]

        if object_category:
            clauses.append("object_category = ?")
            params.append(object_category)
        if min_observations is not None:
            clauses.append("observation_count >= ?")
            params.append(min_observations)
        if confirmed_only:
            clauses.append("tracking_mode = 'confirmed'")

        sql = (
            f"SELECT * FROM tracked_entities WHERE {' AND '.join(clauses)} "
            f"ORDER BY observation_count DESC, first_seen ASC"
        )
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()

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
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> list[dict[str, Any]]:
        """Query generated alerts for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        clauses: list[str] = ["mission_id = ?"]
        params: list[Any] = [mid]

        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if zone:
            clauses.append("zone = ?")
            params.append(zone)

        sql = (
            f"SELECT * FROM alerts WHERE {' AND '.join(clauses)} "
            f"ORDER BY timestamp ASC, alert_id ASC"
        )
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["supporting_event_ids"] = json.loads(item.pop("supporting_event_ids_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def query_vision_observations(
        self,
        image_id: str | None = None,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> list[dict[str, Any]]:
        """Query stored vision observations for an explicit mission."""
        mid = _validate_mission_id(mission_id)
        clauses: list[str] = ["mission_id = ?"]
        params: list[Any] = [mid]
        if image_id:
            clauses.append("image_id = ?")
            params.append(image_id)

        sql = (
            f"SELECT * FROM vision_observations WHERE {' AND '.join(clauses)} "
            f"ORDER BY analysis_timestamp ASC"
        )
        with self._connect(foreign_keys=True) as conn:
            rows = self._exec(conn, sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["clip_candidates"] = json.loads(item.pop("clip_candidates_json"))
            item["is_synthetic"] = bool(item["is_synthetic"])
            results.append(item)
        return results

    def get_table_counts(
        self,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> dict[str, int]:
        """Return row counts for all six core tables scoped to `mission_id`."""
        mid = _validate_mission_id(mission_id)
        counts: dict[str, int] = {}
        with self._connect(foreign_keys=True) as conn:
            for table in CORE_DATA_TABLES:
                row = self._exec(
                    conn, f"SELECT COUNT(*) AS cnt FROM {table} WHERE mission_id = ?", (mid,)
                ).fetchone()
                counts[table] = int(self._scalar(row, "cnt") or 0)
        return counts
