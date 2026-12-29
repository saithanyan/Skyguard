"""Phase 1 Cloud Migration tests: PostgreSQL backend selection, DDL, SQL adaptation, and upserts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_MISSION_ID, get_configured_database_url
from dashboard.page_runner import get_database
from database.db import CORE_DATA_TABLES, SkyguardDatabase


class _FakePgCursor:
    def __init__(self, conn: "_FakePgConnection") -> None:
        self.conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> "_FakePgCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        for params in seq_of_params:
            self.conn.execute(sql, params)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakePgConnection:
    """Minimal psycopg-compatible dict_row connection recorder for unit tests."""

    def __init__(self, recorded_sql: list[tuple[str, Any]]) -> None:
        self.recorded_sql = recorded_sql
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "_FakePgConnection":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type:
            self.rollback()
        else:
            self.commit()

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self)

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _FakePgCursor:
        # Enforce PostgreSQL rules: no SQLite-only syntax allowed
        upper = sql.upper()
        assert "PRAGMA" not in upper, f"Unexpected SQLite PRAGMA in Postgres SQL: {sql}"
        assert "INSERT OR REPLACE" not in upper, f"Unexpected SQLite INSERT OR REPLACE: {sql}"
        assert "INSERT OR IGNORE" not in upper, f"Unexpected SQLite INSERT OR IGNORE: {sql}"
        assert "BEGIN IMMEDIATE" not in upper, f"Unexpected SQLite BEGIN IMMEDIATE: {sql}"
        assert "?" not in sql, f"Unconverted '?' placeholder in Postgres SQL: {sql}"

        self.recorded_sql.append((sql.strip(), tuple(params)))
        cur = _FakePgCursor(self)

        if "SELECT COUNT(*) AS CNT" in upper:
            cur._rows = [{"cnt": 0}]
        elif "SELECT * FROM MISSIONS WHERE MISSION_ID" in upper:
            cur._rows = [
                {
                    "mission_id": params[0] if params else DEFAULT_MISSION_ID,
                    "name": "Cloud Test Mission",
                    "location": "North Gate",
                    "description": "Test",
                    "source_type": "operator_workspace",
                    "status": "ready",
                    "is_synthetic": 0,
                    "created_at": "2026-12-29T00:00:00+00:00",
                    "frame_count": 0,
                    "event_count": 0,
                    "alert_count": 0,
                    "vision_count": 0,
                }
            ]
        elif "SELECT * FROM MISSIONS ORDER BY" in upper:
            cur._rows = []
        elif "SELECT STATE_VALUE FROM APP_STATE" in upper:
            cur._rows = [{"state_value": "msn-cloud-1"}]
        elif "SELECT * FROM VIDEO_EVIDENCE" in upper:
            cur._rows = [
                {
                    "video_id": "VID-PG1",
                    "mission_id": params[0],
                    "filename": "clip.mp4",
                    "file_sha256": "abc123",
                    "video_path": "missions/m1/clip.mp4",
                    "duration_sec": 2.0,
                    "duration_label": "00:02",
                    "resolution": "320x240",
                    "fps": 5.0,
                    "frame_count": 2,
                    "time_span": "00:00 – 00:01",
                    "most_common_scene": "road",
                    "summary": "Summary",
                    "frames_json": "[]",
                    "created_at": "2026-12-29T00:00:00+00:00",
                }
            ]
        return cur

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        return None


def test_backend_selection_and_configuration(tmp_path: Path, monkeypatch) -> None:
    # 1. Default without SKYGUARD_DATABASE_URL -> SQLite
    monkeypatch.delenv("SKYGUARD_DATABASE_URL", raising=False)
    monkeypatch.delenv("SKYGUARD_DB_PATH", raising=False)
    assert get_configured_database_url() is None

    db_sqlite = SkyguardDatabase(db_path=tmp_path / "local.db")
    assert db_sqlite.backend == "sqlite"

    # 2. Explicit db_path stays SQLite even when SKYGUARD_DATABASE_URL is set
    monkeypatch.setenv("SKYGUARD_DATABASE_URL", "postgresql://user:pass@localhost:5432/postgres")
    assert get_configured_database_url() == "postgresql://user:pass@localhost:5432/postgres"
    db_explicit_sqlite = SkyguardDatabase(db_path=tmp_path / "explicit.db")
    assert db_explicit_sqlite.backend == "sqlite"

    # 3. Injecting pg_connect selects Postgres backend cleanly
    recorded: list[tuple[str, Any]] = []
    db_pg = SkyguardDatabase(
        database_url="postgresql://user:pass@localhost:5432/postgres",
        pg_connect=lambda _url: _FakePgConnection(recorded),
    )
    assert db_pg.backend == "postgres"


def test_postgres_schema_initialization_and_all_nine_tables() -> None:
    recorded: list[tuple[str, Any]] = []
    db = SkyguardDatabase(
        database_url="postgresql://user:pass@localhost:5432/postgres",
        pg_connect=lambda _url: _FakePgConnection(recorded),
    )

    ddl_joined = "\n".join(sql for sql, _ in recorded)
    expected_tables = ("missions", *CORE_DATA_TABLES, "video_evidence", "app_state")
    for tbl in expected_tables:
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in ddl_joined
    assert "DOUBLE PRECISION" in ddl_joined
    assert "ON CONFLICT (mission_id) DO NOTHING" in ddl_joined
    assert "ALTER TABLE missions ADD COLUMN IF NOT EXISTS location" in ddl_joined


def test_postgres_upserts_queries_and_transactions() -> None:
    recorded: list[tuple[str, Any]] = []
    db = SkyguardDatabase(
        database_url="postgresql://user:pass@localhost:5432/postgres",
        pg_connect=lambda _url: _FakePgConnection(recorded),
    )
    recorded.clear()

    # Upserts & dict_row queries
    db.create_mission("msn-pg-1", "PG Mission", "Desc", "operator_workspace", status="ready", location="Gate")
    assert any("ON CONFLICT (mission_id) DO UPDATE SET" in sql for sql, _ in recorded)

    m = db.get_mission("msn-pg-1")
    assert m is not None and m["mission_id"] == "msn-pg-1"

    db.set_app_state("last_active_mission_id", "msn-pg-1")
    assert db.get_app_state("last_active_mission_id") == "msn-cloud-1"

    db.upsert_video_evidence(
        {
            "video_id": "VID-PG1",
            "filename": "clip.mp4",
            "file_sha256": "abc123",
            "video_path": "missions/m1/clip.mp4",
            "frames_meta": [],
        },
        mission_id="msn-pg-1",
    )
    vids = db.query_video_evidence("msn-pg-1")
    assert len(vids) == 1 and vids[0]["video_id"] == "VID-PG1"

    counts = db.get_table_counts("msn-pg-1")
    assert set(counts.keys()) == set(CORE_DATA_TABLES)
    assert all(v == 0 for v in counts.values())

    # Atomic bundle transaction
    db.persist_mission_bundle(
        mission_id="msn-pg-1",
        name="PG Bundle",
        description="Bundle",
        source_type="uploaded_csv",
        is_synthetic=False,
        frames=[{"frame_id": "F1", "timestamp": "2026-12-29T00:00:00Z", "drone_id": "D1", "zone": "Main Gate"}],
        telemetry=[],
        tracked_entities=[],
        events=[],
        alerts=[],
        vision_observations=[],
        location="Main Gate",
    )
    assert any("INSERT INTO frames" in sql and "ON CONFLICT (frame_id) DO UPDATE SET" in sql for sql, _ in recorded)


def test_get_database_respects_skyguard_db_path_over_pg(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SKYGUARD_DATABASE_URL", "postgresql://user:pass@localhost:5432/postgres")
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(tmp_path / "override.db"))
    db = get_database()
    assert db.backend == "sqlite"
    assert db.db_path == tmp_path / "override.db"
