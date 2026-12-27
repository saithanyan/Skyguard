"""Structured memory manager backed by SQLite for SKYGUARD monitoring sessions."""

from __future__ import annotations

from typing import Any

from database.db import SkyguardDatabase


class MemoryManager:
    """Retrieves and maintains structured session history from SQLite."""

    def __init__(self, db: SkyguardDatabase) -> None:
        self.db = db

    def store_session_artifacts(
        self,
        frames: list[dict[str, Any]],
        telemetry: list[dict[str, Any]],
        tracked_entities: list[dict[str, Any]],
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
    ) -> None:
        """Persist all processed artifacts for the current monitoring session."""
        self.db.upsert_frames(frames)
        self.db.upsert_telemetry(telemetry)
        self.db.upsert_tracked_entities(tracked_entities)
        self.db.upsert_events(events)
        self.db.upsert_alerts(alerts)

    def get_observations_by_entity(self, track_id: str) -> list[dict[str, Any]]:
        """Retrieve all chronological events for a specific tracked entity."""
        return self.db.query_events(track_id=track_id)

    def get_observations_by_category(self, object_category: str) -> list[dict[str, Any]]:
        """Retrieve all events matching an object category (e.g., 'vehicle', 'person')."""
        return self.db.query_events(object_category=object_category)

    def get_observations_by_zone(self, zone: str) -> list[dict[str, Any]]:
        """Retrieve all events observed in a given monitoring zone."""
        return self.db.query_events(zone=zone)

    def get_observations_by_timerange(
        self,
        start_time: str,
        end_time: str,
    ) -> list[dict[str, Any]]:
        """Retrieve all events within an inclusive ISO-8601 timestamp window."""
        return self.db.query_events(start_time=start_time, end_time=end_time)

    def get_repeated_appearances(
        self,
        min_count: int = 2,
        object_category: str | None = None,
        confirmed_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Return entities observed at least `min_count` times with supporting events."""
        entities = self.db.query_tracked_entities(
            object_category=object_category,
            min_observations=min_count,
            confirmed_only=confirmed_only,
        )
        enriched: list[dict[str, Any]] = []
        for entity in entities:
            item = dict(entity)
            item["events"] = self.db.query_events(track_id=entity["track_id"])
            enriched.append(item)
        return enriched

    def get_alerts(
        self,
        severity: str | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve stored alerts filtered by severity or zone."""
        return self.db.query_alerts(severity=severity, zone=zone)
