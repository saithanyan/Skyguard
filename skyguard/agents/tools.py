"""Safe, parameterized SQLite retrieval tools for the SKYGUARD Security Analyst Agent."""

from __future__ import annotations

from typing import Any

from config.settings import DEFAULT_MISSION_ID
from database.db import SkyguardDatabase


class AgentToolkit:
    """Provides structured, read-only, mission-isolated parameterized database tools."""

    def __init__(
        self,
        db: SkyguardDatabase,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("mission_id must be a non-empty string.")
        self.db = db
        self.mission_id = mission_id.strip()

    def search_events(
        self,
        start_time: str | None = None,
        end_time: str | None = None,
        zone: str | None = None,
        object_category: str | None = None,
        track_id: str | None = None,
        object_label: str | None = None,
    ) -> dict[str, Any]:
        """Search structured events using parameterized SQLite queries."""
        try:
            events = self.db.query_events(
                start_time=start_time,
                end_time=end_time,
                zone=zone,
                object_category=object_category,
                track_id=track_id,
                mission_id=self.mission_id,
            )
            if object_label:
                needle = object_label.lower()
                events = [
                    ev
                    for ev in events
                    if needle in ev.get("object_label", "").lower()
                    or needle in ev.get("description", "").lower()
                ]
            return {
                "ok": True,
                "tool": "search_events",
                "count": len(events),
                "data": events,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "search_events",
                "count": 0,
                "data": [],
                "error": f"Database error in search_events: {exc}",
            }

    def search_alerts(
        self,
        severity: str | None = None,
        zone: str | None = None,
        alert_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve security and operational alerts filtered by severity, zone, or alert_id."""
        try:
            alerts = self.db.query_alerts(
                severity=severity.upper() if severity else None,
                zone=zone,
                mission_id=self.mission_id,
            )
            if alert_id:
                alerts = [a for a in alerts if a["alert_id"] == alert_id]
            return {
                "ok": True,
                "tool": "search_alerts",
                "count": len(alerts),
                "data": alerts,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "search_alerts",
                "count": 0,
                "data": [],
                "error": f"Database error in search_alerts: {exc}",
            }

    def get_entity_history(
        self,
        track_id: str | None = None,
        object_category: str | None = None,
        object_label: str | None = None,
        confirmed_only: bool = False,
        min_observations: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve tracked entity metadata and their supporting event histories."""
        try:
            entities = self.db.query_tracked_entities(
                object_category=object_category,
                min_observations=min_observations,
                confirmed_only=confirmed_only,
                mission_id=self.mission_id,
            )
            if track_id:
                entities = [e for e in entities if e["track_id"] == track_id]
            if object_label:
                needle = object_label.lower()
                entities = [
                    e for e in entities if needle in e.get("object_label", "").lower()
                ]

            enriched: list[dict[str, Any]] = []
            for entity in entities:
                item = dict(entity)
                item["events"] = self.db.query_events(
                    track_id=entity["track_id"],
                    mission_id=self.mission_id,
                )
                enriched.append(item)

            return {
                "ok": True,
                "tool": "get_entity_history",
                "count": len(enriched),
                "data": enriched,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "get_entity_history",
                "count": 0,
                "data": [],
                "error": f"Database error in get_entity_history: {exc}",
            }

    def search_vision_observations(
        self,
        image_id: str | None = None,
        keyword: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve stored BLIP/CLIP vision observations from SQLite."""
        try:
            observations = self.db.query_vision_observations(
                image_id=image_id,
                mission_id=self.mission_id,
            )
            if keyword:
                needle = keyword.lower()
                observations = [
                    obs
                    for obs in observations
                    if needle in obs.get("caption", "").lower()
                    or needle in obs.get("top_matching_description", "").lower()
                    or needle in obs.get("image_id", "").lower()
                ]
            return {
                "ok": True,
                "tool": "search_vision_observations",
                "count": len(observations),
                "data": observations,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "search_vision_observations",
                "count": 0,
                "data": [],
                "error": f"Database error in search_vision_observations: {exc}",
            }

    def get_incident_timeline(
        self,
        zone: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        """Build a chronological timeline combining events and alerts for a zone or window."""
        try:
            events = self.db.query_events(
                start_time=start_time,
                end_time=end_time,
                zone=zone,
                mission_id=self.mission_id,
            )
            alerts = self.db.query_alerts(zone=zone, mission_id=self.mission_id)
            if start_time:
                alerts = [a for a in alerts if a["timestamp"] >= start_time]
            if end_time:
                alerts = [a for a in alerts if a["timestamp"] <= end_time]

            timeline: list[dict[str, Any]] = []
            for ev in events:
                timeline.append(
                    {
                        "kind": "event",
                        "timestamp": ev["timestamp"],
                        "id": ev["event_id"],
                        "zone": ev["zone"],
                        "summary": (
                            f"[{ev['object_category']}:{ev['object_label']}] "
                            f"{ev['activity']} — {ev['description']}"
                        ),
                        "track_id": ev.get("track_id"),
                        "tracking_mode": ev.get("tracking_mode"),
                        "is_synthetic": ev.get("is_synthetic", True),
                    }
                )
            for al in alerts:
                timeline.append(
                    {
                        "kind": "alert",
                        "timestamp": al["timestamp"],
                        "id": al["alert_id"],
                        "zone": al["zone"],
                        "summary": f"[{al['severity']} / {al.get('classification', 'unusual_activity')}] {al['title']}",
                        "supporting_event_ids": al.get("supporting_event_ids", []),
                        "is_synthetic": al.get("is_synthetic", True),
                    }
                )

            timeline.sort(key=lambda item: (item["timestamp"], 0 if item["kind"] == "event" else 1, item["id"]))
            return {
                "ok": True,
                "tool": "get_incident_timeline",
                "count": len(timeline),
                "data": timeline,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "get_incident_timeline",
                "count": 0,
                "data": [],
                "error": f"Database error in get_incident_timeline: {exc}",
            }

    def get_database_summary(self) -> dict[str, Any]:
        """Return high-level table counts and zone coverage from SQLite."""
        try:
            counts = self.db.get_table_counts(mission_id=self.mission_id)
            events = self.db.query_events(mission_id=self.mission_id)
            zones = sorted({ev["zone"] for ev in events})
            categories = sorted({ev["object_category"] for ev in events})
            return {
                "ok": True,
                "tool": "get_database_summary",
                "count": sum(counts.values()),
                "data": {
                    "table_counts": counts,
                    "zones": zones,
                    "object_categories": categories,
                },
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": "get_database_summary",
                "count": 0,
                "data": {},
                "error": f"Database error in get_database_summary: {exc}",
            }
