"""Session conversation memory for resolving follow-up references without inventing facts."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from config.settings import DEFAULT_MISSION_ID


_FOLLOWUP_ENTITY_PATTERNS = (
    r"\bit\b",
    r"\bwhich one\b",
    r"\bthat one\b",
    r"\bthat vehicle\b",
    r"\bthat truck\b",
    r"\bthat person\b",
    r"\bthe same\b",
    r"\bmost frequent(?:ly)?\b",
)

_FOLLOWUP_ZONE_PATTERNS = (
    r"\bthere\b",
    r"\bthat zone\b",
    r"\bthat area\b",
)

_FOLLOWUP_ALERT_PATTERNS = (
    r"\bthat alert\b",
    r"\bwhy was it\b",
)


class ConversationMemory:
    """Maintains conversational context for follow-up filter resolution.

    Important: Conversation history is never treated as factual evidence.
    It only supplies entity/zone/category hints for fresh SQLite queries.
    """

    def __init__(
        self,
        max_turns: int = 20,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        self.max_turns = max_turns
        self.mission_id = mission_id
        self.turns: list[dict[str, Any]] = []
        self.last_category: str | None = None
        self.last_zone: str | None = None
        self.last_track_id: str | None = None
        self.last_entity_label: str | None = None
        self.last_alert_id: str | None = None
        self.last_evidence_source: str | None = None
        self.last_video_filename: str | None = None

    def ensure_mission(self, mission_id: str) -> None:
        """Reset conversation context if the active mission has changed."""
        if mission_id != self.mission_id:
            self.clear()
            self.mission_id = mission_id

    def clear(self) -> None:
        """Reset conversation turns and tracked context."""
        self.turns.clear()
        self.last_category = None
        self.last_zone = None
        self.last_track_id = None
        self.last_entity_label = None
        self.last_alert_id = None
        self.last_evidence_source = None
        self.last_video_filename = None

    def resolve_follow_up(
        self,
        question: str,
        parsed_filters: dict[str, Any],
    ) -> dict[str, Any]:
        """Augment parsed filters with prior context when the question uses follow-up references."""
        resolved = dict(parsed_filters)
        q_lower = question.lower()

        uses_entity_ref = any(re.search(pat, q_lower) for pat in _FOLLOWUP_ENTITY_PATTERNS)
        uses_zone_ref = any(re.search(pat, q_lower) for pat in _FOLLOWUP_ZONE_PATTERNS)
        uses_alert_ref = any(re.search(pat, q_lower) for pat in _FOLLOWUP_ALERT_PATTERNS)

        if uses_entity_ref:
            # If the user asks "which one..." across a category, keep category rather than
            # locking onto a single track_id unless a specific entity was already focused.
            is_comparison = bool(re.search(r"\bwhich one\b|\bmost frequent", q_lower))
            if not is_comparison and not resolved.get("track_id") and self.last_track_id:
                resolved["track_id"] = self.last_track_id
            if not is_comparison and not resolved.get("object_label") and self.last_entity_label:
                resolved["object_label"] = self.last_entity_label
            if not resolved.get("object_category") and self.last_category:
                resolved["object_category"] = self.last_category

        if uses_zone_ref and not resolved.get("zone") and self.last_zone:
            resolved["zone"] = self.last_zone

        if uses_alert_ref and not resolved.get("alert_id") and self.last_alert_id:
            resolved["alert_id"] = self.last_alert_id

        return resolved

    def record_turn(
        self,
        question: str,
        filters: dict[str, Any],
        evidence: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        """Record the user/agent turn and update context from grounded DB evidence."""
        self.turns.append(
            {
                "role": "user",
                "content": question,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "filters": dict(filters),
            }
        )
        self.turns.append(
            {
                "role": "assistant",
                "content": response.get("direct_answer", ""),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "supporting_event_ids": list(response.get("supporting_event_ids", [])),
                "related_alert_ids": list(response.get("related_alert_ids", [])),
            }
        )
        if len(self.turns) > self.max_turns * 2:
            self.turns = self.turns[-(self.max_turns * 2) :]

        focused = response.get("focused_entity")
        if focused:
            self.last_track_id = focused.get("track_id")
            self.last_entity_label = focused.get("object_label")
            self.last_category = focused.get("object_category")
        else:
            if filters.get("object_category"):
                self.last_category = filters["object_category"]
            elif evidence.get("events"):
                cats = {e["object_category"] for e in evidence["events"] if e["object_category"] != "none"}
                if len(cats) == 1:
                    self.last_category = next(iter(cats))

            entities = evidence.get("entities") or []
            if len(entities) == 1:
                self.last_track_id = entities[0]["track_id"]
                self.last_entity_label = entities[0]["object_label"]
                self.last_category = entities[0]["object_category"]
            elif filters.get("track_id"):
                self.last_track_id = filters["track_id"]

        if filters.get("zone"):
            self.last_zone = filters["zone"]

        alerts = evidence.get("alerts") or []
        if len(alerts) == 1:
            self.last_alert_id = alerts[0]["alert_id"]
