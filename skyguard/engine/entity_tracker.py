"""Entity tracker correlating repeated object observations across frames."""

from __future__ import annotations

from typing import Any


class EntityTracker:
    """Tracks repeated object appearances while avoiding false description-only merges.

    Confirmed tracking is only assigned when an explicit `synthetic_entity_id` is
    present. Observations without explicit identity receive distinct unconfirmed
    track IDs so unrelated people or vehicles are never conflated.
    """

    def track_events(
        self,
        events: list[dict[str, Any]],
        id_prefix: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Assign track IDs to events and build tracked entity summaries."""
        sorted_events = sorted(
            events,
            key=lambda ev: (ev.get("timestamp", ""), ev.get("event_id", "")),
        )

        confirmed_by_syn_id: dict[str, dict[str, Any]] = {}
        entities: list[dict[str, Any]] = []
        confirmed_seq = 1
        unconfirmed_seq = 1

        updated_events: list[dict[str, Any]] = []

        for raw_event in sorted_events:
            event = dict(raw_event)
            category = event.get("object_category", "none")

            if category == "none":
                event["track_id"] = None
                event["tracking_mode"] = "not_applicable"
                updated_events.append(event)
                continue

            syn_id = event.get("synthetic_entity_id")
            if syn_id:
                if syn_id not in confirmed_by_syn_id:
                    base_tid = f"TRK-{confirmed_seq:04d}"
                    track_id = f"{id_prefix}::{base_tid}" if id_prefix else base_tid
                    confirmed_seq += 1
                    entity = {
                        "track_id": track_id,
                        "synthetic_entity_id": syn_id,
                        "tracking_mode": "confirmed",
                        "object_category": category,
                        "object_label": event["object_label"],
                        "first_seen": event["timestamp"],
                        "last_seen": event["timestamp"],
                        "observation_count": 0,
                        "zones": [],
                        "event_ids": [],
                        "is_synthetic": bool(event.get("is_synthetic", True)),
                    }
                    confirmed_by_syn_id[syn_id] = entity
                    entities.append(entity)

                entity = confirmed_by_syn_id[syn_id]
                entity["last_seen"] = event["timestamp"]
                entity["observation_count"] += 1
                if event["zone"] not in entity["zones"]:
                    entity["zones"].append(event["zone"])
                entity["event_ids"].append(event["event_id"])

                event["track_id"] = entity["track_id"]
                event["tracking_mode"] = "confirmed"
            else:
                base_tid = f"TRK-U-{unconfirmed_seq:04d}"
                track_id = f"{id_prefix}::{base_tid}" if id_prefix else base_tid
                unconfirmed_seq += 1
                entity = {
                    "track_id": track_id,
                    "synthetic_entity_id": None,
                    "tracking_mode": "unconfirmed",
                    "object_category": category,
                    "object_label": event["object_label"],
                    "first_seen": event["timestamp"],
                    "last_seen": event["timestamp"],
                    "observation_count": 1,
                    "zones": [event["zone"]],
                    "event_ids": [event["event_id"]],
                    "is_synthetic": bool(event.get("is_synthetic", True)),
                }
                entities.append(entity)

                event["track_id"] = track_id
                event["tracking_mode"] = "unconfirmed"

            updated_events.append(event)

        return updated_events, entities
