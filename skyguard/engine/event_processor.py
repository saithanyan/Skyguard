"""Event processor transforming simulated frames and telemetry into structured events."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import AlertConfig, SIMULATED_FRAMES_PATH, TELEMETRY_PATH

REQUIRED_TELEMETRY_FIELDS = ("timestamp", "latitude", "longitude", "altitude_m", "battery_pct")


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class EventProcessor:
    """Converts raw frame observations and telemetry into structured, linked events."""

    def __init__(self, max_timestamp_skew_seconds: float | None = None) -> None:
        default_skew = AlertConfig().telemetry_max_timestamp_skew_seconds
        self.max_timestamp_skew_seconds = (
            default_skew if max_timestamp_skew_seconds is None else max_timestamp_skew_seconds
        )

    def process_from_files(
        self,
        frames_path: Path = SIMULATED_FRAMES_PATH,
        telemetry_path: Path = TELEMETRY_PATH,
    ) -> dict[str, Any]:
        """Load JSON files from disk and process them into structured events."""
        frames_payload = json.loads(frames_path.read_text(encoding="utf-8"))
        telemetry_payload = json.loads(telemetry_path.read_text(encoding="utf-8"))

        frames = frames_payload.get("frames", [])
        telemetry = telemetry_payload.get("telemetry", [])
        return self.process_observations(frames, telemetry)

    def process_observations(
        self,
        frames: list[dict[str, Any]],
        telemetry_records: list[dict[str, Any]],
        id_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Correlate frames with telemetry and emit structured events.

        Handles duplicate frame IDs, missing/incomplete telemetry, and timestamp
        mismatches without silently discarding frame observations.
        """
        def _ns(raw_id: str | None) -> str | None:
            if not raw_id or not id_prefix:
                return raw_id
            prefix = f"{id_prefix}::"
            return raw_id if raw_id.startswith(prefix) else f"{prefix}{raw_id}"

        telemetry_by_frame_id: dict[str, dict[str, Any]] = {}
        telemetry_by_id: dict[str, dict[str, Any]] = {}
        namespaced_telemetry: list[dict[str, Any]] = []
        for raw_tel in telemetry_records:
            tel = dict(raw_tel)
            if id_prefix:
                tel["telemetry_id"] = _ns(tel["telemetry_id"])
                if tel.get("frame_id"):
                    tel["frame_id"] = _ns(tel["frame_id"])
            namespaced_telemetry.append(tel)
            if tel.get("frame_id"):
                telemetry_by_frame_id.setdefault(tel["frame_id"], tel)
            if tel.get("telemetry_id"):
                telemetry_by_id.setdefault(tel["telemetry_id"], tel)

        seen_frame_ids: set[str] = set()
        deduped_frames: list[dict[str, Any]] = []
        duplicate_frame_ids: list[str] = []

        for raw_frame in frames:
            frame = dict(raw_frame)
            if id_prefix:
                frame["frame_id"] = _ns(frame["frame_id"])
                if frame.get("telemetry_id"):
                    frame["telemetry_id"] = _ns(frame["telemetry_id"])
            fid = frame["frame_id"]
            if fid in seen_frame_ids:
                duplicate_frame_ids.append(fid)
                continue
            seen_frame_ids.add(fid)
            deduped_frames.append(frame)

        deduped_frames.sort(key=lambda f: (f.get("timestamp", ""), f.get("frame_id", "")))

        events: list[dict[str, Any]] = []

        for frame in deduped_frames:
            frame_id = frame["frame_id"]
            tel = telemetry_by_frame_id.get(frame_id) or telemetry_by_id.get(
                frame.get("telemetry_id", "")
            )
            telemetry_status = self._evaluate_telemetry_status(frame, tel)

            telemetry_snapshot = {
                "battery_pct": tel.get("battery_pct") if tel else None,
                "altitude_m": tel.get("altitude_m") if tel else None,
                "signal_strength_dbm": tel.get("signal_strength_dbm") if tel else None,
                "flight_mode": tel.get("flight_mode") if tel else None,
                "telemetry_timestamp": tel.get("timestamp") if tel else None,
            }

            detected_objects = frame.get("detected_objects") or []
            if not detected_objects:
                events.append(
                    self._build_event(
                        event_id=f"EVT-{frame_id}-00",
                        frame=frame,
                        telemetry=tel,
                        telemetry_status=telemetry_status,
                        telemetry_snapshot=telemetry_snapshot,
                        obj=None,
                    )
                )
            else:
                for obj_idx, obj in enumerate(detected_objects, start=1):
                    events.append(
                        self._build_event(
                            event_id=f"EVT-{frame_id}-{obj_idx:02d}",
                            frame=frame,
                            telemetry=tel,
                            telemetry_status=telemetry_status,
                            telemetry_snapshot=telemetry_snapshot,
                            obj=obj,
                        )
                    )

        return {
            "frames": deduped_frames,
            "telemetry": namespaced_telemetry,
            "events": events,
            "duplicate_frame_ids": duplicate_frame_ids,
        }

    def _evaluate_telemetry_status(
        self,
        frame: dict[str, Any],
        telemetry: dict[str, Any] | None,
    ) -> str:
        """Assess telemetry completeness and timestamp alignment with the frame."""
        if telemetry is None:
            return "missing"

        for field in REQUIRED_TELEMETRY_FIELDS:
            if telemetry.get(field) is None:
                return "incomplete"

        frame_dt = _parse_iso_timestamp(frame.get("timestamp"))
        tel_dt = _parse_iso_timestamp(telemetry.get("timestamp"))
        if frame_dt is None or tel_dt is None:
            return "timestamp_mismatch"

        skew = abs((frame_dt - tel_dt).total_seconds())
        if skew > self.max_timestamp_skew_seconds:
            return "timestamp_mismatch"

        return "ok"

    @staticmethod
    def _build_event(
        event_id: str,
        frame: dict[str, Any],
        telemetry: dict[str, Any] | None,
        telemetry_status: str,
        telemetry_snapshot: dict[str, Any],
        obj: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Construct a single structured event dictionary."""
        if obj is None:
            category = "none"
            label = "none"
            attributes: dict[str, Any] = {}
            confidence = None
            synthetic_entity_id = None
        else:
            category = obj.get("category", "unknown")
            label = obj.get("label", "unknown")
            attributes = dict(obj.get("attributes") or {})
            confidence = obj.get("confidence")
            synthetic_entity_id = obj.get("synthetic_entity_id")

        return {
            "event_id": event_id,
            "frame_id": frame["frame_id"],
            "telemetry_id": (
                telemetry.get("telemetry_id") if telemetry else frame.get("telemetry_id")
            ),
            "timestamp": frame["timestamp"],
            "drone_id": frame["drone_id"],
            "zone": frame["zone"],
            "object_category": category,
            "object_label": label,
            "attributes": attributes,
            "activity": frame.get("activity", "unknown"),
            "confidence": confidence,
            "synthetic_entity_id": synthetic_entity_id,
            "track_id": None,
            "tracking_mode": "unassigned",
            "telemetry_status": telemetry_status,
            "telemetry_snapshot": telemetry_snapshot,
            "description": frame.get("frame_description", ""),
            "is_synthetic": bool(frame.get("is_synthetic", True)),
        }
