"""Configurable rule-based alert engine for SKYGUARD security and telemetry alerts."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import AlertConfig, RESTRICTED_ZONES


def _parse_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _deterministic_alert_id(
    rule_name: str,
    zone: str,
    supporting_event_ids: list[str],
) -> str:
    """Generate a deterministic alert ID so re-processing the same events is idempotent."""
    key = f"{rule_name}|{zone}|{','.join(sorted(supporting_event_ids))}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10].upper()
    return f"ALT-{digest}"


class AlertEngine:
    """Evaluates structured, tracked events against configurable security and operational rules."""

    def __init__(
        self,
        config: AlertConfig | None = None,
        restricted_zones: list[str] | None = None,
    ) -> None:
        self.config = config or AlertConfig()
        self.eval_tz = ZoneInfo(self.config.evaluation_timezone)
        self.restricted_zones = set(restricted_zones or RESTRICTED_ZONES)

    def _to_eval_tz(self, ts: str) -> datetime:
        """Convert a UTC-stored timestamp to the configured evaluation timezone."""
        return _parse_utc(ts).astimezone(self.eval_tz)

    def evaluate(
        self,
        events: list[dict[str, Any]],
        id_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run all alert rules on tracked events and return structured alerts."""
        alerts: list[dict[str, Any]] = []
        alerts.extend(self._check_midnight_main_gate_loitering(events))
        alerts.extend(self._check_restricted_zone_unidentified_person(events))
        alerts.extend(self._check_unusual_vehicle_activity(events))
        alerts.extend(self._check_telemetry_operational_alerts(events))
        alerts.extend(self._check_video_prolonged_person_presence(events))

        if id_prefix:
            prefix = f"{id_prefix}::"
            for alert in alerts:
                if not alert["alert_id"].startswith(prefix):
                    alert["alert_id"] = f"{prefix}{alert['alert_id']}"

        alerts.sort(key=lambda a: (a["timestamp"], a["rule_name"], a["zone"], a["alert_id"]))
        return alerts

    def _check_midnight_main_gate_loitering(
        self,
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect repeated confirmed observations of the same person near Main Gate around midnight."""
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for ev in events:
            if ev.get("object_category") != "person":
                continue
            if ev.get("zone") != "Main Gate":
                continue
            if ev.get("tracking_mode") != "confirmed" or not ev.get("track_id"):
                continue

            local_hour = self._to_eval_tz(ev["timestamp"]).hour
            if local_hour in self.config.midnight_hours:
                grouped[ev["track_id"]].append(ev)

        alerts: list[dict[str, Any]] = []
        for track_id, group in grouped.items():
            if len(group) < self.config.loitering_min_observations:
                continue

            group_sorted = sorted(group, key=lambda e: e["timestamp"])
            times = [_parse_utc(e["timestamp"]) for e in group_sorted]
            elapsed_minutes = (times[-1] - times[0]).total_seconds() / 60.0
            gaps = [
                (t2 - t1).total_seconds() / 60.0
                for t1, t2 in zip(times, times[1:])
            ]
            max_gap_minutes = max(gaps) if gaps else 0.0

            if (
                elapsed_minutes >= self.config.loitering_min_duration_minutes
                and max_gap_minutes <= self.config.loitering_max_gap_minutes
            ):
                supporting_ids = [e["event_id"] for e in group_sorted]
                alerts.append(
                    {
                        "alert_id": _deterministic_alert_id(
                            "midnight_main_gate_loitering", "Main Gate", supporting_ids
                        ),
                        "rule_name": "midnight_main_gate_loitering",
                        "classification": "security_threat",
                        "severity": "HIGH",
                        "title": "Midnight Loitering Detected at Main Gate",
                        "description": (
                            f"Confirmed tracked entity {track_id} ({group_sorted[0]['object_label']}) "
                            f"observed {len(group_sorted)} times near Main Gate around midnight "
                            f"({self.config.evaluation_timezone}) over {elapsed_minutes:.1f} minutes "
                            f"(max gap {max_gap_minutes:.1f} min)."
                        ),
                        "timestamp": group_sorted[-1]["timestamp"],
                        "zone": "Main Gate",
                        "supporting_event_ids": supporting_ids,
                        "recommendation": (
                            "Dispatch perimeter guard to Main Gate and review continuous IR feed."
                        ),
                        "is_synthetic": all(e.get("is_synthetic", True) for e in group_sorted),
                    }
                )

        return alerts

    def _check_restricted_zone_unidentified_person(
        self,
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect repeated confirmed observations of an unidentified person in a restricted zone."""
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for ev in events:
            if ev.get("object_category") != "person":
                continue
            if ev.get("zone") not in self.restricted_zones:
                continue
            if ev.get("tracking_mode") != "confirmed" or not ev.get("track_id"):
                continue

            label = ev.get("object_label", "").lower()
            if "unknown" in label or "unidentified" in label:
                grouped[(ev["track_id"], ev["zone"])].append(ev)

        alerts: list[dict[str, Any]] = []
        for (track_id, zone), group in grouped.items():
            if len(group) < self.config.restricted_person_min_observations:
                continue

            group_sorted = sorted(group, key=lambda e: e["timestamp"])
            supporting_ids = [e["event_id"] for e in group_sorted]
            alerts.append(
                {
                    "alert_id": _deterministic_alert_id(
                        "restricted_zone_unidentified_person", zone, supporting_ids
                    ),
                    "rule_name": "restricted_zone_unidentified_person",
                    "classification": "security_threat",
                    "severity": "MEDIUM",
                    "title": f"Repeated Unidentified Person in {zone}",
                    "description": (
                        f"Confirmed unidentified person {track_id} observed "
                        f"{len(group_sorted)} times in restricted zone '{zone}'."
                    ),
                    "timestamp": group_sorted[-1]["timestamp"],
                    "zone": zone,
                    "supporting_event_ids": supporting_ids,
                    "recommendation": (
                        f"Verify badge/access logs for {zone} and maintain drone visual lock."
                    ),
                    "is_synthetic": all(e.get("is_synthetic", True) for e in group_sorted),
                }
            )

        return alerts

    def _check_unusual_vehicle_activity(
        self,
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect unusual repeated vehicle appearances without assuming a security threat."""
        routine_labels = {"security_patrol_suv", "delivery_van", "parked_sedan"}
        anomalous_activities = {"vehicle_idling", "vehicle_passing"}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for ev in events:
            if ev.get("object_category") != "vehicle":
                continue
            if ev.get("tracking_mode") != "confirmed" or not ev.get("track_id"):
                continue
            if ev.get("object_label") in routine_labels:
                continue
            grouped[ev["track_id"]].append(ev)

        alerts: list[dict[str, Any]] = []
        for track_id, group in grouped.items():
            group_sorted = sorted(group, key=lambda e: e["timestamp"])
            zones = list(dict.fromkeys(e["zone"] for e in group_sorted))
            has_anomalous_behavior = any(
                e.get("activity") in anomalous_activities for e in group_sorted
            )
            has_night_activity = any(
                self._to_eval_tz(e["timestamp"]).hour in (22, 23, 0, 1, 2, 3, 4, 5)
                for e in group_sorted
            )

            # Repeated vehicle observations alone are NOT flagged as threats; require
            # anomalous context (e.g., idling/slow passing or after-hours movement) and
            # classify explicitly as "unusual_activity" rather than "security_threat".
            if (
                len(group_sorted) >= self.config.unusual_vehicle_min_observations
                and (has_anomalous_behavior or has_night_activity)
            ):
                supporting_ids = [e["event_id"] for e in group_sorted]
                last_zone = group_sorted[-1]["zone"]
                alerts.append(
                    {
                        "alert_id": _deterministic_alert_id(
                            "unusual_vehicle_activity", last_zone, supporting_ids
                        ),
                        "rule_name": "unusual_vehicle_activity",
                        "classification": "unusual_activity",
                        "severity": "LOW",
                        "title": f"Unusual Repeated Vehicle Activity ({group_sorted[0]['object_label']})",
                        "description": (
                            f"Vehicle {track_id} ({group_sorted[0]['object_label']}) observed "
                            f"{len(group_sorted)} times across zone(s): {', '.join(zones)}. "
                            f"Flagged as unusual activity for operator review (not a confirmed threat)."
                        ),
                        "timestamp": group_sorted[-1]["timestamp"],
                        "zone": last_zone,
                        "supporting_event_ids": supporting_ids,
                        "recommendation": (
                            "Cross-check vehicle registration with visitor logs and verify authorization."
                        ),
                        "is_synthetic": all(e.get("is_synthetic", True) for e in group_sorted),
                    }
                )

        return alerts

    def _check_telemetry_operational_alerts(
        self,
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Emit separate operational alerts for missing, incomplete, or abnormal telemetry."""
        seen_frames: set[str] = set()
        alerts: list[dict[str, Any]] = []

        for ev in events:
            frame_id = ev["frame_id"]
            if frame_id in seen_frames:
                continue
            seen_frames.add(frame_id)

            status = ev.get("telemetry_status", "ok")
            snap = ev.get("telemetry_snapshot") or {}
            issues: list[str] = []

            if status == "missing":
                issues.append("telemetry record missing")
            elif status == "incomplete":
                issues.append("telemetry record incomplete")
            elif status == "timestamp_mismatch":
                issues.append("frame-telemetry timestamp mismatch")

            battery = snap.get("battery_pct")
            if battery is not None and battery < self.config.telemetry_min_battery_pct:
                issues.append(f"low battery ({battery:.1f}%)")

            altitude = snap.get("altitude_m")
            if altitude is not None and altitude > self.config.telemetry_max_altitude_m:
                issues.append(f"excessive altitude ({altitude:.1f} m)")

            signal = snap.get("signal_strength_dbm")
            if signal is not None and signal < self.config.telemetry_min_signal_dbm:
                issues.append(f"weak RF signal ({signal} dBm)")

            if issues:
                severity = "MEDIUM" if status in ("missing", "timestamp_mismatch") else "LOW"
                supporting_ids = [ev["event_id"]]
                alerts.append(
                    {
                        "alert_id": _deterministic_alert_id(
                            "telemetry_operational_alert", ev["zone"], supporting_ids
                        ),
                        "rule_name": "telemetry_operational_alert",
                        "classification": "operational",
                        "severity": severity,
                        "title": f"Drone Telemetry Operational Issue ({frame_id})",
                        "description": (
                            f"Operational telemetry anomaly on {ev['drone_id']} for frame {frame_id}: "
                            + "; ".join(issues)
                            + "."
                        ),
                        "timestamp": ev["timestamp"],
                        "zone": ev["zone"],
                        "supporting_event_ids": supporting_ids,
                        "recommendation": (
                            "Inspect drone telemetry link, clock sync, and battery health before next sortie."
                        ),
                        "is_synthetic": bool(ev.get("is_synthetic", True)),
                    }
                )

        return alerts

    def _check_video_prolonged_person_presence(
        self,
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Conservative rule for an unverified person track appearing across >= N sampled video frames."""
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for ev in events:
            attrs = ev.get("attributes") or {}
            is_video_visual = (
                ev.get("telemetry_status") == "video_visual"
                or attrs.get("evidence_source") == "video_visual"
            )
            if not is_video_visual:
                continue
            if ev.get("tracking_mode") != "visual_unverified":
                continue
            if ev.get("object_category") != "person" and ev.get("object_label") != "person":
                continue
            track_id = ev.get("track_id")
            if not track_id:
                continue
            conf = float(ev.get("confidence") or 0.0)
            if conf < self.config.video_person_min_confidence:
                continue
            grouped[str(track_id)].append(ev)

        alerts: list[dict[str, Any]] = []
        min_frames = max(1, int(self.config.video_person_min_frames))

        for track_id, group in grouped.items():
            by_frame: dict[str, dict[str, Any]] = {}
            for ev in sorted(group, key=lambda e: e["timestamp"]):
                fid = str(ev.get("frame_id") or ev["event_id"])
                if fid not in by_frame:
                    by_frame[fid] = ev
            if len(by_frame) < min_frames:
                continue

            ordered = sorted(by_frame.values(), key=lambda e: e["timestamp"])
            supporting_ids = [e["event_id"] for e in ordered]
            first_attrs = ordered[0].get("attributes") or {}
            filename = str(first_attrs.get("filename", "uploaded_video.mp4"))
            visual_tid = str(first_attrs.get("visual_track_id") or track_id)
            first_ts = str(first_attrs.get("frame_timestamp_label", "00:00"))
            last_ts = str((ordered[-1].get("attributes") or {}).get("frame_timestamp_label", first_ts))
            confs = [float(e.get("confidence") or 0.0) for e in ordered]
            min_conf, max_conf = min(confs), max(confs)

            alerts.append(
                {
                    "alert_id": _deterministic_alert_id(
                        "video_prolonged_person_presence", "Video Frame", supporting_ids
                    ),
                    "rule_name": "video_prolonged_person_presence",
                    "classification": "unusual_activity",
                    "severity": "MEDIUM",
                    "title": f"Prolonged Person Presence in Video ({filename}) [video_visual • unverified]",
                    "description": (
                        f"[video_visual | unverified] Visual person track {visual_tid} in '{filename}' "
                        f"appeared across {len(ordered)} sampled frames ({first_ts}–{last_ts}, "
                        f"confidence {min_conf:.2f}–{max_conf:.2f}). "
                        "Note: Based on ~1 FPS sampled frames; does not confirm continuous presence, "
                        "loitering, restricted-zone entry, or verified identity."
                    ),
                    "timestamp": ordered[-1]["timestamp"],
                    "zone": "Video Frame",
                    "supporting_event_ids": supporting_ids,
                    "recommendation": (
                        f"Review full playback of '{filename}' around {first_ts}–{last_ts} "
                        "to verify context and identity."
                    ),
                    "is_synthetic": False,
                }
            )

        return alerts
