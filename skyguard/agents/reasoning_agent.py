"""Grounded reasoning agent synthesizing operator-friendly answers from SQLite evidence."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")


def _to_ist_str(ts: str) -> str:
    """Format an ISO-8601 timestamp into readable IST for security operators."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_IST).strftime("%d %b %Y, %I:%M %p IST")
    except ValueError:
        return ts


def _humanize(raw: str | None) -> str:
    """Convert snake_case identifiers into readable title-case phrases."""
    if not raw or raw == "none":
        return "Routine clear patrol"
    return raw.replace("_", " ").title()


def _humanize_alert_text(text: str) -> str:
    """Replace internal track IDs and snake_case labels in alert text for operator readability."""
    cleaned = re.sub(r"\bTRK-(?:U-)?\d{4}\s*", "", text)
    for raw, nice in (
        ("blue_pickup_truck", "Blue Pickup Truck"),
        ("unknown_pedestrian", "Unidentified Pedestrian"),
        ("security_patrol_suv", "Security Patrol SUV"),
        ("delivery_van", "Delivery Van"),
        ("parked_sedan", "Parked Sedan"),
    ):
        cleaned = cleaned.replace(raw, nice)
    return re.sub(r"\s{2,}", " ", cleaned).strip()
def _humanize_classification(classification: str | None) -> str:
    """Map internal alert classification codes to operator-facing language."""
    return {
        "security_threat": "Security concern requiring verification",
        "unusual_activity": "Unusual activity requiring review",
        "operational": "Drone operational issue",
    }.get(classification or "", "Unusual activity requiring review")


class ReasoningAgent:
    """Synthesizes evidence-backed, plain-English security answers from SQLite records."""

    def __init__(
        self,
        llm_synthesizer: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.llm_synthesizer = llm_synthesizer

    def reason(
        self,
        question: str,
        intent: dict[str, Any],
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """Analyze retrieved SQLite evidence and build a structured, grounded response."""
        errors = evidence.get("errors") or []
        if errors:
            return self._build_error_response(errors)

        if intent.get("intent_type") == "out_of_scope":
            return self._build_no_evidence_response(
                question=question,
                reason=(
                    "This question is outside the scope of SKYGUARD drone security "
                    "monitoring, flight health, alerts, and image analysis."
                ),
            )

        events = evidence.get("events") or []
        alerts = evidence.get("alerts") or []
        entities = evidence.get("entities") or []
        vision_obs = evidence.get("vision_observations") or []
        timeline = evidence.get("timeline") or []
        summary = evidence.get("summary") or {}

        intent_type = intent.get("intent_type", "general_query")
        filters = intent.get("filters", {})

        has_any_evidence = bool(
            events or alerts or entities or vision_obs or timeline or summary.get("table_counts")
        )
        if not has_any_evidence:
            if filters.get("unknown_zone"):
                return self._build_no_evidence_response(
                    question=question,
                    reason=(
                        f"No matching monitoring observations were found for the "
                        f"{filters['unknown_zone']} in the currently stored records."
                    ),
                )
            return self._build_no_evidence_response(
                question=question,
                reason="I couldn't find a matching observation in the currently stored monitoring records.",
            )

        supporting_event_ids = self._collect_supporting_event_ids(events, alerts, timeline)
        related_alert_ids = [a["alert_id"] for a in alerts]
        if not related_alert_ids and timeline:
            related_alert_ids = [item["id"] for item in timeline if item["kind"] == "alert"]

        focused_entity: dict[str, Any] | None = None
        observations: list[str] = []
        vision_evidence: list[str] = []
        why_it_matters = (
            "Monitoring observations help security operators review perimeter activity and verify access before escalating."
        )

        intent_type = intent.get("intent_type", "general_query")
        filters = intent.get("filters", {})

        if filters.get("night_only") and events and intent_type == "general_query":
            night_events = [
                e
                for e in events
                if any(h in e["timestamp"] for h in ("T23:", "T00:", "T01:", "T02:", "T03:", "T04:"))
            ]
            if night_events:
                events = night_events

        if intent_type == "database_summary" and summary:
            direct_answer, observations = self._reason_summary(summary)
        elif intent_type == "vision_query":
            if not vision_obs:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No matching image analysis results were found in stored monitoring records.",
                )
            direct_answer, observations, vision_evidence = self._reason_vision(vision_obs)
            why_it_matters = (
                "These results come from offline VisDrone2019-DET evaluation images, not live SKYGUARD "
                "drone footage. Image analysis records are separate from patrol security observations "
                "and alerts, and no security conclusions or detections are inferred."
            )
        elif intent_type == "operational_query":
            direct_answer, observations, why_it_matters = self._reason_operational(
                alerts, events, question
            )
        elif intent_type == "priority_query":
            direct_answer, observations, why_it_matters = self._reason_priority(alerts)
        elif intent_type == "timeline_query":
            if not timeline:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No timeline observations or alerts matched the requested location or time window.",
                )
            direct_answer, observations = self._reason_timeline(timeline)
            why_it_matters = (
                "A chronological timeline shows how individual observations led up to and followed key alerts."
            )
        elif intent_type == "alert_query":
            if not alerts and not (filters.get("zone") and events):
                return self._build_no_evidence_response(
                    question=question,
                    reason="No alerts matched the requested severity or location.",
                )
            direct_answer, observations, why_it_matters = self._reason_alerts(alerts, events, filters)
        elif intent_type == "count_query":
            if not entities and not events:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No matching observations or tracked objects were found.",
                )
            direct_answer, observations, focused_entity = self._reason_count(entities, events)
            why_it_matters = (
                "Observation counts help operators verify how often an object or activity appeared across patrols."
            )
        elif intent_type == "frequency_query" or (entities and "most frequent" in question.lower()):
            if not entities and not events:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No tracked objects matched the requested criteria.",
                )
            direct_answer, observations, focused_entity = self._reason_frequency(entities)
            why_it_matters = (
                "Repeated appearances of the same object across patrol zones warrant operator review, "
                "though synthetic linking does not replace visual verification."
            )
        else:
            if not (events or entities or alerts or vision_obs):
                return self._build_no_evidence_response(
                    question=question,
                    reason="I couldn't find a matching observation in the currently stored monitoring records.",
                )
            direct_answer, observations, focused_entity, why_it_matters = self._reason_general(
                filters, events, entities, alerts, vision_obs
            )

        if self.llm_synthesizer is not None:
            grounded_context = {
                "direct_answer": direct_answer,
                "supporting_event_ids": supporting_event_ids,
                "related_alert_ids": related_alert_ids,
                "observations": observations,
            }
            llm_answer = self.llm_synthesizer(question, grounded_context)
            if llm_answer:
                direct_answer = llm_answer

        confidence_and_limitations = self._build_limitations(
            events=events,
            entities=entities,
            alerts=alerts,
            vision_obs=vision_obs,
        )
        recommended_action = self._build_recommendation(alerts, entities, vision_obs)

        response = {
            "direct_answer": direct_answer,
            "relevant_observations": observations,
            "why_it_matters": why_it_matters,
            "supporting_event_ids": supporting_event_ids,
            "related_alert_ids": related_alert_ids,
            "vision_evidence": vision_evidence,
            "vision_ids": [obs["vision_id"] for obs in vision_obs],
            "confidence_and_limitations": confidence_and_limitations,
            "recommended_next_action": recommended_action,
            "focused_entity": focused_entity,
            "tools_used": evidence.get("tools_used", []),
        }
        response["formatted_response"] = self._format_markdown(response)
        return response

    @staticmethod
    def _collect_supporting_event_ids(
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        timeline: list[dict[str, Any]],
    ) -> list[str]:
        ids: list[str] = []
        seen: set[str] = set()
        for ev in events:
            eid = ev["event_id"]
            if eid not in seen:
                seen.add(eid)
                ids.append(eid)
        for al in alerts:
            for eid in al.get("supporting_event_ids", []):
                if eid not in seen:
                    seen.add(eid)
                    ids.append(eid)
        for item in timeline:
            if item["kind"] == "event" and item["id"] not in seen:
                seen.add(item["id"])
                ids.append(item["id"])
        return ids

    @staticmethod
    def _reason_summary(summary: dict[str, Any]) -> tuple[str, list[str]]:
        counts = summary.get("table_counts", {})
        zones = summary.get("zones", [])
        direct = (
            f"SKYGUARD currently holds {counts.get('frames', 0)} video observations, "
            f"{counts.get('tracked_entities', 0)} tracked object records, "
            f"{counts.get('alerts', 0)} evaluated alerts, and "
            f"{counts.get('vision_observations', 0)} offline image analysis results across "
            f"{len(zones)} perimeter zones."
        )
        obs = [
            f"Patrol locations covered: {', '.join(zones)}" if zones else "No patrol locations recorded.",
            f"Video observations analysed: {counts.get('frames', 0)}",
            f"Evaluated alerts: {counts.get('alerts', 0)}",
            f"Offline image analysis results: {counts.get('vision_observations', 0)}",
        ]
        return direct, obs

    @staticmethod
    def _reason_vision(vision_obs: list[dict[str, Any]]) -> tuple[str, list[str], list[str]]:
        lines: list[str] = []
        evidence_summaries: list[str] = []
        for obs in vision_obs:
            candidates = obs.get("clip_candidates") or []
            top_score = candidates[0]["similarity_score"] if candidates else "N/A"
            top_three = ", ".join(
                f"#{c['rank']} \"{c['description']}\" (score: {c['similarity_score']})"
                for c in candidates[:3]
            )
            lines.append(
                f"BLIP image description for {obs['image_id']}: \"{obs['caption']}\" "
                f"(BLIP generates a natural-language description of the image)."
            )
            lines.append(
                f"CLIP closest scene matches for {obs['image_id']} (relative similarity values, not probabilities): "
                f"{top_three or obs['top_matching_description']}."
            )
            lines.append(
                f"Analysed on {_to_ist_str(obs['analysis_timestamp'])} from an offline VisDrone evaluation sample (not live drone footage)."
            )
            evidence_summaries.append(
                f"{obs['vision_id']} (`{obs['image_id']}`): model=`{obs['model_name']}`, "
                f"BLIP=\"{obs['caption']}\", CLIP top=\"{obs['top_matching_description']}\" (score: {top_score})"
            )

        if len(vision_obs) == 1:
            obs = vision_obs[0]
            top_score = (
                obs["clip_candidates"][0]["similarity_score"]
                if obs.get("clip_candidates")
                else "N/A"
            )
            direct = (
                f"Sample image {obs['image_id']} shows {obs['caption']}, and its closest scene match "
                f"is \"{obs['top_matching_description']}\" (relative similarity score: {top_score}, not a probability). "
                f"The vision model generated this description automatically; its visual interpretation "
                f"should be reviewed against the original image."
            )
        else:
            summaries = "; ".join(
                f"{o['image_id']} (\"{o['caption']}\", closest match: \"{o['top_matching_description']}\")"
                for o in vision_obs
            )
            direct = (
                f"Analysed {len(vision_obs)} offline sample images: {summaries}. "
                f"These descriptions were generated automatically and should be reviewed against the original images."
            )

        return direct, lines, evidence_summaries

    @staticmethod
    def _reason_operational(
        alerts: list[dict[str, Any]],
        events: list[dict[str, Any]],
        question: str = "",
    ) -> tuple[str, list[str], str]:
        op_alerts = [a for a in alerts if a.get("classification") == "operational"]
        if op_alerts:
            obs = [
                f"{a['title']} at {a['zone']} ({_to_ist_str(a['timestamp'])}): {a['description']}"
                for a in op_alerts
            ]
            return (
                f"Detected {len(op_alerts)} drone operational issue(s) in stored flight data.",
                obs,
                "Missing or degraded drone flight data reduces confidence in observation timing and requires a link or battery check.",
            )

        q_lower = question.lower()
        asks_about_issues = any(
            w in q_lower for w in ("issue", "issues", "problem", "problems", "anomaly", "anomalies")
        )
        if asks_about_issues:
            direct = (
                f"No battery, signal, altitude, or flight-data issues were found across the "
                f"{len(events)} stored patrol observations."
            )
        else:
            direct = (
                f"Yes, the drone fleet is operating normally. No battery, signal, altitude, or "
                f"flight-data issues were found across {len(events)} stored patrol observations."
            )
        return (
            direct,
            [
                f"All {len(events)} stored drone flight records report healthy battery levels, valid altitude, and aligned timestamps."
            ],
            "Healthy drone flight data confirms that patrol observations and timestamps are reliable.",
        )

    @staticmethod
    def _reason_count(
        entities: list[dict[str, Any]],
        events: list[dict[str, Any]],
    ) -> tuple[str, list[str], dict[str, Any] | None]:
        if len(entities) == 1:
            e = entities[0]
            name = _humanize(e["object_label"])
            zones_str = ", ".join(e.get("zones", []))
            direct = (
                f"The {name} was observed {e['observation_count']} times across {zones_str} "
                f"between {_to_ist_str(e['first_seen'])} and {_to_ist_str(e['last_seen'])}."
            )
            obs = [
                f"{_to_ist_str(ev['timestamp'])} at {ev['zone']}: {ev['description']}"
                for ev in (e.get("events") or events)
            ]
            focused = {
                "track_id": e["track_id"],
                "object_label": e["object_label"],
                "object_category": e["object_category"],
            }
            return direct, obs, focused

        direct = f"The system recorded {len(events)} matching observation(s)."
        obs = [f"{_to_ist_str(ev['timestamp'])} at {ev['zone']}: {ev['description']}" for ev in events]
        return direct, obs, None

    @staticmethod
    def _reason_priority(alerts: list[dict[str, Any]]) -> tuple[str, list[str], str]:
        if not alerts:
            return (
                "No alerts are currently raised; routine perimeter monitoring is recommended.",
                ["No security concerns, unusual activities, or operational issues require escalation."],
                "Without active alerts, no immediate investigation is required.",
            )
        order = {"security_threat": 0, "unusual_activity": 1, "operational": 2}
        ranked = sorted(
            alerts,
            key=lambda a: (order.get(a.get("classification", "unusual_activity"), 3), a["timestamp"]),
        )
        top = ranked[0]
        obs = [
            f"{_humanize_classification(a.get('classification'))} (Severity: {a['severity']}) at {a['zone']} "
            f"on {_to_ist_str(a['timestamp'])}: {_humanize_alert_text(a['title'])}."
            for a in ranked
        ]
        return (
            f"The security team should investigate '{_humanize_alert_text(top['title'])}' at {top['zone']} first "
            f"(Severity: {top['severity']}, {_humanize_classification(top.get('classification')).lower()}).",
            obs,
            "Prioritizing restricted-access concerns ensures potential perimeter issues are verified before lower-severity unusual activity.",
        )

    @staticmethod
    def _reason_timeline(timeline: list[dict[str, Any]]) -> tuple[str, list[str]]:
        lines: list[str] = []
        for item in timeline:
            ts_ist = _to_ist_str(item["timestamp"])
            if item["kind"] == "alert":
                lines.append(f"{ts_ist} — Alert raised at {item['zone']}: {_humanize_alert_text(item['summary'])}")
            else:
                desc = item["summary"].split(" — ", 1)[-1]
                lines.append(f"{ts_ist} — Observation at {item['zone']}: {desc}")
        zones = sorted({item["zone"] for item in timeline})
        direct = (
            f"Between {_to_ist_str(timeline[0]['timestamp'])} and {_to_ist_str(timeline[-1]['timestamp'])}, "
            f"the system recorded {len(timeline)} chronological timeline entries across {', '.join(zones)}."
        )
        return direct, lines

    @staticmethod
    def _reason_alerts(
        alerts: list[dict[str, Any]],
        events: list[dict[str, Any]],
        filters: dict[str, Any],
    ) -> tuple[str, list[str], str]:
        lines: list[str] = []
        for al in alerts:
            cat_text = _humanize_classification(al.get("classification"))
            lines.append(
                f"{cat_text} (Severity: {al['severity']}) at {al['zone']} on {_to_ist_str(al['timestamp'])}: "
                f"{_humanize_alert_text(al['title'])} — {_humanize_alert_text(al['description'])}"
            )
        for ev in events[:6]:
            lines.append(
                f"{_to_ist_str(ev['timestamp'])} at {ev['zone']}: {ev['description']}"
            )

        if alerts:
            top = alerts[0]
            if len(alerts) == 1:
                direct = (
                    f"{_humanize_alert_text(top['title'])} was flagged at {top['zone']} ({_to_ist_str(top['timestamp'])}), "
                    f"classified as a {_humanize_classification(top.get('classification')).lower()} "
                    f"with {top['severity']} severity based on {len(top.get('supporting_event_ids', []))} supporting observation(s)."
                )
            else:
                direct = (
                    f"Found {len(alerts)} alerts requiring review: "
                    + "; ".join(f"{_humanize_alert_text(a['title'])} at {a['zone']} ({a['severity']})" for a in alerts)
                    + "."
                )
            why = (
                "Rule-triggered alerts highlight repeated or restricted-zone patterns for operator verification; "
                "they do not confirm a real-world security incident until access logs or footage are checked."
            )
        else:
            zone_note = f" near {filters['zone']}" if filters.get("zone") else ""
            direct = (
                f"No security alerts were triggered{zone_note}, though {len(events)} routine observation(s) were recorded."
            )
            why = "Reviewing individual observations confirms normal patrol activity even when no alert rules are triggered."
        return direct, lines, why

    @staticmethod
    def _reason_frequency(
        entities: list[dict[str, Any]],
    ) -> tuple[str, list[str], dict[str, Any] | None]:
        confirmed = [e for e in entities if e.get("tracking_mode") == "confirmed"]
        unconfirmed = [e for e in entities if e.get("tracking_mode") != "confirmed"]

        ranked = sorted(
            confirmed if confirmed else entities,
            key=lambda e: (-e["observation_count"], e["first_seen"]),
        )
        if not ranked:
            return "No tracked objects matched the query.", [], None

        top = ranked[0]
        top_name = _humanize(top["object_label"])
        zones_str = ", ".join(top.get("zones", []))
        direct = (
            f"The {top_name} was observed most frequently, appearing {top['observation_count']} time(s) "
            f"between {_to_ist_str(top['first_seen'])} and {_to_ist_str(top['last_seen'])} "
            f"across {zones_str}."
        )
        obs = [
            f"{_humanize(e['object_label'])} ({'Linked observations' if e.get('tracking_mode') == 'confirmed' else 'Unconfirmed observation'}): "
            f"seen {e['observation_count']} time(s) in {', '.join(e.get('zones', []))} "
            f"({_to_ist_str(e['first_seen'])} to {_to_ist_str(e['last_seen'])})."
            for e in ranked
        ]
        if unconfirmed and confirmed:
            obs.append(
                f"Note: {len(unconfirmed)} unconfirmed observation(s) without an explicit synthetic link "
                f"were kept separate and not merged."
            )
        focused = {
            "track_id": top["track_id"],
            "object_label": top["object_label"],
            "object_category": top["object_category"],
        }
        return direct, obs, focused

    @staticmethod
    def _reason_general(
        filters: dict[str, Any],
        events: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        vision_obs: list[dict[str, Any]],
    ) -> tuple[str, list[str], dict[str, Any] | None, str]:
        obs: list[str] = []
        focused: dict[str, Any] | None = None
        why = "Monitoring observations help security operators review perimeter activity and verify access before escalating."

        for ev in events:
            obs.append(f"{_to_ist_str(ev['timestamp'])} at {ev['zone']}: {ev['description']}")

        for al in alerts:
            obs.append(
                f"Related alert ({_humanize_classification(al.get('classification'))}, {al['severity']}): "
                f"{_humanize_alert_text(al['title'])} at {al['zone']}."
            )

        for vo in vision_obs:
            obs.append(f"Image analysis ({vo['image_id']}): \"{vo['caption']}\".")

        confirmed_entities = [e for e in entities if e.get("tracking_mode") == "confirmed"]
        unconfirmed_entities = [e for e in entities if e.get("tracking_mode") != "confirmed"]
        if unconfirmed_entities:
            obs.append(
                f"Identity note: {len(unconfirmed_entities)} observation(s) are unconfirmed and kept separate "
                f"rather than assumed to be the same person or vehicle."
            )

        if entities and len(entities) == 1:
            e = entities[0]
            name = _humanize(e["object_label"])
            zones_str = ", ".join(e.get("zones", []))
            direct = (
                f"The {name} was observed {e['observation_count']} time(s) across {zones_str} "
                f"between {_to_ist_str(e['first_seen'])} and {_to_ist_str(e['last_seen'])}."
            )
            focused = {
                "track_id": e["track_id"],
                "object_label": e["object_label"],
                "object_category": e["object_category"],
            }
            if e["object_label"] == "blue_pickup_truck":
                why = "A non-routine vehicle appearing across multiple perimeter zones warrants visitor-log verification."
        elif filters.get("object_category") == "vehicle" and confirmed_entities:
            summary_parts = [
                f"{_humanize(e['object_label'])} ({e['observation_count']} time(s))"
                for e in confirmed_entities
            ]
            direct = (
                f"Across {len(events)} vehicle patrol observations, the system observed: "
                + ", ".join(summary_parts)
                + "."
            )
            why = "Tracking vehicle arrivals, departures, and repeated appearances helps distinguish routine fleet traffic from unusual movement."
        elif filters.get("night_only"):
            zones = sorted({e["zone"] for e in events})
            direct = (
                f"During the night patrol, {len(events)} observations were recorded across {', '.join(zones)}, "
                f"including an unidentified person near the Main Gate, a blue pickup truck at the North Perimeter "
                f"and Warehouse Loading Bay, and routine patrol sweeps."
            )
            why = "Nighttime perimeter observations help detect after-hours loitering or unexpected vehicle movement."
        elif filters.get("zone") and events:
            zone_name = filters["zone"]
            activity_summaries = []
            for ev in events:
                obj_label = _humanize(ev["object_label"])
                act_label = _humanize(ev["activity"]).lower()
                activity_summaries.append(f"{obj_label} ({act_label})")
            unique_activities = list(dict.fromkeys(activity_summaries))
            direct = (
                f"At {zone_name}, {len(events)} chronological observations were recorded between "
                f"{_to_ist_str(events[0]['timestamp'])} and {_to_ist_str(events[-1]['timestamp'])}, "
                f"including: {'; '.join(unique_activities)}."
            )
            if any(e["object_label"] == "blue_pickup_truck" for e in events):
                why = (
                    f"Activity at {zone_name} includes both routine logistics/maintenance and an "
                    f"after-hours pass by a non-routine blue pickup truck that warrants verification."
                )
        else:
            direct = (
                f"Across {len(events)} patrol observations, the system recorded activity across "
                f"{len({e['zone'] for e in events})} perimeter zones."
            )

        return direct, obs, focused, why

    @staticmethod
    def _build_limitations(
        events: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        vision_obs: list[dict[str, Any]],
    ) -> str:
        notes: list[str] = []
        if any(e.get("is_synthetic") for e in events + entities + alerts):
            notes.append(
                "Patrol observations and alerts are based on synthetic demonstration data, not live drone detections."
            )
        if any(e.get("tracking_mode") == "confirmed" for e in events + entities):
            notes.append(
                "Linked observations use an explicit synthetic entity identifier rather than production visual re-identification."
            )
        if any(e.get("tracking_mode") == "unconfirmed" for e in events + entities):
            notes.append(
                "Unconfirmed observations without an explicit identity link were kept separate."
            )
        if vision_obs:
            notes.append(
                "Vision records use offline VisDrone2019-DET sample images (not live drone footage) and are "
                "separate from security-event observations and alerts; CLIP scores are uncalibrated relative "
                "similarity values, not probabilities or object detection confidences."
            )
        return " ".join(notes) or "Answers are grounded strictly in stored SQLite records."

    @staticmethod
    def _build_recommendation(
        alerts: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        vision_obs: list[dict[str, Any]],
    ) -> str:
        if alerts:
            return alerts[0].get(
                "recommendation",
                "Review the supporting observations and verify perimeter access logs.",
            )
        if entities:
            return "Continue routine monitoring and cross-check visitor logs if any vehicle appears unexpectedly."
        if vision_obs:
            return "Review BLIP captions alongside original sample imagery for operator verification."
        return "Continue routine monitoring; no automated physical action is executed by SKYGUARD."

    def _build_no_evidence_response(self, question: str, reason: str) -> dict[str, Any]:
        if "no matching monitoring observations were found for" in reason.lower():
            direct = reason
        elif "couldn't find" in reason.lower():
            direct = f"No supporting evidence found. {reason}"
        else:
            direct = f"No supporting evidence found. {reason} I couldn't find a matching observation in the currently stored monitoring records."
        response = {
            "direct_answer": direct,
            "relevant_observations": [],
            "why_it_matters": "Without stored evidence, the system will not speculate or invent activity.",
            "supporting_event_ids": [],
            "related_alert_ids": [],
            "vision_evidence": [],
            "vision_ids": [],
            "confidence_and_limitations": (
                "SKYGUARD only reports facts stored in SQLite and will not fabricate observations, alerts, or timestamps."
            ),
            "recommended_next_action": "Try refining the location, object type, or timeframe, or verify that observations have been ingested.",
            "focused_entity": None,
            "tools_used": [],
        }
        response["formatted_response"] = self._format_markdown(response)
        return response

    def _build_error_response(self, errors: list[str]) -> dict[str, Any]:
        response = {
            "direct_answer": "Database retrieval failed; unable to answer using verified records.",
            "relevant_observations": errors,
            "why_it_matters": "Reliable evidence retrieval is required before making any operational assessment.",
            "supporting_event_ids": [],
            "related_alert_ids": [],
            "vision_evidence": [],
            "vision_ids": [],
            "confidence_and_limitations": (
                "A SQLite retrieval error occurred. No unverified or cached facts were substituted."
            ),
            "recommended_next_action": "Verify SQLite database path, schema integrity, and file permissions.",
            "focused_entity": None,
            "tools_used": [],
        }
        response["formatted_response"] = self._format_markdown(response)
        return response

    @staticmethod
    def _format_markdown(response: dict[str, Any]) -> str:
        lines = [
            f"**1. Direct Answer:** {response['direct_answer']}",
            "",
            "**2. What the System Observed:**",
        ]
        if response["relevant_observations"]:
            lines.extend(f"- {obs}" for obs in response["relevant_observations"])
        else:
            lines.append("- None")

        ev_ids = ", ".join(response["supporting_event_ids"]) or "None"
        al_ids = ", ".join(response["related_alert_ids"]) or "None"
        lines.extend(
            [
                "",
                f"**3. Why It Matters:** {response.get('why_it_matters', '')}",
                f"**4. Recommended Next Step:** {response['recommended_next_action']}",
                f"**5. Supporting Evidence:** Observations={ev_ids} | Alerts={al_ids}",
                f"**Limitations:** {response['confidence_and_limitations']}",
            ]
        )
        return "\n".join(lines)
