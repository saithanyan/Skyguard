"""Grounded reasoning agent analyzing retrieved SQLite evidence for SKYGUARD."""

from __future__ import annotations

from typing import Any, Callable


class ReasoningAgent:
    """Synthesizes evidence-backed security answers from retrieved database records."""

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
                    "monitoring, telemetry, alerts, and stored vision observations."
                ),
            )

        events = evidence.get("events") or []
        alerts = evidence.get("alerts") or []
        entities = evidence.get("entities") or []
        vision_obs = evidence.get("vision_observations") or []
        timeline = evidence.get("timeline") or []
        summary = evidence.get("summary") or {}

        has_any_evidence = bool(events or alerts or entities or vision_obs or timeline or summary.get("table_counts"))
        if not has_any_evidence:
            return self._build_no_evidence_response(
                question=question,
                reason="No matching records were found in the SKYGUARD SQLite database.",
            )

        supporting_event_ids = self._collect_supporting_event_ids(events, alerts, timeline)
        related_alert_ids = [a["alert_id"] for a in alerts]
        if not related_alert_ids and timeline:
            related_alert_ids = [item["id"] for item in timeline if item["kind"] == "alert"]

        focused_entity: dict[str, Any] | None = None
        observations: list[str] = []
        vision_evidence: list[str] = []

        intent_type = intent.get("intent_type", "general_query")

        if intent_type == "database_summary" and summary:
            direct_answer, observations = self._reason_summary(summary)
        elif intent_type == "vision_query":
            if not vision_obs:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No matching vision observations were found in `vision_observations`.",
                )
            direct_answer, vision_evidence = self._reason_vision(vision_obs)
            observations = list(vision_evidence)
        elif intent_type == "timeline_query":
            if not timeline:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No timeline events or alerts matched the requested zone/window.",
                )
            direct_answer, observations = self._reason_timeline(timeline)
        elif intent_type == "alert_query":
            if not alerts:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No alerts matched the requested severity or zone filters.",
                )
            direct_answer, observations = self._reason_alerts(alerts, events)
        elif intent_type == "frequency_query" or (entities and "most frequent" in question.lower()):
            if not entities and not events:
                return self._build_no_evidence_response(
                    question=question,
                    reason="No tracked entities matched the requested criteria.",
                )
            direct_answer, observations, focused_entity = self._reason_frequency(entities, events)
        else:
            if not (events or entities or alerts or vision_obs):
                return self._build_no_evidence_response(
                    question=question,
                    reason="No matching observations were found in the database.",
                )
            direct_answer, observations, focused_entity = self._reason_general(
                question, events, entities, alerts, vision_obs
            )

        if self.llm_synthesizer is not None:
            # Optional LLM phrasing layer receives ONLY grounded evidence, never raw DB access.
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
            "supporting_event_ids": supporting_event_ids,
            "related_alert_ids": related_alert_ids,
            "vision_evidence": vision_evidence,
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
            f"SKYGUARD SQLite currently stores {counts.get('events', 0)} structured events, "
            f"{counts.get('tracked_entities', 0)} tracked entities, {counts.get('alerts', 0)} alerts, "
            f"and {counts.get('vision_observations', 0)} vision observations across "
            f"{len(zones)} monitoring zones."
        )
        obs = [f"Table `{k}`: {v} record(s)" for k, v in counts.items()]
        if zones:
            obs.append(f"Zones covered: {', '.join(zones)}")
        return direct, obs

    @staticmethod
    def _reason_vision(vision_obs: list[dict[str, Any]]) -> tuple[str, list[str]]:
        lines = []
        for obs in vision_obs:
            top_score = (
                obs["clip_candidates"][0]["similarity_score"]
                if obs.get("clip_candidates")
                else "N/A"
            )
            lines.append(
                f"{obs['vision_id']} (`{obs['image_id']}`): BLIP caption=\"{obs['caption']}\"; "
                f"CLIP top match=\"{obs['top_matching_description']}\" (uncalibrated logit={top_score}); "
                f"is_synthetic={obs['is_synthetic']}"
            )
        direct = (
            f"Retrieved {len(vision_obs)} stored vision observation(s) from `vision_observations`."
        )
        return direct, lines

    @staticmethod
    def _reason_timeline(timeline: list[dict[str, Any]]) -> tuple[str, list[str]]:
        lines = [
            f"{item['timestamp']} | {item['kind'].upper()} `{item['id']}` ({item['zone']}): {item['summary']}"
            for item in timeline
        ]
        direct = f"Constructed chronological incident timeline with {len(timeline)} record(s)."
        return direct, lines

    @staticmethod
    def _reason_alerts(
        alerts: list[dict[str, Any]],
        events: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        lines: list[str] = []
        for al in alerts:
            classification = al.get("classification", "unusual_activity")
            lines.append(
                f"Alert `{al['alert_id']}` [{al['severity']} | {classification}] "
                f"({al['rule_name']} in {al['zone']} at {al['timestamp']}): {al['description']} "
                f"(Supporting events: {', '.join(al.get('supporting_event_ids', []))})"
            )
        for ev in events[:5]:
            lines.append(
                f"Supporting event `{ev['event_id']}` ({ev['timestamp']}, {ev['zone']}): {ev['description']}"
            )
        direct = (
            f"Found {len(alerts)} alert(s) matching the query. "
            f"Each alert is grounded in {sum(len(a.get('supporting_event_ids', [])) for a in alerts)} supporting event reference(s)."
        )
        return direct, lines

    @staticmethod
    def _reason_frequency(
        entities: list[dict[str, Any]],
        events: list[dict[str, Any]],
    ) -> tuple[str, list[str], dict[str, Any] | None]:
        confirmed = [e for e in entities if e.get("tracking_mode") == "confirmed"]
        unconfirmed = [e for e in entities if e.get("tracking_mode") != "confirmed"]

        ranked = sorted(
            confirmed if confirmed else entities,
            key=lambda e: (-e["observation_count"], e["first_seen"]),
        )
        if not ranked:
            return "No tracked entities matched.", [], None

        top = ranked[0]
        zones_str = ", ".join(top.get("zones", []))
        direct = (
            f"The most frequently observed confirmed entity is `{top['object_label']}` "
            f"(track `{top['track_id']}`, mode=`{top['tracking_mode']}`), "
            f"observed {top['observation_count']} time(s) between {top['first_seen']} and "
            f"{top['last_seen']} across zone(s): {zones_str}."
        )
        obs = [
            f"Track `{e['track_id']}` (`{e['object_label']}`, {e['tracking_mode']}): "
            f"{e['observation_count']} observation(s) in {', '.join(e.get('zones', []))}"
            for e in ranked
        ]
        if unconfirmed and confirmed:
            obs.append(
                f"Note: {len(unconfirmed)} unconfirmed observation(s) without explicit identity "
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
        question: str,
        events: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        vision_obs: list[dict[str, Any]],
    ) -> tuple[str, list[str], dict[str, Any] | None]:
        obs: list[str] = []
        focused: dict[str, Any] | None = None

        if entities:
            confirmed = [e for e in entities if e.get("tracking_mode") == "confirmed"]
            for e in entities:
                obs.append(
                    f"Entity `{e['track_id']}` (`{e['object_label']}`, {e['tracking_mode']}): "
                    f"{e['observation_count']} obs in {', '.join(e.get('zones', []))}"
                )
            if len(confirmed) == 1:
                focused = {
                    "track_id": confirmed[0]["track_id"],
                    "object_label": confirmed[0]["object_label"],
                    "object_category": confirmed[0]["object_category"],
                }

        for ev in events:
            obs.append(
                f"Event `{ev['event_id']}` ({ev['timestamp']}, {ev['zone']}, "
                f"track={ev.get('track_id') or 'none'}/{ev['tracking_mode']}): {ev['description']}"
            )

        for al in alerts:
            obs.append(
                f"Alert `{al['alert_id']}` [{al['severity']} | {al.get('classification', 'unusual_activity')}]: "
                f"{al['title']}"
            )

        for vo in vision_obs:
            obs.append(
                f"Vision `{vo['vision_id']}` (`{vo['image_id']}`): {vo['caption']}"
            )

        if entities and len(entities) == 1:
            e = entities[0]
            direct = (
                f"`{e['object_label']}` (track `{e['track_id']}`, {e['tracking_mode']}) "
                f"was observed {e['observation_count']} time(s) across {', '.join(e.get('zones', []))} "
                f"from {e['first_seen']} to {e['last_seen']}."
            )
            focused = {
                "track_id": e["track_id"],
                "object_label": e["object_label"],
                "object_category": e["object_category"],
            }
        else:
            direct = (
                f"Retrieved {len(events)} event(s), {len(entities)} tracked entity record(s), "
                f"and {len(alerts)} alert(s) from SQLite."
            )
        return direct, obs, focused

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
                "Stored event/alert evidence is synthetic simulated data (`is_synthetic=True`), not live drone detections."
            )
        if any(e.get("tracking_mode") == "unconfirmed" for e in events + entities):
            notes.append(
                "Some records have `unconfirmed` tracking mode and were not merged across frames."
            )
        if vision_obs:
            notes.append(
                "Vision records use offline VisDrone sample images; CLIP scores are uncalibrated similarity logits, not object detection probabilities."
            )
        notes.append(
            "Analysis is generated deterministically over parameterized SQLite query results."
        )
        return " ".join(notes)

    @staticmethod
    def _build_recommendation(
        alerts: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        vision_obs: list[dict[str, Any]],
    ) -> str:
        if alerts:
            return alerts[0].get(
                "recommendation",
                "Review the supporting events and verify perimeter access logs.",
            )
        if entities:
            return "Continue routine monitoring; no automated physical action is executed by SKYGUARD."
        if vision_obs:
            return "Review BLIP captions alongside original sample imagery for operator verification."
        return "No action required."

    def _build_no_evidence_response(self, question: str, reason: str) -> dict[str, Any]:
        response = {
            "direct_answer": f"No supporting evidence found. {reason}",
            "relevant_observations": [],
            "supporting_event_ids": [],
            "related_alert_ids": [],
            "vision_evidence": [],
            "confidence_and_limitations": (
                "SKYGUARD only reports facts stored in SQLite and will not fabricate events, alerts, or timestamps."
            ),
            "recommended_next_action": "Refine the query with a valid zone, object category, timeframe, or image ID.",
            "focused_entity": None,
            "tools_used": [],
        }
        response["formatted_response"] = self._format_markdown(response)
        return response

    def _build_error_response(self, errors: list[str]) -> dict[str, Any]:
        response = {
            "direct_answer": "Database retrieval failed; unable to answer using verified records.",
            "relevant_observations": errors,
            "supporting_event_ids": [],
            "related_alert_ids": [],
            "vision_evidence": [],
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
            f"**Direct Answer:** {response['direct_answer']}",
            "",
            "**Relevant Observations:**",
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
                f"**Supporting Event IDs:** {ev_ids}",
                f"**Related Alert IDs:** {al_ids}",
                f"**Confidence & Limitations:** {response['confidence_and_limitations']}",
                f"**Recommended Next Action:** {response['recommended_next_action']}",
            ]
        )
        return "\n".join(lines)
