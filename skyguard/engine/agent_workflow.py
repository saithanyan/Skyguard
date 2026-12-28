"""Deterministic agent orchestration workflow for SKYGUARD Milestone 4."""

from __future__ import annotations

import re
from typing import Any

from agents.conversation_memory import ConversationMemory
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from config.settings import MONITORING_ZONES


_DOMAIN_KEYWORDS = (
    "vehicle",
    "vehicles",
    "truck",
    "car",
    "van",
    "suv",
    "sedan",
    "person",
    "people",
    "pedestrian",
    "guard",
    "worker",
    "loiter",
    "loitering",
    "alert",
    "alerts",
    "event",
    "events",
    "entity",
    "entities",
    "track",
    "zone",
    "gate",
    "warehouse",
    "perimeter",
    "fence",
    "parking",
    "drone",
    "telemetry",
    "vision",
    "blip",
    "clip",
    "caption",
    "image",
    "timeline",
    "incident",
    "summary",
    "database",
    "threat",
    "unusual",
    "observed",
    "appeared",
    "security",
    "night",
    "patrol",
    "suspicious",
    "operational",
    "issues",
    "investigate",
    "first",
    "before",
    "after",
    "operating",
    "normally",
    "battery",
    "signal",
    "health",
)


class AgentWorkflow:
    """Coordinates question understanding, tool selection, retrieval, reasoning, and memory."""

    def __init__(
        self,
        retrieval_agent: RetrievalAgent,
        reasoning_agent: ReasoningAgent,
        memory: ConversationMemory,
    ) -> None:
        self.retrieval_agent = retrieval_agent
        self.reasoning_agent = reasoning_agent
        self.memory = memory
        self.mission_id = retrieval_agent.mission_id

    def run(self, question: str) -> dict[str, Any]:
        """Execute the full Milestone 4 reasoning workflow for a user question."""
        self.memory.ensure_mission(self.retrieval_agent.mission_id)
        intent = self.understand_question(question)
        tools = self.identify_tools(intent)
        query_plan = {"tools": tools, "filters": intent["filters"]}

        if not tools:
            evidence: dict[str, Any] = {
                "events": [],
                "alerts": [],
                "entities": [],
                "vision_observations": [],
                "timeline": [],
                "summary": {},
                "tools_used": [],
                "errors": [],
            }
        else:
            evidence = self.retrieval_agent.retrieve(query_plan)

        response = self.reasoning_agent.reason(
            question=question,
            intent=intent,
            evidence=evidence,
        )
        self.memory.record_turn(
            question=question,
            filters=intent["filters"],
            evidence=evidence,
            response=response,
        )
        return response

    def understand_question(self, question: str) -> dict[str, Any]:
        """Parse user intent and filters, then resolve follow-up references via memory."""
        q_lower = question.lower()
        filters: dict[str, Any] = {}

        # Zone extraction
        for zone in MONITORING_ZONES:
            if zone.lower() in q_lower:
                filters["zone"] = zone
                break
        if "zone" not in filters:
            if "warehouse" in q_lower:
                filters["zone"] = "Warehouse Loading Bay"
            elif "main gate" in q_lower or "gate" in q_lower:
                filters["zone"] = "Main Gate"
            elif "parking" in q_lower:
                filters["zone"] = "Parking Lot"
            elif "north" in q_lower:
                filters["zone"] = "North Perimeter"
            elif "east" in q_lower:
                filters["zone"] = "East Fence"

        # Object category & label extraction
        if any(w in q_lower for w in ("vehicle", "vehicles", "truck", "car", "van", "suv", "sedan")):
            filters["object_category"] = "vehicle"
        elif any(w in q_lower for w in ("person", "people", "pedestrian", "guard", "worker")):
            filters["object_category"] = "person"

        if "blue truck" in q_lower or "blue pickup" in q_lower:
            filters["object_category"] = "vehicle"
            filters["object_label"] = "blue_pickup_truck"
        elif "delivery van" in q_lower:
            filters["object_category"] = "vehicle"
            filters["object_label"] = "delivery_van"
        elif "patrol suv" in q_lower:
            filters["object_category"] = "vehicle"
            filters["object_label"] = "security_patrol_suv"
        elif "unidentified" in q_lower or "unknown" in q_lower:
            filters["object_label"] = "unknown_pedestrian"

        # Severity extraction
        for sev in ("high", "medium", "low"):
            if re.search(rf"\b{sev}\b", q_lower):
                filters["severity"] = sev.upper()
                break

        # Detect explicit unknown location phrases on monitoring queries (e.g. "What happened on the rooftop helipad?")
        if "zone" not in filters and any(
            w in q_lower
            for w in ("happened", "observed", "seen", "activity", "activities", "anything", "patrol", "alert", "vehicle", "person")
        ):
            loc_match = re.search(
                r"\b(?:on|at|in|near)\s+(?:the\s+)?([a-z][a-z0-9\s]{2,30}?)(?:\?|$|\b(?:today|tonight|yesterday|last)\b)",
                q_lower,
            )
            if loc_match:
                candidate_loc = loc_match.group(1).strip()
                if candidate_loc not in ("night patrol", "first analysed image", "first analyzed image", "patrol", "database"):
                    filters["unknown_zone"] = candidate_loc
                    filters["zone"] = candidate_loc
        # Explicit IDs
        trk_match = re.search(r"\b(TRK-(?:U-)?\d{4})\b", question, re.IGNORECASE)
        if trk_match:
            filters["track_id"] = trk_match.group(1).upper()

        alt_match = re.search(r"\b(ALT-[A-Z0-9]+)\b", question, re.IGNORECASE)
        if alt_match:
            filters["alert_id"] = alt_match.group(1).upper()

        vis_match = re.search(r"\b(VIS-\d{4})\b", question, re.IGNORECASE)
        if vis_match:
            filters["image_id"] = vis_match.group(1).upper()
        elif "first" in q_lower and any(w in q_lower for w in ("image", "vision", "analysed", "analyzed")):
            filters["image_id"] = "VIS-0001"

        if "night" in q_lower or "midnight" in q_lower:
            filters["night_only"] = True

        # Resolve conversational follow-up references ("it", "which one", "there", etc.)
        resolved_filters = self.memory.resolve_follow_up(question, filters)

        # Determine intent type
        has_domain_signal = (
            any(kw in q_lower for kw in _DOMAIN_KEYWORDS)
            or bool(resolved_filters)
        )

        if not has_domain_signal:
            intent_type = "out_of_scope"
        elif any(w in q_lower for w in ("summary", "overview", "database", "how many records")):
            intent_type = "database_summary"
        elif any(w in q_lower for w in ("vision", "blip", "clip", "caption", "image")) or "image_id" in resolved_filters:
            intent_type = "vision_query"
        elif any(
            w in q_lower
            for w in (
                "operational issue",
                "operational issues",
                "drone health",
                "telemetry issue",
                "operating normally",
                "battery",
                "signal",
            )
        ):
            intent_type = "operational_query"
        elif any(w in q_lower for w in ("investigate first", "priority", "prioritize", "what should the security team")):
            intent_type = "priority_query"
        elif any(w in q_lower for w in ("timeline", "chronological", "sequence", "incident", "before and after")):
            intent_type = "timeline_query"
        elif any(w in q_lower for w in ("alert", "alerts", "severity", "why was", "loitering", "suspicious")) or "alert_id" in resolved_filters:
            intent_type = "alert_query"
        elif any(w in q_lower for w in ("how many times", "how many observations", "count of")):
            intent_type = "count_query"
        elif any(w in q_lower for w in ("most frequent", "most often", "which one", "repeated")):
            intent_type = "frequency_query"
        else:
            intent_type = "general_query"

        return {
            "intent_type": intent_type,
            "filters": resolved_filters,
            "question_lower": q_lower,
        }

    @staticmethod
    def identify_tools(intent: dict[str, Any]) -> list[str]:
        """Select the minimal set of safe retrieval tools for the parsed intent."""
        intent_type = intent["intent_type"]
        filters = intent.get("filters", {})

        if intent_type == "out_of_scope":
            return []
        if intent_type == "database_summary":
            return ["get_database_summary"]
        if intent_type == "vision_query":
            return ["search_vision_observations"]
        if intent_type == "timeline_query":
            return ["get_incident_timeline"]
        if intent_type == "operational_query":
            return ["search_alerts", "search_events"]
        if intent_type == "priority_query":
            return ["search_alerts", "get_entity_history"]
        if intent_type == "alert_query":
            if "suspicious" in (intent.get("question_lower") or ""):
                return ["search_alerts", "search_events"]
            return ["search_alerts"]
        if intent_type in ("frequency_query", "count_query"):
            return ["get_entity_history", "search_events"]

        if filters.get("unknown_zone"):
            return ["search_events", "search_alerts"]
        if filters.get("track_id") or filters.get("object_label") or filters.get("object_category"):
            return ["search_events", "get_entity_history"]
        return ["search_events", "get_entity_history", "search_alerts"]
