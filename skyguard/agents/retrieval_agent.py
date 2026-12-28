"""Retrieval agent executing safe parameterized database tools for SKYGUARD."""

from __future__ import annotations

from typing import Any

from agents.tools import AgentToolkit
from config.settings import DEFAULT_MISSION_ID
from database.db import SkyguardDatabase


class RetrievalAgent:
    """Executes selected mission-isolated database tools and aggregates grounded evidence."""

    def __init__(
        self,
        db: SkyguardDatabase,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> None:
        self.mission_id = mission_id
        self.toolkit = AgentToolkit(db, mission_id=mission_id)

    def retrieve(self, query_plan: dict[str, Any]) -> dict[str, Any]:
        """Run the tools specified in `query_plan` and return collected evidence."""
        tools_to_run: list[str] = query_plan.get("tools", [])
        filters: dict[str, Any] = query_plan.get("filters", {})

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

        for tool_name in tools_to_run:
            if tool_name == "search_events":
                res = self.toolkit.search_events(
                    start_time=filters.get("start_time"),
                    end_time=filters.get("end_time"),
                    zone=filters.get("zone"),
                    object_category=filters.get("object_category"),
                    track_id=filters.get("track_id"),
                    object_label=filters.get("object_label"),
                )
                evidence["events"] = res["data"]
            elif tool_name == "search_alerts":
                res = self.toolkit.search_alerts(
                    severity=filters.get("severity"),
                    zone=filters.get("zone"),
                    alert_id=filters.get("alert_id"),
                )
                evidence["alerts"] = res["data"]
            elif tool_name == "get_entity_history":
                res = self.toolkit.get_entity_history(
                    track_id=filters.get("track_id"),
                    object_category=filters.get("object_category"),
                    object_label=filters.get("object_label"),
                    confirmed_only=filters.get("confirmed_only", False),
                    min_observations=filters.get("min_observations"),
                )
                evidence["entities"] = res["data"]
            elif tool_name == "search_vision_observations":
                res = self.toolkit.search_vision_observations(
                    image_id=filters.get("image_id"),
                    keyword=filters.get("vision_keyword"),
                )
                evidence["vision_observations"] = res["data"]
            elif tool_name == "get_incident_timeline":
                res = self.toolkit.get_incident_timeline(
                    zone=filters.get("zone"),
                    start_time=filters.get("start_time"),
                    end_time=filters.get("end_time"),
                )
                evidence["timeline"] = res["data"]
            elif tool_name == "get_database_summary":
                res = self.toolkit.get_database_summary()
                evidence["summary"] = res["data"]
            else:
                continue

            evidence["tools_used"].append(tool_name)
            if not res["ok"] and res["error"]:
                evidence["errors"].append(res["error"])

        # If alerts were retrieved without explicit search_events, also fetch supporting events
        # so the reasoning agent can inspect the underlying records directly.
        if evidence["alerts"] and not evidence["events"] and not evidence["errors"]:
            supporting_ids = {
                eid
                for alert in evidence["alerts"]
                for eid in alert.get("supporting_event_ids", [])
            }
            if supporting_ids:
                all_ev = self.toolkit.search_events(zone=filters.get("zone"))
                if all_ev["ok"]:
                    evidence["events"] = [
                        ev for ev in all_ev["data"] if ev["event_id"] in supporting_ids
                    ]
                    if "search_events" not in evidence["tools_used"]:
                        evidence["tools_used"].append("search_events")

        return evidence
