"""Public facade for the SKYGUARD Drone Security Analyst Agent (mission-isolated)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable

from agents.conversation_memory import ConversationMemory
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from config.settings import DEFAULT_MISSION_ID
from database.db import SkyguardDatabase
from engine.agent_workflow import AgentWorkflow


class SecurityAnalystAgent:
    """Answers natural-language security questions grounded in mission-isolated SQLite evidence."""

    def __init__(
        self,
        db: SkyguardDatabase | None = None,
        mission_id: str = DEFAULT_MISSION_ID,
        llm_synthesizer: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("mission_id must be a non-empty string.")
        self.db = db or SkyguardDatabase()
        self.mission_id = mission_id.strip()
        self.memory = ConversationMemory(mission_id=self.mission_id)
        self.retrieval_agent = RetrievalAgent(self.db, mission_id=self.mission_id)
        self.reasoning_agent = ReasoningAgent(llm_synthesizer=llm_synthesizer)
        self.workflow = AgentWorkflow(
            retrieval_agent=self.retrieval_agent,
            reasoning_agent=self.reasoning_agent,
            memory=self.memory,
        )

    def set_mission(self, mission_id: str) -> None:
        """Switch active mission and isolate/reset conversation memory."""
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("mission_id must be a non-empty string.")
        mid = mission_id.strip()
        if mid != self.mission_id:
            self.mission_id = mid
            self.memory.ensure_mission(mid)
            self.retrieval_agent = RetrievalAgent(self.db, mission_id=mid)
            self.workflow = AgentWorkflow(
                retrieval_agent=self.retrieval_agent,
                reasoning_agent=self.reasoning_agent,
                memory=self.memory,
            )

    def ask(
        self,
        question: str,
        video_evidence: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Process a natural-language question and return a grounded structured response."""
        q_lower = (question or "").lower()
        candidates = self._normalize_video_candidates(video_evidence)
        selected_video, matched_by_name, ambiguous = self._select_video_evidence(q_lower, candidates)

        # If the user explicitly asks about an .mp4 file that does not exist in this mission
        mp4_mentions = re.findall(r"[A-Za-z0-9_.-]+\.mp4", question or "", flags=re.IGNORECASE)
        if mp4_mentions and not matched_by_name:
            missing_name = mp4_mentions[0]
            avail = ", ".join(v.get("filename", "") for v in candidates if v.get("filename"))
            avail_note = f" Available videos in this mission: {avail}." if avail else " No uploaded videos exist in this mission."
            return {
                "direct_answer": f"No persisted video named '{missing_name}' was found in the active mission.{avail_note}",
                "relevant_observations": [],
                "supporting_event_ids": [],
                "related_alert_ids": [],
                "vision_ids": [],
                "vision_evidence": [],
                "evidence_source": "video",
                "video_filename": missing_name,
                "video_timestamps": [],
                "video_frame_count": 0,
                "why_it_matters": "SKYGUARD only reports evidence persisted for the active mission and will not substitute another video or mission.",
                "confidence_and_limitations": "No matching video record was found in SQLite for this mission.",
                "recommended_next_action": "Verify the filename or upload the MP4 clip to the active mission.",
            }

        if ambiguous and self._is_video_intent(q_lower, candidates):
            names = ", ".join(v.get("filename", "unnamed.mp4") for v in candidates)
            return {
                "direct_answer": (
                    f"Multiple uploaded videos exist in this mission ({names}). "
                    "Please specify which video filename you want to inspect."
                ),
                "relevant_observations": [],
                "supporting_event_ids": [],
                "related_alert_ids": [],
                "vision_ids": [],
                "vision_evidence": [],
                "evidence_source": "video",
                "video_filename": "",
                "video_timestamps": [],
                "video_frame_count": 0,
                "why_it_matters": "Specifying the video filename prevents mixing visual observations across separate recordings.",
                "confidence_and_limitations": "Ambiguous video reference with multiple persisted videos in the active mission.",
                "recommended_next_action": f"Re-ask specifying one of: {names}.",
            }

        if self._should_use_video_evidence(question, selected_video, matched_by_name=matched_by_name):
            assert selected_video is not None
            return self._answer_from_video_evidence(question, selected_video)

        self.memory.last_evidence_source = "database"
        return self.workflow.run(question)

    @staticmethod
    def _normalize_video_candidates(
        video_evidence: dict[str, Any] | list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if not video_evidence:
            return []
        if isinstance(video_evidence, list):
            return [v for v in video_evidence if isinstance(v, dict)]
        if isinstance(video_evidence, dict):
            return [video_evidence]
        return []

    def _select_video_evidence(
        self,
        q_lower: str,
        candidates: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, bool, bool]:
        """Return (selected_video, matched_by_filename, is_ambiguous_multi_video)."""
        if not candidates:
            return None, False, False

        for v in candidates:
            fname = str(v.get("filename") or "").strip()
            if not fname:
                continue
            fname_l = fname.lower()
            stem_l = Path(fname).stem.lower()
            if fname_l in q_lower or (len(stem_l) >= 3 and re.search(rf"\b{re.escape(stem_l)}\b", q_lower)):
                return v, True, False

        if len(candidates) == 1:
            return candidates[0], False, False

        if self.memory.last_evidence_source == "video" and self.memory.last_video_filename:
            for v in candidates:
                if str(v.get("filename", "")).lower() == self.memory.last_video_filename.lower():
                    return v, False, False

        return None, False, True

    @staticmethod
    def _is_explicit_mission_db_query(q_lower: str) -> bool:
        explicit_mission_db_cues = (
            "entire mission",
            "whole mission",
            "across the mission",
            "mission-wide",
            "mission database",
            "stored records",
            "patrol log",
            "database summary",
            "all alerts",
            "security concerns",
            "tracked object",
            "main gate",
            "warehouse",
            "north perimeter",
            "east fence",
            "parking lot",
        )
        return any(cue in q_lower for cue in explicit_mission_db_cues)

    def _is_video_intent(
        self,
        q_lower: str,
        candidates: list[dict[str, Any]],
    ) -> bool:
        if self._is_explicit_mission_db_query(q_lower):
            return False
        explicit_video_cues = (
            "video",
            "clip",
            "footage",
            "uploaded",
            "this video",
            "timestamps",
            "sampled frame",
            "frames",
        )
        if any(cue in q_lower for cue in explicit_video_cues):
            return True
        video_subject_cues = (
            "what is visible",
            "visible in",
            "what did you see",
            "what happened",
            "entered the facility",
            "enter the facility",
            "entered",
            "enter",
            "exit",
            "exited",
            "leave",
            "left",
            "facility",
            "entrance",
            "direction",
            "movement",
            "moving",
            "identity",
            "identify",
            "visible in this",
            "vehicle activity",
        )
        return any(cue in q_lower for cue in video_subject_cues)

    def _should_use_video_evidence(
        self,
        question: str,
        video_evidence: dict[str, Any] | None,
        *,
        matched_by_name: bool = False,
    ) -> bool:
        """Route video-specific and video follow-up questions strictly to active video evidence."""
        if not video_evidence:
            return False
        q = (question or "").lower()

        if matched_by_name:
            return True

        if self._is_explicit_mission_db_query(q):
            return False

        if self._is_video_intent(q, [video_evidence]):
            return True

        if self.memory.last_evidence_source == "video":
            followup_cues = (
                r"\bit\b",
                r"\bthat\b",
                r"\bthe vehicle\b",
                r"\bthe truck\b",
                r"\bthe person\b",
                r"\bthe man\b",
                r"\bconfirm\b",
                r"\bwhat else\b",
                r"\bwhich\b",
            )
            if any(re.search(pat, q) for pat in followup_cues):
                return True

        return False

    def _answer_from_video_evidence(
        self,
        question: str,
        video_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """Answer video-specific questions strictly from extracted frame captions and CLIP scores."""
        filename = video_evidence.get("filename", "uploaded_video.mp4")
        frames = video_evidence.get("frames", [])
        q_lower = (question or "").lower()

        self.memory.last_evidence_source = "video"
        self.memory.last_video_filename = filename

        if not frames:
            return {
                "direct_answer": f"No analysed frames are available for uploaded video '{filename}'.",
                "relevant_observations": [],
                "supporting_event_ids": [],
                "related_alert_ids": [],
                "why_it_matters": "Video analysis must complete before frame-level evidence can be reviewed.",
                "confidence_and_limitations": "Session-scoped video analysis only; no frames extracted.",
                "recommended_next_action": "Upload and analyse an MP4 clip in Vision Intelligence.",
            }

        matching_frames = frames
        if any(w in q_lower for w in ("vehicle", "truck", "car", "pickup", "van", "it")):
            filtered = [
                f
                for f in frames
                if any(
                    w in (f.get("caption", "") + " " + f.get("top_match", "")).lower()
                    for w in ("car", "truck", "vehicle", "pickup", "van", "bus")
                )
            ]
            if filtered:
                matching_frames = filtered
        elif any(w in q_lower for w in ("entrance", "gate", "person", "pedestrian", "man", "woman", "people")):
            filtered = [
                f
                for f in frames
                if any(
                    w in (f.get("caption", "") + " " + f.get("top_match", "")).lower()
                    for w in ("person", "man", "woman", "pedestrian", "people", "gate", "entrance", "walking", "standing")
                )
            ]
            if filtered:
                matching_frames = filtered

        observations = []
        for f in matching_frames:
            frame_dets = f.get("detections") or []
            det_str = ""
            if frame_dets:
                det_items = ", ".join(
                    f"{d.get('track_id') or 'det'}:{d['class_name']}({d['confidence']:.2f})"
                    for d in frame_dets
                )
                det_str = f" | YOLO detections (visual_unverified): [{det_items}]"
            observations.append(
                f"[{f['timestamp_label']}] Visual observation from '{filename}' — "
                f"BLIP caption: \"{f['caption']}\" | "
                f"Model CLIP match: \"{f['top_match']}\" (relative similarity: {f.get('top_score')}, not a probability){det_str}."
            )
        ts_list = ", ".join(f["timestamp_label"] for f in matching_frames[:10])
        if len(matching_frames) > 10:
            ts_list += f" (+{len(matching_frames) - 10} more)"

        asks_unverifiable_motion_or_id = any(
            kw in q_lower
            for kw in (
                "enter",
                "entered",
                "exit",
                "exited",
                "leave",
                "left",
                "facility",
                "direction",
                "movement",
                "moving",
                "identity",
                "identify",
                "license",
                "plate",
                "confirm",
            )
        )
        if asks_unverifiable_motion_or_id:
            direct_answer = (
                f"Cannot confirm from the sampled frames of uploaded video '{filename}' whether the observed "
                f"object entered or exited the facility, its continuous movement, or its verified identity. "
                f"The ~1 FPS visual observations at timestamps ({ts_list}) show: {video_evidence.get('summary', '')}"
            )
        else:
            direct_answer = (
                f"Based strictly on sampled frames from uploaded video '{filename}' ({video_evidence.get('time_span', '')}), "
                f"{video_evidence.get('summary', '')} Relevant timestamps: {ts_list}."
            )

        return {
            "direct_answer": direct_answer,
            "relevant_observations": observations,
            "supporting_event_ids": [],
            "related_alert_ids": [],
            "vision_ids": [f"{filename}@{f['timestamp_label']}" for f in matching_frames],
            "vision_evidence": [f"{filename} @ {f['timestamp_label']}: {f['caption']}" for f in matching_frames],
            "evidence_source": "video",
            "video_filename": filename,
            "video_timestamps": [f["timestamp_label"] for f in matching_frames],
            "video_frame_count": len(matching_frames),
            "why_it_matters": (
                "Visual observations (BLIP captions) and model-generated interpretations (CLIP similarity rankings) "
                "from isolated ~1 FPS frames cannot establish continuous movement, facility entry/exit, verified identity, "
                "or a confirmed security threat."
            ),
            "confidence_and_limitations": (
                f"Derived exclusively from {len(frames)} frame(s) sampled at ~1 FPS from '{filename}'. "
                "Events occurring between sampled frames may be missed, and CLIP scores are uncalibrated similarity values."
            ),
            "recommended_next_action": (
                f"Review the full video playback of '{filename}' around timestamps ({ts_list}) before drawing conclusions."
            ),
        }

    def reset_memory(self) -> None:
        """Clear session conversation history and follow-up context."""
        self.memory.clear()
