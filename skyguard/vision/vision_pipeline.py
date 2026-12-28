"""End-to-end vision analysis pipeline combining image loading, BLIP, CLIP, and SQLite."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import DEFAULT_CLIP_CANDIDATES, DEFAULT_MISSION_ID
from database.db import SkyguardDatabase
from vision.blip_captioner import BlipCaptioner
from vision.clip_analyzer import ClipAnalyzer
from vision.image_loader import load_image


def _deterministic_vision_id(
    image_id: str,
    model_name: str,
    mission_id: str = DEFAULT_MISSION_ID,
) -> str:
    """Create a deterministic vision_id scoped by mission, image, and model."""
    key = (
        f"{image_id}|{model_name}"
        if mission_id == DEFAULT_MISSION_ID
        else f"{mission_id}|{image_id}|{model_name}"
    )
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10].upper()
    return f"VIS-OBS-{digest}"


class VisionPipeline:
    """Orchestrates image loading, BLIP captioning, CLIP matching, and optional DB storage."""

    def __init__(
        self,
        db: SkyguardDatabase | None = None,
        blip_captioner: BlipCaptioner | None = None,
        clip_analyzer: ClipAnalyzer | None = None,
    ) -> None:
        self.db = db
        self.blip_captioner = blip_captioner or BlipCaptioner(device="cpu")
        self.clip_analyzer = clip_analyzer or ClipAnalyzer(device="cpu")

    def analyze_image(
        self,
        image_path: Path | str,
        image_id: str | None = None,
        candidate_descriptions: list[str] | None = None,
        is_synthetic: bool = False,
        persist: bool = True,
        mission_id: str = DEFAULT_MISSION_ID,
    ) -> dict[str, Any]:
        """Load an image, run BLIP + CLIP, and optionally persist to `vision_observations`."""
        loaded = load_image(image_path)
        rgb_image = loaded["image"]
        resolved_image_id = image_id or Path(loaded["image_path"]).stem

        blip_result = self.blip_captioner.generate_caption(rgb_image)
        clip_result = self.clip_analyzer.rank_descriptions(
            rgb_image,
            candidate_descriptions=candidate_descriptions or DEFAULT_CLIP_CANDIDATES,
        )

        combined_model_name = f"{blip_result['model_name']} + {clip_result['model_name']}"
        record = {
            "vision_id": _deterministic_vision_id(
                resolved_image_id, combined_model_name, mission_id=mission_id
            ),
            "image_id": resolved_image_id,
            "image_path": loaded["image_path"],
            "caption": blip_result["caption"],
            "clip_candidates": clip_result["ranked_candidates"],
            "top_matching_description": clip_result["top_match"],
            "model_name": combined_model_name,
            "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
            "is_synthetic": bool(is_synthetic),
        }

        if persist and self.db is not None:
            self.db.upsert_vision_observation(record, mission_id=mission_id)

        return record
