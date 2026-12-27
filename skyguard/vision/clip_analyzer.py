"""CLIP image-text similarity analyzer for SKYGUARD Milestone 3."""

from __future__ import annotations

from typing import Any

from PIL import Image

from config.settings import CLIP_MODEL_NAME, DEFAULT_CLIP_CANDIDATES


class ClipAnalyzerError(Exception):
    """Raised when CLIP model loading or similarity inference fails."""


class ClipAnalyzer:
    """Ranks candidate scene descriptions against an image using CLIP similarity.

    Note: Similarity scores reflect uncalibrated image-text cosine similarity / logits,
    NOT calibrated probabilities or bounding-box object detection confidences.
    """

    def __init__(
        self,
        model_name: str = CLIP_MODEL_NAME,
        device: str = "cpu",
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._processor = processor
        self._model = model

    def load_model(self) -> None:
        """Lazy-load pretrained CLIP processor and model onto the configured device."""
        if self._processor is not None and self._model is not None:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor

            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            raise ClipAnalyzerError(
                f"Failed to load CLIP model '{self.model_name}': {exc}"
            ) from exc

    def rank_descriptions(
        self,
        image: Image.Image,
        candidate_descriptions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compare an image against candidate descriptions and return ranked similarity scores."""
        candidates = candidate_descriptions or DEFAULT_CLIP_CANDIDATES
        if not candidates:
            raise ValueError("candidate_descriptions must be a non-empty list.")

        self.load_model()
        try:
            import torch

            inputs = self._processor(
                text=candidates,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                raw_scores = outputs.logits_per_image[0].detach().cpu().tolist()
        except Exception as exc:
            raise ClipAnalyzerError(f"CLIP similarity inference failed: {exc}") from exc

        paired = sorted(
            zip(candidates, raw_scores),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked_candidates = [
            {
                "rank": idx,
                "description": desc,
                "similarity_score": round(float(score), 4),
            }
            for idx, (desc, score) in enumerate(paired, start=1)
        ]

        return {
            "model_name": self.model_name,
            "device": self.device,
            "task": "image_text_similarity_matching",
            "is_calibrated_probability": False,
            "note": (
                "CLIP scores are uncalibrated image-text similarity logits, "
                "not object detection confidences or calibrated probabilities."
            ),
            "top_match": ranked_candidates[0]["description"],
            "ranked_candidates": ranked_candidates,
        }
