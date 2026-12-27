"""BLIP image captioning wrapper for SKYGUARD Milestone 3."""

from __future__ import annotations

from typing import Any

from PIL import Image

from config.settings import BLIP_MODEL_NAME


class BlipCaptionerError(Exception):
    """Raised when BLIP model loading or caption inference fails."""


class BlipCaptioner:
    """Generates natural-language captions from aerial images using pretrained BLIP."""

    def __init__(
        self,
        model_name: str = BLIP_MODEL_NAME,
        device: str = "cpu",
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._processor = processor
        self._model = model

    def load_model(self) -> None:
        """Lazy-load pretrained BLIP processor and model onto the configured device."""
        if self._processor is not None and self._model is not None:
            return
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            self._processor = BlipProcessor.from_pretrained(self.model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            raise BlipCaptionerError(
                f"Failed to load BLIP model '{self.model_name}': {exc}"
            ) from exc

    def generate_caption(
        self,
        image: Image.Image,
        max_new_tokens: int = 40,
    ) -> dict[str, Any]:
        """Generate a structured natural-language caption for a PIL RGB image."""
        self.load_model()
        try:
            import torch

            inputs = self._processor(images=image, return_tensors="pt")
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            with torch.no_grad():
                output_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)

            caption = self._processor.decode(output_ids[0], skip_special_tokens=True).strip()
        except Exception as exc:
            raise BlipCaptionerError(f"BLIP caption generation failed: {exc}") from exc

        return {
            "caption": caption,
            "model_name": self.model_name,
            "device": self.device,
            "task": "image_captioning",
        }
