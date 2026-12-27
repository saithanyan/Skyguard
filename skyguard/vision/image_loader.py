"""Image loading and validation utilities for SKYGUARD vision intelligence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


class ImageLoadError(Exception):
    """Raised when an image file is missing, unsupported, or corrupted."""


def load_image(image_path: Path | str) -> dict[str, Any]:
    """Validate, verify, and load an image as an RGB PIL Image for inference."""
    path = Path(image_path)

    if not path.exists() or not path.is_file():
        raise ImageLoadError(f"Image file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ImageLoadError(
            f"Unsupported image format '{path.suffix}' for file: {path}. "
            f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb_image = img.convert("RGB")
            width, height = rgb_image.size
            img_format = img.format or path.suffix.lstrip(".").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Corrupted or unreadable image '{path}': {exc}") from exc

    return {
        "image": rgb_image,
        "image_path": str(path),
        "width": width,
        "height": height,
        "format": img_format,
    }
