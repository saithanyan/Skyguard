"""Data loading and correlation helpers for the Milestone 1 dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import SIMULATED_FRAMES_PATH, TELEMETRY_PATH


def load_json_file(path: Path) -> dict[str, Any]:
    """Load and parse a JSON file from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_correlated_observations(
    frames_path: Path = SIMULATED_FRAMES_PATH,
    telemetry_path: Path = TELEMETRY_PATH,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load simulated frames and telemetry, returning a correlated DataFrame.

    Returns:
        A tuple of (correlated_df, frames_metadata, telemetry_metadata).
    """
    frames_payload = load_json_file(frames_path)
    telemetry_payload = load_json_file(telemetry_path)

    frames = frames_payload.get("frames", [])
    telemetry = telemetry_payload.get("telemetry", [])

    frames_df = pd.DataFrame(frames)
    telemetry_df = pd.DataFrame(telemetry)

    if frames_df.empty or telemetry_df.empty:
        return pd.DataFrame(), frames_payload.get("metadata", {}), telemetry_payload.get("metadata", {})

    merged = pd.merge(
        frames_df,
        telemetry_df,
        on=["frame_id", "telemetry_id", "timestamp", "drone_id", "zone", "is_synthetic"],
        how="inner",
        validate="one_to_one",
    )

    merged["timestamp_dt"] = pd.to_datetime(merged["timestamp"], utc=True)
    merged = merged.sort_values("timestamp_dt").reset_index(drop=True)

    merged["object_categories"] = merged["detected_objects"].apply(_extract_categories)
    merged["object_labels"] = merged["detected_objects"].apply(_extract_labels)
    merged["primary_category"] = merged["object_categories"].apply(
        lambda cats: cats[0] if cats else "none"
    )

    return (
        merged,
        frames_payload.get("metadata", {}),
        telemetry_payload.get("metadata", {}),
    )


def _extract_categories(detected_objects: list[dict[str, Any]]) -> list[str]:
    """Extract unique object categories for a frame, or ['none'] if empty."""
    if not detected_objects:
        return ["none"]
    categories = [obj.get("category", "unknown") for obj in detected_objects]
    return list(dict.fromkeys(categories))


def _extract_labels(detected_objects: list[dict[str, Any]]) -> str:
    """Format detected object labels as a readable comma-separated string."""
    if not detected_objects:
        return "none"
    return ", ".join(obj.get("label", "unknown") for obj in detected_objects)


def compute_object_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count occurrences of each object category across all simulated frames."""
    if df.empty:
        return pd.DataFrame(columns=["category", "count"])

    exploded = df.explode("object_categories")
    counts = (
        exploded["object_categories"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="count")
    )
    return counts
