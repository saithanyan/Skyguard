"""Central configuration settings for the SKYGUARD platform."""

from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"

SIMULATED_FRAMES_PATH: Path = DATA_DIR / "simulated_frames.json"
TELEMETRY_PATH: Path = DATA_DIR / "telemetry.json"
DB_PATH: Path = DATA_DIR / "skyguard.db"


def get_configured_database_url() -> str | None:
    """Return SKYGUARD_DATABASE_URL from environment or Streamlit secrets, if configured."""
    env_url = (os.environ.get("SKYGUARD_DATABASE_URL") or "").strip()
    if env_url:
        return env_url
    try:
        import streamlit as st

        secret_url = st.secrets.get("SKYGUARD_DATABASE_URL")
        if isinstance(secret_url, str) and secret_url.strip():
            return secret_url.strip()
    except Exception:
        pass
    return None
MISSIONS_DIR: Path = DATA_DIR / "missions"
DEFAULT_MISSION_ID: str = "demo-mission-01"
VISION_SAMPLES_DIR: Path = DATA_DIR / "vision_samples"
VISION_MANIFEST_PATH: Path = VISION_SAMPLES_DIR / "manifest.json"

CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
BLIP_MODEL_NAME: str = "Salesforce/blip-image-captioning-base"

DEFAULT_CLIP_CANDIDATES: list[str] = [
    "aerial view of vehicles moving on a road or intersection",
    "aerial view of parked cars in a parking lot",
    "aerial view of pedestrians walking near buildings",
    "aerial view of a commercial warehouse or industrial facility",
    "aerial view of an open road with minimal traffic",
    "aerial view of a truck or delivery vehicle",
]

APP_TITLE: str = "SKYGUARD — Agentic Drone Security Intelligence"
APP_SUBTITLE: str = "Milestone 1: Simulated Perimeter Monitoring & Telemetry Foundation"
SIMULATION_NOTICE: str = (
    "SIMULATION MODE: All video frame descriptions and drone telemetry displayed "
    "in this dashboard are synthetic data generated for development and testing. "
    "They do not represent real drone detections."
)

MONITORING_ZONES: list[str] = [
    "Main Gate",
    "North Perimeter",
    "Warehouse Loading Bay",
    "East Fence",
    "Parking Lot",
]

RESTRICTED_ZONES: list[str] = [
    "Main Gate",
    "Warehouse Loading Bay",
    "North Perimeter",
]

OBJECT_CATEGORIES: list[str] = [
    "vehicle",
    "person",
    "none",
]


@dataclass(frozen=True)
class AlertConfig:
    """Configurable thresholds for the Milestone 2 rule-based alert engine."""

    evaluation_timezone: str = "Asia/Kolkata"
    midnight_hours: tuple[int, ...] = (23, 0, 1)
    loitering_min_observations: int = 3
    loitering_min_duration_minutes: float = 15.0
    loitering_max_gap_minutes: float = 30.0
    restricted_person_min_observations: int = 2
    unusual_vehicle_min_observations: int = 2
    telemetry_min_battery_pct: float = 20.0
    telemetry_max_altitude_m: float = 120.0
    telemetry_min_signal_dbm: int = -85
    telemetry_max_timestamp_skew_seconds: float = 5.0
    video_person_min_frames: int = 5
    video_person_min_confidence: float = 0.30

