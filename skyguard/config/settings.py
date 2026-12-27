"""Central configuration settings for the SKYGUARD platform."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"

SIMULATED_FRAMES_PATH: Path = DATA_DIR / "simulated_frames.json"
TELEMETRY_PATH: Path = DATA_DIR / "telemetry.json"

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

OBJECT_CATEGORIES: list[str] = [
    "vehicle",
    "person",
    "none",
]
