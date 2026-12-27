"""Foundation tests for SKYGUARD Milestone 1 data and correlation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure skyguard/ is importable when pytest runs from project root or parent dir
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SIMULATED_FRAMES_PATH, TELEMETRY_PATH
from dashboard.data_loader import (
    compute_object_category_counts,
    load_correlated_observations,
)


def test_data_files_exist_and_valid_json() -> None:
    assert SIMULATED_FRAMES_PATH.exists(), "simulated_frames.json is missing"
    assert TELEMETRY_PATH.exists(), "telemetry.json is missing"

    frames_data = json.loads(SIMULATED_FRAMES_PATH.read_text(encoding="utf-8"))
    telemetry_data = json.loads(TELEMETRY_PATH.read_text(encoding="utf-8"))

    assert frames_data["metadata"]["is_synthetic"] is True
    assert telemetry_data["metadata"]["is_synthetic"] is True
    assert len(frames_data["frames"]) >= 20
    assert len(telemetry_data["telemetry"]) >= 20


def test_frames_and_telemetry_correlate_one_to_one() -> None:
    df, _, _ = load_correlated_observations()
    assert len(df) >= 20
    assert df["frame_id"].is_unique
    assert df["telemetry_id"].is_unique
    assert df["is_synthetic"].all()


def test_required_synthetic_scenarios_present() -> None:
    df, _, _ = load_correlated_observations()

    # 1. Vehicles entering and leaving
    activities = set(df["activity"].tolist())
    assert "vehicle_entering" in activities
    assert "vehicle_leaving" in activities

    # 2. Blue truck appearing more than once
    blue_truck_count = df["object_labels"].str.contains("blue_pickup_truck").sum()
    assert blue_truck_count >= 2

    # 3. People near a warehouse
    warehouse_people = df[
        (df["zone"] == "Warehouse Loading Bay") & (df["primary_category"] == "person")
    ]
    assert len(warehouse_people) >= 2

    # 4. Person repeatedly observed near the main gate around midnight (23:00 - 01:00 UTC)
    midnight_gate_people = df[
        (df["zone"] == "Main Gate")
        & (df["primary_category"] == "person")
        & (df["timestamp_dt"].dt.hour.isin([23, 0]))
    ]
    assert len(midnight_gate_people) >= 3

    # 5. Normal activity without security threats
    clear_patrols = df[df["activity"] == "routine_patrol_clear"]
    assert len(clear_patrols) >= 3


def test_object_category_counts() -> None:
    df, _, _ = load_correlated_observations()
    counts = compute_object_category_counts(df)
    categories = set(counts["category"].tolist())
    assert {"vehicle", "person", "none"}.issubset(categories)
