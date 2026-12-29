"""Tests for YOLO11n object detection, IoU/centroid tracking, persistence, and UI integration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.security_analyst_agent import SecurityAnalystAgent
from database.db import SkyguardDatabase
from vision.object_detector import ObjectDetector, draw_detections_on_image
from vision.object_tracker import ObjectTracker
from vision.video_helper import extract_frames_at_1fps, load_mission_video_evidence, persist_video_analysis


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)


class _FakeYoloModel:
    def __init__(self, per_call_boxes: list[tuple[list, list, list]]) -> None:
        self.names = {0: "person", 2: "car", 7: "truck", 56: "chair"}
        self._calls = list(per_call_boxes)
        self._idx = 0

    def predict(self, source, conf=0.25, device="cpu", verbose=False):
        xyxy, confs, clss = self._calls[min(self._idx, len(self._calls) - 1)]
        self._idx += 1
        return [SimpleNamespace(names=self.names, boxes=_FakeBoxes(xyxy, confs, clss))]


def _make_sample_mp4(path: Path, fps: int = 5, seconds: int = 2) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (320, 240))
    assert writer.isOpened()
    for _ in range(fps * seconds):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :] = (80, 120, 160)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_detector_filtering_bbox_annotation_and_tracker_association() -> None:
    fake_model = _FakeYoloModel(
        [
            ([[10, 20, 110, 120], [200, 10, 250, 80]], [0.85, 0.72], [7, 56]),  # truck + ignored chair
            ([[25, 25, 125, 125]], [0.88], [7]),                                 # moved truck (IoU match)
        ]
    )
    detector = ObjectDetector(model=fake_model)
    img = Image.new("RGB", (320, 240), color=(40, 80, 120))

    d0 = detector.detect_frame(img, frame_index=0, timestamp_sec=0.0, timestamp_label="00:00")
    d1 = detector.detect_frame(img, frame_index=5, timestamp_sec=1.0, timestamp_label="00:01")
    assert len(d0) == 1 and d0[0]["class_name"] == "truck"
    assert d0[0]["image_width"] == 320 and d0[0]["image_height"] == 240
    assert len(d1) == 1 and d1[0]["class_name"] == "truck"

    tracks = ObjectTracker().track_frames([d0, d1])
    assert len(tracks) == 1
    assert tracks[0]["track_id"] == "TRK-V001"
    assert tracks[0]["tracking_mode"] == "visual_unverified"
    assert tracks[0]["frame_count"] == 2
    assert tracks[0]["first_seen_label"] == "00:00"
    assert tracks[0]["last_seen_label"] == "00:01"
    assert d0[0]["track_id"] == "TRK-V001" and d1[0]["track_id"] == "TRK-V001"

    # Bounding box drawing returns valid JPEG bytes
    buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))[1].tobytes()
    annotated = draw_detections_on_image(buf, d0)
    assert len(annotated) > 0 and annotated[:2] == b"\xff\xd8"


def test_detections_tracks_persistence_analyst_and_ui(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "det_persist.db"
    db = SkyguardDatabase(db_path=db_path)
    m = db.create_operator_mission("Detection Site", "North Gate")
    mid = m["mission_id"]

    mp4_bytes = _make_sample_mp4(tmp_path / "test_det.mp4", fps=5, seconds=2)

    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a blue pickup truck on a road",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 29.0}
        ],
        "model_name": "clip-mock",
    }

    fake_detector = ObjectDetector(
        model=_FakeYoloModel(
            [
                ([[50, 50, 150, 130]], [0.79], [7]),
                ([[60, 52, 160, 132]], [0.83], [7]),
            ]
        )
    )

    # Monkeypatch ObjectDetector inside video_helper for deterministic test
    import vision.video_helper as vh

    res = vh.analyze_video_frames(
        extract_frames_at_1fps(mp4_bytes, max_frames=10),
        pipeline=mock_pipeline,
        filename="test_det.mp4",
        detector=fake_detector,
    )
    assert res["detection_count"] == 2
    assert res["track_count"] == 1

    monkeypatch.setattr(vh, "ObjectDetector", lambda: fake_detector)
    fake_detector._model = _FakeYoloModel(
        [
            ([[50, 50, 150, 130]], [0.79], [7]),
            ([[60, 52, 160, 132]], [0.83], [7]),
        ]
    )
    persisted = persist_video_analysis(
        db=db,
        mission_id=mid,
        filename="test_det.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )
    assert persisted["detection_count"] == 2
    assert persisted["track_count"] == 1

    # Hydrated from SQLite
    loaded = load_mission_video_evidence(db, mid)
    assert len(loaded) == 1
    assert loaded[0]["detection_count"] == 2
    assert loaded[0]["track_count"] == 1
    assert loaded[0]["tracks"][0]["tracking_mode"] == "visual_unverified"

    # Security Analyst includes detection/track info without fabricating alerts
    agent = SecurityAnalystAgent(db=db, mission_id=mid)
    ans = agent.ask("What is visible in test_det.mp4?", video_evidence=loaded)
    assert "TRK-V001" in " ".join(ans["relevant_observations"])
    assert "visual_unverified" in " ".join(ans["relevant_observations"])
    assert ans["related_alert_ids"] == []

    # Vision Intelligence UI renders tracks table and detection badges
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.sidebar.selectbox(key="mission_selector_box").select(mid).run(timeout=15)
    at.switch_page("pages/vision-intelligence.py").run(timeout=15)
    assert not at.exception
    assert any("TRK-V001" in str(df.value.to_dict()) for df in at.dataframe)


def test_real_yolo11n_on_sample_videos() -> None:
    blue_path = PROJECT_ROOT / "data" / "videos" / "Blue-pickup.mp4"
    man_path = PROJECT_ROOT / "data" / "videos" / "Man-loitering.mp4"
    if not blue_path.exists() or not man_path.exists():
        pytest.skip("Sample videos not present in data/videos/")

    detector = ObjectDetector()
    detector.load_model()

    blue_frames = extract_frames_at_1fps(blue_path.read_bytes(), max_frames=15)
    blue_dets = [
        detector.detect_frame(f["image"], f["source_frame_index"], f["timestamp_sec"], f["timestamp_label"])
        for f in blue_frames
    ]
    blue_tracks = ObjectTracker().track_frames(blue_dets)
    assert sum(len(d) for d in blue_dets) > 0
    assert len(blue_tracks) > 0
    assert all(t["tracking_mode"] == "visual_unverified" for t in blue_tracks)

    man_frames = extract_frames_at_1fps(man_path.read_bytes(), max_frames=15)
    man_dets = [
        detector.detect_frame(f["image"], f["source_frame_index"], f["timestamp_sec"], f["timestamp_label"])
        for f in man_frames
    ]
    man_tracks = ObjectTracker().track_frames(man_dets)
    assert any(d["class_name"] == "person" for sub in man_dets for d in sub)
    assert any(t["class_name"] == "person" and t["frame_count"] >= 5 for t in man_tracks)


def test_video_visual_promotion_persistence_isolation_and_ui(tmp_path: Path, monkeypatch) -> None:
    import vision.video_helper as vh

    db_path = tmp_path / "promote.db"
    db = SkyguardDatabase(db_path=db_path)
    m1 = db.create_operator_mission("Video Promote Site", "Main Gate")
    m2 = db.create_operator_mission("Isolated Empty Site", "South Gate")
    mid1 = m1["mission_id"]
    mid2 = m2["mission_id"]

    mp4_bytes = _make_sample_mp4(tmp_path / "gate_clip.mp4", fps=5, seconds=2)
    mock_pipeline = MagicMock()
    mock_pipeline.blip_captioner.generate_caption.return_value = {
        "caption": "a truck near a gate",
        "model_name": "blip-mock",
    }
    mock_pipeline.clip_analyzer.rank_descriptions.return_value = {
        "top_match": "aerial view of a truck or delivery vehicle",
        "ranked_candidates": [
            {"rank": 1, "description": "aerial view of a truck or delivery vehicle", "similarity_score": 28.0}
        ],
        "model_name": "clip-mock",
    }
    fake_detector = ObjectDetector(
        model=_FakeYoloModel(
            [
                ([[40, 40, 140, 120]], [0.82], [7]),
                ([[45, 42, 145, 122]], [0.85], [7]),
            ]
        )
    )
    monkeypatch.setattr(vh, "ObjectDetector", lambda: fake_detector)

    persisted = persist_video_analysis(
        db=db,
        mission_id=mid1,
        filename="gate_clip.mp4",
        video_bytes=mp4_bytes,
        pipeline=mock_pipeline,
        missions_dir=tmp_path / "missions",
    )

    # 1. Mission-scoped records created with video_visual attribution & no fabricated telemetry/alerts
    events = db.query_events(mission_id=mid1)
    entities = db.query_tracked_entities(mission_id=mid1)
    assert len(events) == 2
    assert len(entities) == 1
    assert db.query_telemetry(mission_id=mid1) == []
    assert db.query_alerts(mission_id=mid1) == []

    for ev in events:
        assert ev["telemetry_status"] == "video_visual"
        assert ev["tracking_mode"] == "visual_unverified"
        assert ev["attributes"]["evidence_source"] == "video_visual"
        assert ev["attributes"]["video_id"] == persisted["video_id"]
        assert ev["attributes"]["filename"] == "gate_clip.mp4"
        assert ev["attributes"]["visual_track_id"] == "TRK-V001"

    assert entities[0]["tracking_mode"] == "visual_unverified"
    assert entities[0]["observation_count"] == 2

    # 2. Idempotent re-promotion does not duplicate rows
    vh.promote_video_detections_to_mission_evidence(
        db=db,
        mission_id=mid1,
        video_id=persisted["video_id"],
        filename="gate_clip.mp4",
        created_at=persisted["created_at"],
        frames=persisted["frames"],
        detections=persisted["detections"],
        tracks=persisted["tracks"],
    )
    assert len(db.query_events(mission_id=mid1)) == 2
    assert len(db.query_tracked_entities(mission_id=mid1)) == 1

    # 3. Mission isolation: mid2 remains empty
    assert db.query_events(mission_id=mid2) == []
    assert db.query_tracked_entities(mission_id=mid2) == []

    # 4. Monitoring & Entity Tracking UI display video_visual evidence
    monkeypatch.setenv("SKYGUARD_DB_PATH", str(db_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    at.sidebar.selectbox(key="mission_selector_box").select(mid1).run(timeout=15)

    at.switch_page("pages/monitoring.py").run(timeout=15)
    assert not at.exception
    assert any("video_visual" in m.value for m in at.main.markdown)

    at.switch_page("pages/entity-tracking.py").run(timeout=15)
    assert not at.exception
    assert any("video_visual" in m.value for m in at.main.markdown)


def test_backfill_existing_video_evidence_idempotent(tmp_path: Path) -> None:
    from vision.video_helper import backfill_existing_video_evidence

    db = SkyguardDatabase(db_path=tmp_path / "backfill.db")
    m = db.create_operator_mission("Legacy Site", "Main Gate")
    mid = m["mission_id"]

    # Insert a legacy video_evidence row (without detections or promoted records)
    thumb_path = tmp_path / "frame_0001.jpg"
    Image.new("RGB", (320, 240), color=(40, 80, 120)).save(thumb_path, format="JPEG")
    db.upsert_video_evidence(
        {
            "video_id": "VID-LEGACY1",
            "filename": "legacy.mp4",
            "file_sha256": "deadbeef",
            "video_path": str(tmp_path / "legacy.mp4"),
            "frame_count": 1,
            "frames_meta": [
                {
                    "sample_number": 1,
                    "source_frame_index": 0,
                    "timestamp_sec": 0.0,
                    "timestamp_label": "00:00",
                    "thumbnail_path": str(thumb_path),
                    "caption": "a truck on a road",
                    "clip_candidates": [],
                    "top_match": "aerial view of a truck",
                    "top_score": 28.0,
                }
            ],
            "created_at": "2026-12-28T10:00:00+00:00",
        },
        mission_id=mid,
    )

    fake_det = ObjectDetector(model=_FakeYoloModel([([[20, 30, 120, 130]], [0.81], [7])]))
    res1 = backfill_existing_video_evidence(db, mission_id=mid, detector=fake_det)
    assert res1 == {"videos_checked": 1, "videos_backfilled": 1, "events_added": 1, "entities_added": 1}

    # Second run is a no-op (idempotent, no duplicates)
    res2 = backfill_existing_video_evidence(db, mission_id=mid, detector=fake_det)
    assert res2 == {"videos_checked": 1, "videos_backfilled": 0, "events_added": 0, "entities_added": 0}
    assert len(db.query_events(mission_id=mid)) == 1
    assert len(db.query_tracked_entities(mission_id=mid)) == 1


def test_video_prolonged_person_presence_alert_real_videos_and_isolation(tmp_path: Path) -> None:
    from config.settings import AlertConfig
    from engine.alert_engine import AlertEngine
    from vision.video_helper import promote_video_detections_to_mission_evidence

    blue_path = PROJECT_ROOT / "data" / "videos" / "Blue-pickup.mp4"
    man_path = PROJECT_ROOT / "data" / "videos" / "Man-loitering.mp4"
    if not blue_path.exists() or not man_path.exists():
        pytest.skip("Sample videos not present in data/videos/")

    db = SkyguardDatabase(db_path=tmp_path / "vid_alert.db")
    m_man = db.create_operator_mission("Man Site", "Perimeter")
    m_blue = db.create_operator_mission("Blue Site", "Road")
    mid_man = m_man["mission_id"]
    mid_blue = m_blue["mission_id"]

    detector = ObjectDetector()
    detector.load_model()

    # 1. Man-loitering.mp4 -> 10 person frames -> triggers conservative alert (default min_frames=5)
    man_frames = extract_frames_at_1fps(man_path.read_bytes(), max_frames=15)
    man_per_f = [
        detector.detect_frame(f["image"], f["source_frame_index"], f["timestamp_sec"], f["timestamp_label"])
        for f in man_frames
    ]
    man_tracks = ObjectTracker().track_frames(man_per_f)
    man_dets = [d for sub in man_per_f for d in sub]

    # Create parent video_evidence row so FK constraints pass
    db.upsert_video_evidence(
        {
            "video_id": "VID-MAN1",
            "filename": "Man-loitering.mp4",
            "file_sha256": "sha_man",
            "video_path": str(man_path),
            "frame_count": len(man_frames),
            "frames_meta": [],
            "created_at": "2026-12-29T10:00:00+00:00",
        },
        mission_id=mid_man,
    )
    res_man = promote_video_detections_to_mission_evidence(
        db=db,
        mission_id=mid_man,
        video_id="VID-MAN1",
        filename="Man-loitering.mp4",
        created_at="2026-12-29T10:00:00+00:00",
        frames=man_frames,
        detections=man_dets,
        tracks=man_tracks,
    )
    assert res_man["alerts"] == 1
    alerts_man = db.query_alerts(mission_id=mid_man)
    assert len(alerts_man) == 1
    al = alerts_man[0]
    assert al["rule_name"] == "video_prolonged_person_presence"
    assert al["classification"] == "unusual_activity"
    assert al["zone"] == "Video Frame"
    assert "video_visual" in al["title"] and "unverified" in al["title"]
    assert "Man-loitering.mp4" in al["description"]
    assert "TRK-V001" in al["description"]
    assert "00:00–00:09" in al["description"]
    assert "does not confirm continuous presence" in al["description"]
    assert len(al["supporting_event_ids"]) == 10

    # 2. Idempotency: re-promoting does not duplicate alert
    promote_video_detections_to_mission_evidence(
        db=db,
        mission_id=mid_man,
        video_id="VID-MAN1",
        filename="Man-loitering.mp4",
        created_at="2026-12-29T10:00:00+00:00",
        frames=man_frames,
        detections=man_dets,
        tracks=man_tracks,
    )
    assert len(db.query_alerts(mission_id=mid_man)) == 1

    # 3. Mission isolation: Blue Site has no Man-loitering alerts
    assert db.query_alerts(mission_id=mid_blue) == []

    # 4. Blue-pickup.mp4 -> person track has only 3 frames (< 5) -> 0 alerts at default threshold
    blue_frames = extract_frames_at_1fps(blue_path.read_bytes(), max_frames=15)
    blue_per_f = [
        detector.detect_frame(f["image"], f["source_frame_index"], f["timestamp_sec"], f["timestamp_label"])
        for f in blue_frames
    ]
    blue_tracks = ObjectTracker().track_frames(blue_per_f)
    blue_dets = [d for sub in blue_per_f for d in sub]

    db.upsert_video_evidence(
        {
            "video_id": "VID-BLUE1",
            "filename": "Blue-pickup.mp4",
            "file_sha256": "sha_blue",
            "video_path": str(blue_path),
            "frame_count": len(blue_frames),
            "frames_meta": [],
            "created_at": "2026-12-29T10:05:00+00:00",
        },
        mission_id=mid_blue,
    )
    res_blue = promote_video_detections_to_mission_evidence(
        db=db,
        mission_id=mid_blue,
        video_id="VID-BLUE1",
        filename="Blue-pickup.mp4",
        created_at="2026-12-29T10:05:00+00:00",
        frames=blue_frames,
        detections=blue_dets,
        tracks=blue_tracks,
    )
    assert res_blue["alerts"] == 0
    assert db.query_alerts(mission_id=mid_blue) == []

    # 5. Configurable threshold: raising video_person_min_frames=11 yields 0 alerts on Man-loitering events
    man_events = db.query_events(mission_id=mid_man)
    assert AlertEngine(config=AlertConfig(video_person_min_frames=11)).evaluate(man_events) == []


def test_cross_platform_media_path_resolution_and_traversal_guard(tmp_path: Path) -> None:
    """Windows-style stored paths resolve safely under MISSIONS_DIR and block traversal."""
    from config.settings import MISSIONS_DIR
    from vision.video_helper import resolve_mission_media_path

    # Existing committed Blue-pickup frame referenced via foreign Windows path
    win_frame = (
        r"D:\some\other\checkout\skyguard\data\missions\demo-mission-01"
        r"\videos\VID-5454FBBEEB\frames\frame_0001.jpg"
    )
    resolved_frame = resolve_mission_media_path(
        win_frame,
        mission_id="demo-mission-01",
        video_id="VID-5454FBBEEB",
        is_frame=True,
        missions_dir=MISSIONS_DIR,
    )
    assert resolved_frame is not None and resolved_frame.exists()
    assert resolved_frame.name == "frame_0001.jpg"

    win_video = (
        r"C:\other\machine\skyguard\data\missions\demo-mission-01"
        r"\videos\VID-5454FBBEEB\Blue-pickup.mp4"
    )
    resolved_video = resolve_mission_media_path(
        win_video,
        mission_id="demo-mission-01",
        video_id="VID-5454FBBEEB",
        is_frame=False,
        missions_dir=MISSIONS_DIR,
    )
    assert resolved_video is not None and resolved_video.exists()
    assert resolved_video.name == "Blue-pickup.mp4"

    # Traversal and cross-mission paths must be rejected
    assert resolve_mission_media_path(
        r"C:\x\missions\demo-mission-01\..\..\skyguard.db",
        mission_id="demo-mission-01",
        missions_dir=MISSIONS_DIR,
    ) is None
    assert resolve_mission_media_path(
        win_frame,
        mission_id="other-mission",
        video_id="VID-5454FBBEEB",
        is_frame=True,
        missions_dir=MISSIONS_DIR,
    ) is None


def test_isolated_head_seed_startup_backfill_and_missing_media_warning(
    tmp_path: Path, caplog
) -> None:
    """Isolated copy of HEAD skyguard.db backfills Blue-pickup safely and handles missing media."""
    import subprocess
    from vision.video_helper import (
        backfill_existing_video_evidence,
        ensure_startup_video_backfill,
        load_mission_video_evidence,
    )

    repo_root = Path(__file__).resolve().parents[2]
    head_bytes = subprocess.check_output(
        ["git", "show", "HEAD:skyguard/data/skyguard.db"],
        cwd=str(repo_root),
    )
    seed_db_path = tmp_path / "head_seed.db"
    seed_db_path.write_bytes(head_bytes)

    db = SkyguardDatabase(db_path=str(seed_db_path))
    pre_videos = load_mission_video_evidence(db, "demo-mission-01")
    assert len(pre_videos) == 1
    pre_summary = pre_videos[0]["summary"]
    pre_scene = pre_videos[0]["most_common_scene"]

    # 1. Startup backfill runs YOLO on existing Blue-pickup frames and promotes video_visual records
    res1 = ensure_startup_video_backfill(db)
    assert res1["videos_checked"] == 1
    assert res1["videos_backfilled"] == 1
    assert res1["events_added"] > 0
    assert res1["entities_added"] > 0

    post_videos = load_mission_video_evidence(db, "demo-mission-01")
    assert post_videos[0]["detection_count"] > 0
    assert post_videos[0]["track_count"] > 0
    assert post_videos[0]["summary"] == pre_summary
    assert post_videos[0]["most_common_scene"] == pre_scene
    assert db.query_alerts(mission_id="demo-mission-01") == []

    # 2. Idempotent second run does nothing
    res2 = ensure_startup_video_backfill(db)
    assert res2["videos_backfilled"] == 0
    assert res2["events_added"] == 0

    # 3. Mission isolation + missing media warning without crashing
    iso_mid = "iso-missing-media"
    db.create_mission(
        mission_id=iso_mid,
        name="Isolated Missing Media",
        description="Test missing media warning",
        source_type="operator",
        status="ready",
    )
    db.upsert_video_evidence(
        {
            "video_id": "VID-MISSING1",
            "filename": "missing.mp4",
            "file_sha256": "sha_missing",
            "video_path": str(tmp_path / "nonexistent.mp4"),
            "frame_count": 2,
            "frames_meta": [
                {
                    "source_frame_index": 0,
                    "timestamp_sec": 0.0,
                    "timestamp_label": "00:00",
                    "caption": "missing frame",
                    "thumbnail_path": str(tmp_path / "missing_0.jpg"),
                }
            ],
            "created_at": "2026-12-29T10:00:00+00:00",
        },
        mission_id=iso_mid,
    )
    with caplog.at_level("WARNING"):
        res_missing = backfill_existing_video_evidence(db, mission_id=iso_mid)
    assert res_missing["videos_backfilled"] == 0
    assert any("VID-MISSING1" in rec.message for rec in caplog.records)
    assert db.query_events(mission_id=iso_mid) == []




