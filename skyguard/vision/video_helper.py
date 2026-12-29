"""Lightweight UI-level MP4 video validation, 1 FPS frame extraction, and BLIP/CLIP analysis."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import io
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable
import uuid

from PIL import Image

from config.settings import AlertConfig, DEFAULT_CLIP_CANDIDATES, MISSIONS_DIR
from engine.alert_engine import AlertEngine
from vision.object_detector import ObjectDetector, ObjectDetectorError, SUPPORTED_SECURITY_CLASSES
from vision.object_tracker import ObjectTracker

MAX_VIDEO_BYTES: int = 50 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4"})

logger = logging.getLogger(__name__)


def _is_safe_path_segment(value: str | None) -> bool:
    """Return True if value is a non-empty single path segment without traversal."""
    if not value or value in {".", ".."}:
        return False
    return "/" not in value and "\\" not in value and ".." not in value


def resolve_mission_media_path(
    raw_path: str | None,
    mission_id: str,
    video_id: str | None = None,
    is_frame: bool = False,
    missions_dir: Path | None = None,
) -> Path | None:
    """Safely resolve a stored media path (including Windows paths on Linux) inside MISSIONS_DIR.

    Preserves direct local paths when valid without traversal, and falls back to
    mission-relative resolution under `missions_dir` without allowing `..` traversal.
    """
    if not _is_safe_path_segment(mission_id):
        return None
    base_missions = (missions_dir or MISSIONS_DIR).resolve()
    mission_root = (base_missions / mission_id).resolve()
    if not mission_root.is_relative_to(base_missions):
        return None

    if raw_path:
        raw_str = str(raw_path).strip()
        norm = raw_str.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if ".." in parts:
            return None

        direct = Path(raw_str)
        try:
            if direct.exists() and direct.is_file():
                return direct
        except OSError:
            pass

        lower_norm = norm.lower()
        marker = "/missions/"
        idx = lower_norm.rfind(marker)
        if idx != -1:
            after = norm[idx + len(marker) :]
            rel_parts = [p for p in after.split("/") if p]
            if rel_parts and ".." not in rel_parts and rel_parts[0] == mission_id:
                candidate = (base_missions / Path(*rel_parts)).resolve()
                if candidate.is_relative_to(mission_root) and candidate.exists() and candidate.is_file():
                    return candidate

        if _is_safe_path_segment(video_id):
            basename = norm.rsplit("/", 1)[-1]
            if _is_safe_path_segment(basename):
                sub_dir = mission_root / "videos" / str(video_id)
                if is_frame:
                    sub_dir = sub_dir / "frames"
                candidate = (sub_dir / basename).resolve()
                if candidate.is_relative_to(mission_root) and candidate.exists() and candidate.is_file():
                    return candidate

    return None


class VideoValidationError(Exception):
    """Raised when an uploaded video file fails format, size, or OpenCV decoding validation."""


class DuplicateVideoError(VideoValidationError):
    """Raised when an uploaded MP4 matches an existing video SHA-256 in the same mission."""

    def __init__(self, message: str, existing_record: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.existing_record = existing_record


def _format_mm_ss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _write_temp_video(video_bytes: bytes) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp.write(video_bytes)
        tmp.flush()
        return Path(tmp.name)
    finally:
        tmp.close()


def validate_and_inspect_video(
    filename: str,
    video_bytes: bytes,
    max_bytes: int = MAX_VIDEO_BYTES,
) -> dict[str, Any]:
    """Validate extension, size, and OpenCV decodability; return metadata without retaining temp files."""
    if not filename or not isinstance(filename, str):
        raise VideoValidationError("Missing video filename.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported video format '{ext or 'none'}'. Only .mp4 files are currently supported."
        )
    if not video_bytes:
        raise VideoValidationError(f"Uploaded video '{filename}' is empty (0 bytes).")
    if len(video_bytes) > max_bytes:
        raise VideoValidationError(
            f"Uploaded video '{filename}' exceeds the {max_bytes // (1024 * 1024)} MB size limit."
        )

    tmp_path = _write_temp_video(video_bytes)
    cap = None
    try:
        import cv2

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise VideoValidationError(
                f"Unable to decode '{filename}'. The file may be corrupted or not a valid MP4 video."
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Verify at least one frame can actually be decoded
        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0:
            raise VideoValidationError(
                f"Video '{filename}' contains no decodable frames."
            )
        if fps <= 0:
            fps = 24.0
        duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
        return {
            "filename": Path(filename).name,
            "size_bytes": len(video_bytes),
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "duration_sec": round(duration_sec, 2),
            "duration_label": _format_mm_ss(duration_sec),
        }
    finally:
        if cap is not None:
            cap.release()
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def extract_frames_at_1fps(
    video_bytes: bytes,
    max_frames: int = 60,
) -> list[dict[str, Any]]:
    """Extract approximately 1 frame per second from MP4 bytes and clean up temporary files."""
    if not video_bytes:
        raise VideoValidationError("Cannot extract frames from empty video bytes.")

    tmp_path = _write_temp_video(video_bytes)
    cap = None
    extracted: list[dict[str, Any]] = []
    try:
        import cv2

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise VideoValidationError("Unable to open video for frame extraction.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 24.0
        step = max(1, int(round(fps)))

        idx = 0
        while len(extracted) < max_frames:
            ok, bgr_frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=85)
                ts_sec = round(idx / fps, 2)
                extracted.append(
                    {
                        "sample_number": len(extracted) + 1,
                        "source_frame_index": idx,
                        "timestamp_sec": ts_sec,
                        "timestamp_label": _format_mm_ss(ts_sec),
                        "image": pil_img,
                        "thumbnail_bytes": buf.getvalue(),
                    }
                )
            idx += 1

        if not extracted:
            raise VideoValidationError("No frames could be extracted from the uploaded video.")
        return extracted
    finally:
        if cap is not None:
            cap.release()
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def analyze_video_frames(
    frames: list[dict[str, Any]],
    pipeline: Any,
    filename: str,
    candidate_descriptions: list[str] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    detector: ObjectDetector | None = None,
    tracker: ObjectTracker | None = None,
    run_detection: bool = True,
) -> dict[str, Any]:
    """Run YOLO object detection, IoU tracking, and BLIP + CLIP models on extracted frames."""
    if not frames:
        raise VideoValidationError("No extracted frames provided for analysis.")

    candidates = candidate_descriptions or DEFAULT_CLIP_CANDIDATES
    analyzed_frames: list[dict[str, Any]] = []
    total = len(frames)

    # Pass 1: Lightweight YOLO object detection + single-video IoU tracking
    per_frame_detections: list[list[dict[str, Any]]] = [[] for _ in frames]
    tracks: list[dict[str, Any]] = []
    if run_detection:
        owns_detector = detector is None
        active_detector = detector or ObjectDetector()
        active_tracker = tracker or ObjectTracker()
        try:
            for idx, frame in enumerate(frames):
                dets = active_detector.detect_frame(
                    frame["image"],
                    frame_index=frame["source_frame_index"],
                    timestamp_sec=frame["timestamp_sec"],
                    timestamp_label=frame["timestamp_label"],
                )
                per_frame_detections[idx] = dets
            tracks = active_tracker.track_frames(per_frame_detections)
        except ObjectDetectorError:
            # Degrade gracefully if detector weights are unavailable offline
            per_frame_detections = [[] for _ in frames]
            tracks = []
        finally:
            if owns_detector:
                active_detector.unload_model()
                gc.collect()

    all_detections = [d for dets in per_frame_detections for d in dets]

    # Pass 2: BLIP captioning + CLIP scene similarity
    for i, frame in enumerate(frames, start=1):
        ts_label = frame["timestamp_label"]
        if on_progress is not None:
            on_progress(i, total, ts_label)

        rgb_img = frame["image"]
        blip_res = pipeline.blip_captioner.generate_caption(rgb_img)
        clip_res = pipeline.clip_analyzer.rank_descriptions(
            rgb_img,
            candidate_descriptions=candidates,
        )
        frame_dets = per_frame_detections[i - 1]
        analyzed_frames.append(
            {
                "sample_number": frame["sample_number"],
                "source_frame_index": frame["source_frame_index"],
                "timestamp_sec": frame["timestamp_sec"],
                "timestamp_label": ts_label,
                "thumbnail_bytes": frame["thumbnail_bytes"],
                "caption": blip_res["caption"],
                "clip_candidates": clip_res["ranked_candidates"],
                "top_match": clip_res["top_match"],
                "top_score": clip_res["ranked_candidates"][0]["similarity_score"]
                if clip_res["ranked_candidates"]
                else None,
                "model_name": f"{blip_res['model_name']} + {clip_res['model_name']}",
                "detections": frame_dets,
            }
        )

    top_scenes = Counter(f["top_match"] for f in analyzed_frames if f.get("top_match"))
    unique_captions = list(dict.fromkeys(f["caption"] for f in analyzed_frames if f.get("caption")))
    most_common_scene = top_scenes.most_common(1)[0][0] if top_scenes else "N/A"
    first_ts = analyzed_frames[0]["timestamp_label"]
    last_ts = analyzed_frames[-1]["timestamp_label"]

    det_classes = Counter(d["class_name"] for d in all_detections)
    det_summary = (
        f" YOLO detected {len(all_detections)} object(s) across {len(tracks)} unverified visual track(s): "
        + ", ".join(f"{cnt} {cls}" for cls, cnt in sorted(det_classes.items()))
        + "."
        if all_detections
        else ""
    )

    summary = (
        f"Analysed {len(analyzed_frames)} sampled frame(s) from '{filename}' "
        f"covering {first_ts} to {last_ts} (~1 FPS). "
        f"Most frequent CLIP scene match: '{most_common_scene}'. "
        f"Observed BLIP descriptions include: {'; '.join(unique_captions[:3])}."
        f"{det_summary}"
    )

    return {
        "filename": filename,
        "frame_count": len(analyzed_frames),
        "time_span": f"{first_ts} – {last_ts}",
        "most_common_scene": most_common_scene,
        "unique_captions": unique_captions,
        "frames": analyzed_frames,
        "detections": all_detections,
        "tracks": tracks,
        "detection_count": len(all_detections),
        "track_count": len(tracks),
        "summary": summary,
    }


def _safe_video_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "uploaded_video.mp4"


def persist_video_analysis(
    db: Any,
    mission_id: str,
    filename: str,
    video_bytes: bytes,
    pipeline: Any,
    missions_dir: Path = MISSIONS_DIR,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Validate, extract 1 FPS frames, run BLIP+CLIP, save assets, and persist in SQLite."""
    file_sha256 = hashlib.sha256(video_bytes).hexdigest()
    existing = db.get_video_by_sha256(mission_id=mission_id, file_sha256=file_sha256)
    if existing is not None:
        hydrated = _hydrate_video_row(existing)
        raise DuplicateVideoError(
            f"Duplicate video '{Path(filename).name}' is already uploaded to this mission.",
            existing_record=hydrated,
        )

    meta = validate_and_inspect_video(filename, video_bytes)
    frames = extract_frames_at_1fps(video_bytes, max_frames=60)
    analysis = analyze_video_frames(
        frames,
        pipeline=pipeline,
        filename=meta["filename"],
        on_progress=on_progress,
    )

    video_id = f"VID-{uuid.uuid4().hex[:10].upper()}"
    video_dir = Path(missions_dir) / mission_id / "videos" / video_id
    frames_dir = video_dir / "frames"

    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / _safe_video_filename(meta["filename"])
        video_path.write_bytes(video_bytes)

        frames_meta: list[dict[str, Any]] = []
        for fr in analysis["frames"]:
            thumb_path = frames_dir / f"frame_{fr['sample_number']:04d}.jpg"
            thumb_path.write_bytes(fr["thumbnail_bytes"])
            frames_meta.append(
                {
                    "sample_number": fr["sample_number"],
                    "source_frame_index": fr["source_frame_index"],
                    "timestamp_sec": fr["timestamp_sec"],
                    "timestamp_label": fr["timestamp_label"],
                    "thumbnail_path": str(thumb_path),
                    "caption": fr["caption"],
                    "clip_candidates": fr["clip_candidates"],
                    "top_match": fr["top_match"],
                    "top_score": fr["top_score"],
                    "model_name": fr["model_name"],
                }
            )

        created_at = datetime.now(timezone.utc).isoformat()
        db.upsert_video_evidence(
            {
                "video_id": video_id,
                "filename": meta["filename"],
                "file_sha256": file_sha256,
                "video_path": str(video_path),
                "duration_sec": meta["duration_sec"],
                "duration_label": meta["duration_label"],
                "resolution": meta["resolution"],
                "fps": meta["fps"],
                "frame_count": analysis["frame_count"],
                "time_span": analysis["time_span"],
                "most_common_scene": analysis["most_common_scene"],
                "summary": analysis["summary"],
                "frames_meta": frames_meta,
                "created_at": created_at,
            },
            mission_id=mission_id,
        )
        db.upsert_video_detections_and_tracks(
            mission_id=mission_id,
            video_id=video_id,
            detections=analysis.get("detections", []),
            tracks=analysis.get("tracks", []),
        )
        promote_video_detections_to_mission_evidence(
            db=db,
            mission_id=mission_id,
            video_id=video_id,
            filename=meta["filename"],
            created_at=created_at,
            frames=analysis["frames"],
            detections=analysis.get("detections", []),
            tracks=analysis.get("tracks", []),
        )
    except Exception:
        shutil.rmtree(video_dir, ignore_errors=True)
        raise

    analysis["video_id"] = video_id
    analysis["video_path"] = str(video_path)
    analysis["duration_sec"] = meta["duration_sec"]
    analysis["duration_label"] = meta["duration_label"]
    analysis["resolution"] = meta["resolution"]
    analysis["fps"] = meta["fps"]
    analysis["created_at"] = created_at
    return analysis


def promote_video_detections_to_mission_evidence(
    db: Any,
    mission_id: str,
    video_id: str,
    filename: str,
    created_at: str,
    frames: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    min_confidence: float = 0.30,
    alert_config: AlertConfig | None = None,
) -> dict[str, int]:
    """Convert eligible YOLO detections & visual tracks into `video_visual` mission records.

    Never fabricates drone telemetry, GPS, or security alerts; keeps `tracking_mode='visual_unverified'`.
    Uses deterministic IDs so re-running is idempotent and never duplicates records.
    """
    eligible_dets = [
        d
        for d in detections
        if float(d.get("confidence", 0.0)) >= min_confidence
        and str(d.get("class_name", "")) in SUPPORTED_SECURITY_CLASSES
    ]
    if not eligible_dets:
        return {"frames": 0, "events": 0, "tracked_entities": 0}

    try:
        base_dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if base_dt.tzinfo is None:
            base_dt = base_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        base_dt = datetime.now(timezone.utc)

    frames_by_idx: dict[int, dict[str, Any]] = {
        int(fr.get("source_frame_index", -1)): fr for fr in frames
    }
    dets_by_fidx: dict[int, list[dict[str, Any]]] = {}
    for d in eligible_dets:
        dets_by_fidx.setdefault(int(d["frame_index"]), []).append(d)

    frame_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for fidx, f_dets in sorted(dets_by_fidx.items()):
        fr_meta = frames_by_idx.get(fidx, {})
        sample_num = int(fr_meta.get("sample_number", fidx + 1))
        ts_sec = float(f_dets[0].get("timestamp_sec", 0.0))
        ts_label = str(f_dets[0].get("timestamp_label", "00:00"))
        obs_ts = (base_dt + timedelta(seconds=ts_sec)).isoformat()
        frame_id = f"{video_id}-FRM-{sample_num:04d}"

        frame_rows.append(
            {
                "frame_id": frame_id,
                "telemetry_id": None,
                "timestamp": obs_ts,
                "drone_id": "Video Upload",
                "zone": "Video Frame",
                "frame_description": f"[video_visual] {filename} @ {ts_label}: {fr_meta.get('caption', '')}".strip(),
                "detected_objects": [
                    {
                        "class": d["class_name"],
                        "confidence": d["confidence"],
                        "bbox": d["bbox"],
                        "visual_track_id": d.get("track_id"),
                    }
                    for d in f_dets
                ],
                "activity": "visual_detection",
                "lighting": None,
                "is_synthetic": False,
            }
        )

        for d_idx, d in enumerate(f_dets, start=1):
            cls_name = str(d["class_name"])
            obj_cat = "person" if cls_name == "person" else "vehicle"
            raw_tid = d.get("track_id")
            scoped_tid = f"{video_id}-{raw_tid}" if raw_tid else None
            conf = float(d["confidence"])
            event_rows.append(
                {
                    "event_id": f"{video_id}-EVT-{sample_num:04d}-{d_idx:03d}",
                    "frame_id": frame_id,
                    "telemetry_id": None,
                    "timestamp": obs_ts,
                    "drone_id": "Video Upload",
                    "zone": "Video Frame",
                    "object_category": obj_cat,
                    "object_label": cls_name,
                    "attributes": {
                        "evidence_source": "video_visual",
                        "video_id": video_id,
                        "filename": filename,
                        "frame_timestamp_label": ts_label,
                        "bbox": d["bbox"],
                        "visual_track_id": raw_tid,
                    },
                    "activity": "visual_detection",
                    "confidence": conf,
                    "track_id": scoped_tid,
                    "tracking_mode": "visual_unverified",
                    "telemetry_status": "video_visual",
                    "description": (
                        f"[video_visual] {cls_name} detected in '{filename}' at {ts_label} "
                        f"(confidence {conf:.2f}, track {raw_tid or 'unassigned'})."
                    ),
                    "is_synthetic": False,
                }
            )

    eligible_tids = {d.get("track_id") for d in eligible_dets if d.get("track_id")}
    entity_rows: list[dict[str, Any]] = []
    for t in tracks:
        if t["track_id"] not in eligible_tids:
            continue
        cls_name = str(t["class_name"])
        obj_cat = "person" if cls_name == "person" else "vehicle"
        first_ts = (base_dt + timedelta(seconds=float(t["first_seen_sec"]))).isoformat()
        last_ts = (base_dt + timedelta(seconds=float(t["last_seen_sec"]))).isoformat()
        entity_rows.append(
            {
                "track_id": f"{video_id}-{t['track_id']}",
                "synthetic_entity_id": None,
                "tracking_mode": "visual_unverified",
                "object_category": obj_cat,
                "object_label": f"{cls_name} ({filename})",
                "first_seen": first_ts,
                "last_seen": last_ts,
                "observation_count": int(t["frame_count"]),
                "zones": ["Video Frame"],
                "is_synthetic": False,
            }
        )

    db.upsert_frames(frame_rows, mission_id=mission_id)
    db.upsert_events(event_rows, mission_id=mission_id)
    if entity_rows:
        db.upsert_tracked_entities(entity_rows, mission_id=mission_id)

    video_alerts = AlertEngine(config=alert_config).evaluate(event_rows)
    if video_alerts:
        db.upsert_alerts(video_alerts, mission_id=mission_id)

    return {
        "frames": len(frame_rows),
        "events": len(event_rows),
        "tracked_entities": len(entity_rows),
        "alerts": len(video_alerts),
    }


def backfill_existing_video_evidence(
    db: Any,
    mission_id: str | None = None,
    detector: ObjectDetector | None = None,
    tracker: ObjectTracker | None = None,
    min_confidence: float = 0.30,
) -> dict[str, int]:
    """Safely backfill `video_visual` mission records for existing `video_evidence` rows.

    Uses existing `video_detections`/`video_tracks` when present; runs YOLO+Tracker only
    when detections are absent. Never overwrites existing `video_evidence` or BLIP/CLIP data.
    """
    target_missions = (
        [{"mission_id": mission_id}] if mission_id is not None else db.list_missions()
    )
    summary = {"videos_checked": 0, "videos_backfilled": 0, "events_added": 0, "entities_added": 0}
    owns_detector = detector is None
    active_detector: ObjectDetector | None = detector
    active_tracker = tracker or ObjectTracker()

    try:
        for m in target_missions:
            mid = m["mission_id"]
            videos = load_mission_video_evidence(db, mid)
            existing_events = db.query_events(mission_id=mid)
            existing_event_ids = {ev["event_id"] for ev in existing_events}

            for vid_rec in videos:
                summary["videos_checked"] += 1
                vid = vid_rec["video_id"]
                if any(eid.startswith(f"{vid}-EVT-") for eid in existing_event_ids):
                    continue

                detections = vid_rec.get("detections") or []
                tracks = vid_rec.get("tracks") or []

                # Only run YOLO if detections were never recorded for this legacy video
                if not detections:
                    frames = vid_rec.get("frames") or []
                    if not frames or not any(bool(fr.get("thumbnail_bytes")) for fr in frames):
                        warn_msg = (
                            f"Missing extracted frame files for video '{vid_rec['filename']}' "
                            f"({vid}) in mission '{mid}'; skipped YOLO backfill."
                        )
                        logger.warning(warn_msg)
                        continue
                    if active_detector is None:
                        active_detector = ObjectDetector()
                    per_frame: list[list[dict[str, Any]]] = []
                    for fr in frames:
                        thumb_bytes = fr.get("thumbnail_bytes") or b""
                        if not thumb_bytes:
                            per_frame.append([])
                            continue
                        pil_img = Image.open(io.BytesIO(thumb_bytes)).convert("RGB")
                        per_frame.append(
                            active_detector.detect_frame(
                                pil_img,
                                frame_index=int(fr.get("source_frame_index", 0)),
                                timestamp_sec=float(fr.get("timestamp_sec", 0.0)),
                                timestamp_label=str(fr.get("timestamp_label", "00:00")),
                            )
                        )
                    tracks = active_tracker.track_frames(per_frame)
                    detections = [d for sub in per_frame for d in sub]
                    if detections:
                        db.upsert_video_detections_and_tracks(
                            mission_id=mid,
                            video_id=vid,
                            detections=detections,
                            tracks=tracks,
                        )

                if detections:
                    res = promote_video_detections_to_mission_evidence(
                        db=db,
                        mission_id=mid,
                        video_id=vid,
                        filename=vid_rec["filename"],
                        created_at=vid_rec["created_at"],
                        frames=vid_rec["frames"],
                        detections=detections,
                        tracks=tracks,
                        min_confidence=min_confidence,
                    )
                    summary["videos_backfilled"] += 1
                    summary["events_added"] += res["events"]
                    summary["entities_added"] += res["tracked_entities"]
    finally:
        if owns_detector and active_detector is not None:
            active_detector.unload_model()
            gc.collect()

    return summary


def ensure_startup_video_backfill(
    db: Any,
    detector: ObjectDetector | None = None,
    tracker: ObjectTracker | None = None,
) -> dict[str, Any]:
    """Run idempotent video backfill on startup only if any video lacks detections/events."""
    result: dict[str, Any] = {
        "videos_checked": 0,
        "videos_backfilled": 0,
        "events_added": 0,
        "entities_added": 0,
        "warnings": [],
    }
    try:
        missions = db.list_missions()
        needs_backfill = False
        for m in missions:
            mid = m["mission_id"]
            videos = db.query_video_evidence(mission_id=mid)
            if not videos:
                continue
            existing_event_ids = {ev["event_id"] for ev in db.query_events(mission_id=mid)}
            for row in videos:
                vid = row["video_id"]
                if not any(eid.startswith(f"{vid}-EVT-") for eid in existing_event_ids):
                    needs_backfill = True
                    break
            if needs_backfill:
                break
        if not needs_backfill:
            return result
        return backfill_existing_video_evidence(db, detector=detector, tracker=tracker)
    except Exception as exc:
        warn_msg = f"Startup video backfill skipped due to error: {exc}"
        logger.warning(warn_msg)
        result["warnings"].append(warn_msg)
        return result


def _hydrate_video_row(
    row: dict[str, Any],
    detections: list[dict[str, Any]] | None = None,
    tracks: list[dict[str, Any]] | None = None,
    missions_dir: Path | None = None,
) -> dict[str, Any]:
    det_list = detections or []
    trk_list = tracks or []
    dets_by_fidx: dict[int, list[dict[str, Any]]] = {}
    for d in det_list:
        dets_by_fidx.setdefault(int(d["frame_index"]), []).append(d)

    mission_id = str(row.get("mission_id") or "")
    video_id = str(row.get("video_id") or "")
    resolved_video = resolve_mission_media_path(
        row.get("video_path"),
        mission_id=mission_id,
        video_id=video_id,
        is_frame=False,
        missions_dir=missions_dir,
    )

    frames: list[dict[str, Any]] = []
    for fm in row.get("frames_meta", []):
        thumb_bytes = b""
        tp = fm.get("thumbnail_path")
        resolved_tp = resolve_mission_media_path(
            tp,
            mission_id=mission_id,
            video_id=video_id,
            is_frame=True,
            missions_dir=missions_dir,
        )
        if resolved_tp is not None:
            try:
                thumb_bytes = resolved_tp.read_bytes()
            except OSError:
                thumb_bytes = b""
        fidx = int(fm.get("source_frame_index", -1))
        frame_entry = {
            **fm,
            "thumbnail_bytes": thumb_bytes,
            "detections": dets_by_fidx.get(fidx, []),
        }
        if resolved_tp is not None:
            frame_entry["thumbnail_path"] = str(resolved_tp)
        frames.append(frame_entry)
    return {
        "video_id": row["video_id"],
        "filename": row["filename"],
        "video_path": str(resolved_video) if resolved_video is not None else row["video_path"],
        "duration_sec": row["duration_sec"],
        "duration_label": row["duration_label"],
        "resolution": row["resolution"],
        "fps": row["fps"],
        "frame_count": row["frame_count"],
        "time_span": row["time_span"],
        "most_common_scene": row["most_common_scene"],
        "unique_captions": list(
            dict.fromkeys(f["caption"] for f in frames if f.get("caption"))
        ),
        "frames": frames,
        "detections": det_list,
        "tracks": trk_list,
        "detection_count": len(det_list),
        "track_count": len(trk_list),
        "summary": row["summary"],
        "created_at": row["created_at"],
    }


def load_mission_video_evidence(db: Any, mission_id: str) -> list[dict[str, Any]]:
    """Load persisted video evidence for `mission_id`, hydrating frame thumbnails and detections."""
    rows = db.query_video_evidence(mission_id=mission_id)
    hydrated: list[dict[str, Any]] = []
    for row in rows:
        vid = row["video_id"]
        dets = db.query_video_detections(mission_id=mission_id, video_id=vid) if hasattr(db, "query_video_detections") else []
        trks = db.query_video_tracks(mission_id=mission_id, video_id=vid) if hasattr(db, "query_video_tracks") else []
        hydrated.append(_hydrate_video_row(row, detections=dets, tracks=trks))
    return hydrated
