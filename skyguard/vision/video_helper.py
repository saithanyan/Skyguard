"""Lightweight UI-level MP4 video validation, 1 FPS frame extraction, and BLIP/CLIP analysis."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable
import uuid

import cv2
from PIL import Image

from config.settings import DEFAULT_CLIP_CANDIDATES, MISSIONS_DIR

MAX_VIDEO_BYTES: int = 50 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4"})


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
) -> dict[str, Any]:
    """Run existing BLIP + CLIP models on extracted frames without persisting to SQLite."""
    if not frames:
        raise VideoValidationError("No extracted frames provided for analysis.")

    candidates = candidate_descriptions or DEFAULT_CLIP_CANDIDATES
    analyzed_frames: list[dict[str, Any]] = []
    total = len(frames)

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
            }
        )

    top_scenes = Counter(f["top_match"] for f in analyzed_frames if f.get("top_match"))
    unique_captions = list(dict.fromkeys(f["caption"] for f in analyzed_frames if f.get("caption")))
    most_common_scene = top_scenes.most_common(1)[0][0] if top_scenes else "N/A"
    first_ts = analyzed_frames[0]["timestamp_label"]
    last_ts = analyzed_frames[-1]["timestamp_label"]

    summary = (
        f"Analysed {len(analyzed_frames)} sampled frame(s) from '{filename}' "
        f"covering {first_ts} to {last_ts} (~1 FPS). "
        f"Most frequent CLIP scene match: '{most_common_scene}'. "
        f"Observed BLIP descriptions include: {'; '.join(unique_captions[:3])}."
    )

    return {
        "filename": filename,
        "frame_count": len(analyzed_frames),
        "time_span": f"{first_ts} – {last_ts}",
        "most_common_scene": most_common_scene,
        "unique_captions": unique_captions,
        "frames": analyzed_frames,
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


def _hydrate_video_row(row: dict[str, Any]) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    for fm in row.get("frames_meta", []):
        thumb_bytes = b""
        tp = fm.get("thumbnail_path")
        if tp and Path(tp).exists():
            try:
                thumb_bytes = Path(tp).read_bytes()
            except OSError:
                thumb_bytes = b""
        frames.append({**fm, "thumbnail_bytes": thumb_bytes})
    return {
        "video_id": row["video_id"],
        "filename": row["filename"],
        "video_path": row["video_path"],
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
        "summary": row["summary"],
        "created_at": row["created_at"],
    }


def load_mission_video_evidence(db: Any, mission_id: str) -> list[dict[str, Any]]:
    """Load persisted video evidence for `mission_id`, hydrating frame thumbnails from disk."""
    rows = db.query_video_evidence(mission_id=mission_id)
    return [_hydrate_video_row(row) for row in rows]
