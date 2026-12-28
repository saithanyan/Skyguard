"""Mission dataset importer with strict validation, safe ZIP extraction, and staged persistence."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config.settings import DEFAULT_MISSION_ID, MISSIONS_DIR
from database.db import SkyguardDatabase
from engine.alert_engine import AlertEngine
from engine.entity_tracker import EntityTracker
from engine.event_processor import EventProcessor
from vision.image_loader import ImageLoadError, SUPPORTED_IMAGE_EXTENSIONS, load_image
from vision.vision_pipeline import VisionPipeline

MAX_FILE_BYTES: int = 50 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES: int = 100 * 1024 * 1024
MAX_ZIP_FILES: int = 100
MAX_ZIP_RATIO: float = 50.0
ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS | {".json", ".csv", ".zip"}


class MissionImportError(Exception):
    """Raised when mission dataset validation, extraction, or staged persistence fails."""


def _validate_iso_timestamp(value: str, context: str) -> str:
    if not value or not isinstance(value, str):
        raise MissionImportError(f"Missing or invalid timestamp in {context}.")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError as exc:
        raise MissionImportError(f"Invalid ISO-8601 timestamp '{value}' in {context}.") from exc


def _optional_float(val: Any, field: str, min_v: float | None = None, max_v: float | None = None) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise MissionImportError(f"Field '{field}' must be numeric, got '{val}'.") from exc
    if min_v is not None and num < min_v:
        raise MissionImportError(f"Field '{field}' ({num}) is below minimum {min_v}.")
    if max_v is not None and num > max_v:
        raise MissionImportError(f"Field '{field}' ({num}) exceeds maximum {max_v}.")
    return num


def _optional_int(val: Any, field: str) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError) as exc:
        raise MissionImportError(f"Field '{field}' must be an integer, got '{val}'.") from exc


class MissionImporter:
    """Validates, stages, processes, and atomically persists uploaded mission datasets."""

    def __init__(
        self,
        db: SkyguardDatabase,
        missions_dir: Path = MISSIONS_DIR,
        vision_pipeline: VisionPipeline | None = None,
    ) -> None:
        self.db = db
        self.missions_dir = Path(missions_dir)
        self.missions_dir.mkdir(parents=True, exist_ok=True)
        self._vision_pipeline = vision_pipeline

    def import_mission(
        self,
        name: str,
        uploaded_files: list[tuple[str, bytes]],
        description: str = "",
        mission_id: str | None = None,
        is_synthetic: bool = True,
        run_vision: bool = True,
        on_progress: Callable[[int, int, str], None] | None = None,
        location: str = "",
    ) -> dict[str, Any]:
        """Validate, process, and atomically persist a new mission from uploaded files."""
        if not name or not name.strip():
            raise MissionImportError("Mission name must be non-empty.")
        if not uploaded_files:
            raise MissionImportError("At least one file must be provided for import.")

        resolved_mid = self._resolve_mission_id(name.strip(), mission_id)
        if resolved_mid == DEFAULT_MISSION_ID:
            raise MissionImportError(f"Cannot overwrite reserved baseline mission '{DEFAULT_MISSION_ID}'.")

        staging_dir = self.missions_dir / f".staging_{resolved_mid}"
        final_dir = self.missions_dir / resolved_mid
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Stage 1: Validate uploads, extract archives safely, parse & validate schemas/images
            frames, telemetry, staged_images, source_types = self._stage_and_validate(
                uploaded_files, staging_dir
            )

            # Stage 2: In-memory processing outside SQLite write transaction
            processor = EventProcessor()
            processed = processor.process_observations(
                frames, telemetry, id_prefix=resolved_mid
            )
            tracked_events, entities = EntityTracker().track_events(
                processed["events"], id_prefix=resolved_mid
            )
            alerts = AlertEngine().evaluate(tracked_events, id_prefix=resolved_mid)

            vision_observations: list[dict[str, Any]] = []
            if staged_images and run_vision:
                pipeline = self._vision_pipeline or VisionPipeline(db=None)
                total = len(staged_images)
                for idx, (image_id, staged_path) in enumerate(staged_images, start=1):
                    if on_progress:
                        on_progress(idx, total, staged_path.name)
                    obs = pipeline.analyze_image(
                        staged_path,
                        image_id=image_id,
                        is_synthetic=False,
                        persist=False,
                        mission_id=resolved_mid,
                    )
                    obs["image_path"] = str(final_dir / "images" / staged_path.name)
                    vision_observations.append(obs)

            source_type = (
                "hybrid"
                if len(source_types) > 1
                else (next(iter(source_types)) if source_types else "uploaded_json")
            )

            # Stage 3: Single atomic SQLite transaction with status='processing'
            self.db.persist_mission_bundle(
                mission_id=resolved_mid,
                name=name.strip(),
                description=description.strip() or f"Imported mission dataset ({source_type}).",
                source_type=source_type,
                is_synthetic=is_synthetic,
                frames=processed["frames"],
                telemetry=processed["telemetry"],
                tracked_entities=entities,
                events=tracked_events,
                alerts=alerts,
                vision_observations=vision_observations,
                location=location.strip(),
            )

            # Stage 4: Finalise staged image directory & verify image paths exist
            try:
                self._finalise_staged_files(staging_dir, final_dir, vision_observations)
            except Exception as exc:
                self.db.update_mission_status(resolved_mid, "failed")
                raise MissionImportError(
                    f"File finalisation failed after database commit; mission marked 'failed': {exc}"
                ) from exc

            # Stage 5: Mark mission 'ready' only after successful file finalisation
            self.db.update_mission_status(resolved_mid, "ready")

            return {
                "mission_id": resolved_mid,
                "status": "ready",
                "counts": self.db.get_table_counts(mission_id=resolved_mid),
                "duplicate_frame_ids": processed["duplicate_frame_ids"],
            }
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def ingest_into_mission(
        self,
        mission_id: str,
        uploaded_files: list[tuple[str, bytes]],
        is_synthetic: bool = False,
        run_vision: bool = True,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Validate, process, and append dataset files into an existing mission."""
        if not uploaded_files:
            raise MissionImportError("At least one file must be provided for import.")
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise MissionImportError(f"Mission '{mission_id}' does not exist.")

        batch_prefix = f"{mission_id}-b{uuid.uuid4().hex[:6]}"
        staging_dir = self.missions_dir / f".staging_{batch_prefix}"
        final_dir = self.missions_dir / mission_id
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            frames, telemetry, staged_images, _source_types = self._stage_and_validate(
                uploaded_files, staging_dir
            )

            # Prevent duplicate frame IDs or image filenames within the same mission
            existing_frame_ids = {
                ev["frame_id"] for ev in self.db.query_events(mission_id=mission_id)
            }
            for f in frames:
                if f["frame_id"] in existing_frame_ids:
                    raise MissionImportError(
                        f"Duplicate frame_id '{f['frame_id']}' already exists in mission '{mission['name']}'."
                    )

            existing_vis = self.db.query_vision_observations(mission_id=mission_id)
            existing_img_names = {Path(v["image_path"]).name for v in existing_vis}
            for _iid, sp in staged_images:
                if sp.name in existing_img_names:
                    raise MissionImportError(
                        f"Duplicate image '{sp.name}' already exists in mission '{mission['name']}'."
                    )

            processor = EventProcessor()
            processed = processor.process_observations(
                frames, telemetry, id_prefix=batch_prefix
            )
            tracked_events, entities = EntityTracker().track_events(
                processed["events"], id_prefix=batch_prefix
            )
            alerts = AlertEngine().evaluate(tracked_events, id_prefix=batch_prefix)

            vision_observations: list[dict[str, Any]] = []
            if staged_images and run_vision:
                pipeline = self._vision_pipeline or VisionPipeline(db=None)
                total = len(staged_images)
                base_idx = len(existing_vis)
                for idx, (_raw_iid, staged_path) in enumerate(staged_images, start=1):
                    if on_progress:
                        on_progress(idx, total, staged_path.name)
                    image_id = f"VIS-{base_idx + idx:04d}"
                    obs = pipeline.analyze_image(
                        staged_path,
                        image_id=image_id,
                        is_synthetic=is_synthetic,
                        persist=False,
                        mission_id=mission_id,
                    )
                    obs["vision_id"] = f"{batch_prefix}-{obs['vision_id']}"
                    obs["image_path"] = str(final_dir / "images" / staged_path.name)
                    vision_observations.append(obs)

            # Copy staged images to final_dir/images/ without removing existing files
            if staged_images:
                images_dest = final_dir / "images"
                images_dest.mkdir(parents=True, exist_ok=True)
                for _iid, sp in staged_images:
                    shutil.copy2(sp, images_dest / sp.name)

            self.db.append_mission_bundle(
                mission_id=mission_id,
                frames=processed["frames"],
                telemetry=processed["telemetry"],
                tracked_entities=entities,
                events=tracked_events,
                alerts=alerts,
                vision_observations=vision_observations,
            )
            self.db.update_mission_status(mission_id, "ready")

            return {
                "mission_id": mission_id,
                "status": "ready",
                "added": {
                    "frames": len(processed["frames"]),
                    "telemetry": len(processed["telemetry"]),
                    "events": len(tracked_events),
                    "alerts": len(alerts),
                    "vision_observations": len(vision_observations),
                },
                "counts": self.db.get_table_counts(mission_id=mission_id),
            }
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    @staticmethod
    def _resolve_mission_id(name: str, explicit_id: str | None) -> str:
        if explicit_id:
            cleaned = "".join(c if c.isalnum() or c in "-_" else "-" for c in explicit_id.strip())
            if not cleaned:
                raise MissionImportError("Provided mission_id is invalid.")
            return cleaned
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        digest = hashlib.sha1(f"{name}|{ts}".encode("utf-8")).hexdigest()[:6]
        return f"msn-{ts}-{digest}"

    def _stage_and_validate(
        self,
        uploaded_files: list[tuple[str, bytes]],
        staging_dir: Path,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, Path]], set[str]]:
        frames: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []
        staged_images: list[tuple[str, Path]] = []
        source_types: set[str] = set()

        images_dir = staging_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        seen_image_names: set[str] = set()

        for raw_name, payload in uploaded_files:
            safe_name = Path(raw_name).name
            if not safe_name or safe_name in (".", ".."):
                raise MissionImportError(f"Unsafe filename: '{raw_name}'.")
            if len(payload) > MAX_FILE_BYTES:
                raise MissionImportError(
                    f"File '{safe_name}' exceeds maximum allowed size ({MAX_FILE_BYTES // (1024 * 1024)} MB)."
                )
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTENSIONS:
                raise MissionImportError(
                    f"Unsupported file type '{ext}' for '{safe_name}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
                )

            if ext == ".zip":
                extracted = self._extract_zip_safely(payload, staging_dir)
                sub_f, sub_t, sub_imgs, sub_types = self._stage_and_validate(extracted, staging_dir)
                frames.extend(sub_f)
                telemetry.extend(sub_t)
                staged_images.extend(sub_imgs)
                source_types.update(sub_types)
            elif ext == ".json":
                f_list, t_list = self._parse_and_validate_json(safe_name, payload)
                frames.extend(f_list)
                telemetry.extend(t_list)
                source_types.add("uploaded_json")
            elif ext == ".csv":
                f_list, t_list = self._parse_and_validate_csv(safe_name, payload)
                frames.extend(f_list)
                telemetry.extend(t_list)
                source_types.add("uploaded_csv")
            elif ext in SUPPORTED_IMAGE_EXTENSIONS:
                if safe_name in seen_image_names:
                    raise MissionImportError(f"Duplicate image filename '{safe_name}' in upload.")
                seen_image_names.add(safe_name)
                dest = (images_dir / safe_name).resolve()
                if not dest.is_relative_to(images_dir.resolve()):
                    raise MissionImportError(f"Unsafe image path '{raw_name}'.")
                dest.write_bytes(payload)
                try:
                    load_image(dest)
                except ImageLoadError as exc:
                    raise MissionImportError(f"Invalid or corrupted image '{safe_name}': {exc}") from exc
                image_id = f"VIS-{len(staged_images) + 1:04d}"
                staged_images.append((image_id, dest))
                source_types.add("uploaded_images")

        # Validate duplicate frame_ids across uploaded files
        seen_fids: set[str] = set()
        for f in frames:
            if f["frame_id"] in seen_fids:
                raise MissionImportError(f"Duplicate frame_id '{f['frame_id']}' detected in upload.")
            seen_fids.add(f["frame_id"])

        return frames, telemetry, staged_images, source_types

    @staticmethod
    def _extract_zip_safely(
        zip_bytes: bytes,
        staging_dir: Path,
    ) -> list[tuple[str, bytes]]:
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise MissionImportError(f"Corrupted ZIP archive: {exc}") from exc

        extracted: list[tuple[str, bytes]] = []
        total_uncompressed = 0
        with zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if len(infos) > MAX_ZIP_FILES:
                raise MissionImportError(
                    f"ZIP archive contains {len(infos)} files, exceeding limit of {MAX_ZIP_FILES}."
                )
            for info in infos:
                member_path = Path(info.filename)
                if member_path.is_absolute() or ".." in member_path.parts or ":" in info.filename:
                    raise MissionImportError(f"Unsafe ZIP entry path rejected: '{info.filename}'.")
                if info.file_size > MAX_FILE_BYTES:
                    raise MissionImportError(f"ZIP entry '{info.filename}' exceeds max file size.")
                if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ZIP_RATIO:
                    raise MissionImportError(
                        f"ZIP entry '{info.filename}' rejected due to excessive compression ratio."
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise MissionImportError("ZIP archive uncompressed size exceeds 100 MB limit.")

                ext = member_path.suffix.lower()
                if ext not in ALLOWED_UPLOAD_EXTENSIONS or ext == ".zip":
                    raise MissionImportError(
                        f"Disallowed file '{info.filename}' inside ZIP archive."
                    )
                target = (staging_dir / member_path.name).resolve()
                if not target.is_relative_to(staging_dir.resolve()):
                    raise MissionImportError(f"ZIP path traversal blocked: '{info.filename}'.")
                extracted.append((member_path.name, zf.read(info)))

        return extracted

    @staticmethod
    def _parse_and_validate_json(
        filename: str,
        payload: bytes,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        try:
            data = json.loads(payload.decode("utf-8"))
        except Exception as exc:
            raise MissionImportError(f"Invalid JSON in '{filename}': {exc}") from exc

        frames: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []

        if isinstance(data, dict):
            raw_frames = data.get("frames", [])
            raw_tel = data.get("telemetry", [])
            if not isinstance(raw_frames, list) or not isinstance(raw_tel, list):
                raise MissionImportError(f"JSON '{filename}' must contain list fields 'frames'/'telemetry'.")
            for idx, f in enumerate(raw_frames, start=1):
                frames.append(MissionImporter._validate_frame_record(f, f"{filename} frame #{idx}", idx))
            for idx, t in enumerate(raw_tel, start=1):
                telemetry.append(MissionImporter._validate_telemetry_record(t, f"{filename} telemetry #{idx}", idx))
        elif isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                if not isinstance(item, dict):
                    raise MissionImportError(f"JSON '{filename}' entry #{idx} must be an object.")
                frames.append(MissionImporter._validate_frame_record(item, f"{filename} row #{idx}", idx))
                if any(k in item for k in ("latitude", "longitude", "altitude_m", "battery_pct")):
                    telemetry.append(MissionImporter._validate_telemetry_record(item, f"{filename} row #{idx}", idx))
        else:
            raise MissionImportError(f"Unsupported JSON root structure in '{filename}'.")

        return frames, telemetry

    @staticmethod
    def _parse_and_validate_csv(
        filename: str,
        payload: bytes,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise MissionImportError(f"CSV '{filename}' must be UTF-8 encoded: {exc}") from exc

        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise MissionImportError(f"CSV '{filename}' is empty or missing headers.")

        required_cols = {"timestamp", "zone", "drone_id"}
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise MissionImportError(
                f"CSV '{filename}' missing required column(s): {sorted(missing)}."
            )

        frames: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []

        for idx, row in enumerate(reader, start=1):
            ts = _validate_iso_timestamp(row.get("timestamp", ""), f"{filename} row #{idx}")
            zone = (row.get("zone") or "").strip()
            drone_id = (row.get("drone_id") or "").strip()
            if not zone or not drone_id:
                raise MissionImportError(f"CSV '{filename}' row #{idx} has empty 'zone' or 'drone_id'.")

            fid = (row.get("frame_id") or f"FRM-{idx:04d}").strip()
            tid = (row.get("telemetry_id") or f"TEL-{idx:04d}").strip()
            desc = (row.get("frame_description") or row.get("description") or f"Patrol observation at {zone}.").strip()
            category = (row.get("object_category") or "none").strip()
            label = (row.get("object_label") or category).strip()
            activity = (row.get("activity") or "routine_patrol_clear").strip()

            detected = []
            if category != "none":
                obj: dict[str, Any] = {
                    "category": category,
                    "label": label,
                    "attributes": {},
                    "confidence": _optional_float(row.get("confidence"), "confidence", 0.0, 1.0),
                }
                if row.get("synthetic_entity_id"):
                    obj["synthetic_entity_id"] = row["synthetic_entity_id"].strip()
                detected.append(obj)

            frames.append(
                {
                    "frame_id": fid,
                    "telemetry_id": tid,
                    "timestamp": ts,
                    "drone_id": drone_id,
                    "zone": zone,
                    "frame_description": desc,
                    "detected_objects": detected,
                    "activity": activity,
                    "lighting": (row.get("lighting") or "daylight").strip(),
                    "is_synthetic": True,
                }
            )
            telemetry.append(
                {
                    "telemetry_id": tid,
                    "frame_id": fid,
                    "timestamp": ts,
                    "drone_id": drone_id,
                    "zone": zone,
                    "latitude": _optional_float(row.get("latitude"), "latitude", -90.0, 90.0),
                    "longitude": _optional_float(row.get("longitude"), "longitude", -180.0, 180.0),
                    "altitude_m": _optional_float(row.get("altitude_m"), "altitude_m", 0.0, 5000.0),
                    "speed_mps": _optional_float(row.get("speed_mps"), "speed_mps", 0.0, 200.0),
                    "heading_deg": _optional_int(row.get("heading_deg"), "heading_deg"),
                    "battery_pct": _optional_float(row.get("battery_pct"), "battery_pct", 0.0, 100.0),
                    "flight_mode": (row.get("flight_mode") or "AUTO_PATROL").strip(),
                    "signal_strength_dbm": _optional_int(row.get("signal_strength_dbm"), "signal_strength_dbm"),
                    "is_synthetic": True,
                }
            )

        if not frames:
            raise MissionImportError(f"CSV '{filename}' contained no data rows.")
        return frames, telemetry

    @staticmethod
    def _validate_frame_record(item: dict[str, Any], context: str, idx: int) -> dict[str, Any]:
        ts = _validate_iso_timestamp(item.get("timestamp", ""), context)
        zone = (item.get("zone") or "").strip()
        drone_id = (item.get("drone_id") or "").strip()
        if not zone or not drone_id:
            raise MissionImportError(f"Missing 'zone' or 'drone_id' in {context}.")
        return {
            "frame_id": (item.get("frame_id") or f"FRM-{idx:04d}").strip(),
            "telemetry_id": (item.get("telemetry_id") or f"TEL-{idx:04d}").strip(),
            "timestamp": ts,
            "drone_id": drone_id,
            "zone": zone,
            "frame_description": item.get("frame_description") or item.get("description") or f"Observation at {zone}",
            "detected_objects": item.get("detected_objects", []),
            "activity": item.get("activity") or "routine_patrol_clear",
            "lighting": item.get("lighting") or "daylight",
            "is_synthetic": bool(item.get("is_synthetic", True)),
        }

    @staticmethod
    def _validate_telemetry_record(item: dict[str, Any], context: str, idx: int) -> dict[str, Any]:
        ts = _validate_iso_timestamp(item.get("timestamp", ""), context)
        zone = (item.get("zone") or "").strip()
        drone_id = (item.get("drone_id") or "").strip()
        if not zone or not drone_id:
            raise MissionImportError(f"Missing 'zone' or 'drone_id' in {context}.")
        return {
            "telemetry_id": (item.get("telemetry_id") or f"TEL-{idx:04d}").strip(),
            "frame_id": (item.get("frame_id") or f"FRM-{idx:04d}").strip(),
            "timestamp": ts,
            "drone_id": drone_id,
            "zone": zone,
            "latitude": _optional_float(item.get("latitude"), "latitude", -90.0, 90.0),
            "longitude": _optional_float(item.get("longitude"), "longitude", -180.0, 180.0),
            "altitude_m": _optional_float(item.get("altitude_m"), "altitude_m", 0.0, 5000.0),
            "speed_mps": _optional_float(item.get("speed_mps"), "speed_mps", 0.0, 200.0),
            "heading_deg": _optional_int(item.get("heading_deg"), "heading_deg"),
            "battery_pct": _optional_float(item.get("battery_pct"), "battery_pct", 0.0, 100.0),
            "flight_mode": item.get("flight_mode") or "AUTO_PATROL",
            "signal_strength_dbm": _optional_int(item.get("signal_strength_dbm"), "signal_strength_dbm"),
            "is_synthetic": bool(item.get("is_synthetic", True)),
        }

    @staticmethod
    def _finalise_staged_files(
        staging_dir: Path,
        final_dir: Path,
        vision_observations: list[dict[str, Any]],
    ) -> None:
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.move(str(staging_dir), str(final_dir))
        for obs in vision_observations:
            if not Path(obs["image_path"]).exists():
                raise MissionImportError(f"Finalised image missing on disk: {obs['image_path']}")
