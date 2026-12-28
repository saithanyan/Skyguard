"""Phase 2B tests: Mission dataset importer, validation, security, and mission isolation."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_MISSION_ID, VISION_SAMPLES_DIR
from database.db import SkyguardDatabase
from engine.mission_importer import MissionImportError, MissionImporter
from vision.blip_captioner import BlipCaptioner
from vision.clip_analyzer import ClipAnalyzer
from vision.vision_pipeline import VisionPipeline


class _FakeBlipProc:
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((1, 3, 224, 224))}

    def decode(self, token_ids, skip_special_tokens=True):
        return "an aerial view of a warehouse roof"


class _FakeBlipModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3]])


class _FakeClipProc:
    def __call__(self, text, images, return_tensors="pt", padding=True):
        return {"input_ids": torch.zeros((len(text), 4), dtype=torch.long)}


class _FakeClipModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        n = kwargs["input_ids"].shape[0]
        return SimpleNamespace(logits_per_image=torch.tensor([[20.0 + i for i in range(n)]]))


def _mock_vision_pipeline() -> VisionPipeline:
    return VisionPipeline(
        db=None,
        blip_captioner=BlipCaptioner(device="cpu", processor=_FakeBlipProc(), model=_FakeBlipModel()),
        clip_analyzer=ClipAnalyzer(device="cpu", processor=_FakeClipProc(), model=_FakeClipModel()),
    )


def test_json_and_csv_mission_imports(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "importer.db")
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")

    # 1. JSON import
    json_payload = json.dumps(
        {
            "frames": [
                {
                    "frame_id": "FRM-0001",
                    "telemetry_id": "TEL-0001",
                    "timestamp": "2026-12-28T06:00:00+00:00",
                    "drone_id": "DRONE-X",
                    "zone": "Main Gate",
                    "frame_description": "White van entering gate.",
                    "detected_objects": [
                        {
                            "category": "vehicle",
                            "label": "delivery_van",
                            "synthetic_entity_id": "SYN-VAN-1",
                            "attributes": {},
                            "confidence": 0.92,
                        }
                    ],
                    "activity": "vehicle_entering",
                }
            ],
            "telemetry": [
                {
                    "telemetry_id": "TEL-0001",
                    "frame_id": "FRM-0001",
                    "timestamp": "2026-12-28T06:00:00+00:00",
                    "drone_id": "DRONE-X",
                    "zone": "Main Gate",
                    "latitude": 37.422,
                    "longitude": -122.084,
                    "altitude_m": 25.0,
                    "battery_pct": 91.0,
                }
            ],
        }
    ).encode("utf-8")

    res_json = importer.import_mission(
        name="JSON Patrol",
        uploaded_files=[("patrol.json", json_payload)],
        mission_id="msn-json-1",
        run_vision=False,
    )
    assert res_json["status"] == "ready"
    assert res_json["counts"]["frames"] == 1
    assert res_json["counts"]["events"] == 1

    # 2. CSV import
    csv_payload = (
        "timestamp,zone,drone_id,frame_id,telemetry_id,description,object_category,object_label,latitude,longitude,altitude_m,battery_pct\n"
        "2026-12-28T07:00:00+00:00,Parking Lot,DRONE-Y,FRM-0001,TEL-0001,Sedan parked,vehicle,parked_sedan,37.421,-122.085,30.0,88.0\n"
    ).encode("utf-8")

    res_csv = importer.import_mission(
        name="CSV Patrol",
        uploaded_files=[("patrol.csv", csv_payload)],
        mission_id="msn-csv-1",
        run_vision=False,
    )
    assert res_csv["status"] == "ready"
    assert res_csv["counts"]["frames"] == 1
    assert db.get_table_counts(mission_id=DEFAULT_MISSION_ID)["frames"] == 0  # demo untouched/separate


def test_zip_and_image_import_with_mocked_vision(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "zip_import.db")
    importer = MissionImporter(
        db=db,
        missions_dir=tmp_path / "missions",
        vision_pipeline=_mock_vision_pipeline(),
    )

    from PIL import Image

    img_buf = io.BytesIO()
    Image.new("RGB", (160, 120), color=(50, 90, 130)).save(img_buf, format="JPEG")
    sample_bytes = img_buf.getvalue()
    csv_bytes = (
        "timestamp,zone,drone_id,description\n"
        "2026-12-28T08:00:00+00:00,Warehouse Loading Bay,DRONE-Z,Routine sweep\n"
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("telemetry.csv", csv_bytes)
        zf.writestr("images/aerial_01.jpg", sample_bytes)

    res = importer.import_mission(
        name="Hybrid ZIP Mission",
        uploaded_files=[("bundle.zip", buf.getvalue())],
        mission_id="msn-zip-1",
        run_vision=True,
    )
    assert res["status"] == "ready"
    assert res["counts"]["frames"] == 1
    assert res["counts"]["vision_observations"] == 1

    vis = db.query_vision_observations(mission_id="msn-zip-1")
    assert len(vis) == 1
    assert Path(vis[0]["image_path"]).exists()
    assert vis[0]["caption"] == "an aerial view of a warehouse roof"


def test_duplicate_source_ids_across_two_missions_remain_isolated(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "dup_ids.db")
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")

    identical_csv = (
        "timestamp,zone,drone_id,frame_id,telemetry_id,description,object_category,object_label,synthetic_entity_id\n"
        "2026-12-26T18:28:00+00:00,Main Gate,DRONE-1,FRM-0001,TEL-0001,Person 1,person,unknown_pedestrian,SYN-1\n"
        "2026-12-26T18:38:00+00:00,Main Gate,DRONE-1,FRM-0002,TEL-0002,Person 2,person,unknown_pedestrian,SYN-1\n"
        "2026-12-26T18:48:00+00:00,Main Gate,DRONE-1,FRM-0003,TEL-0003,Person 3,person,unknown_pedestrian,SYN-1\n"
    ).encode("utf-8")

    r1 = importer.import_mission("Mission One", [("m1.csv", identical_csv)], mission_id="msn-one", run_vision=False)
    r2 = importer.import_mission("Mission Two", [("m2.csv", identical_csv)], mission_id="msn-two", run_vision=False)

    assert r1["counts"]["events"] == 3 and r2["counts"]["events"] == 3
    ev1 = {e["event_id"] for e in db.query_events(mission_id="msn-one")}
    ev2 = {e["event_id"] for e in db.query_events(mission_id="msn-two")}
    assert ev1.isdisjoint(ev2)

    al1 = db.query_alerts(mission_id="msn-one")
    al2 = db.query_alerts(mission_id="msn-two")
    assert len(al1) >= 1 and len(al2) >= 1
    assert set(al1[0]["supporting_event_ids"]).issubset(ev1)
    assert set(al2[0]["supporting_event_ids"]).issubset(ev2)


def test_invalid_datasets_malicious_zip_and_duplicates_rejected(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "invalid.db")
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")

    # 1. Path traversal in ZIP
    buf_trav = io.BytesIO()
    with zipfile.ZipFile(buf_trav, "w") as zf:
        zf.writestr("../../evil.jpg", b"bad")
    with pytest.raises(MissionImportError, match="Unsafe ZIP entry"):
        importer.import_mission("Bad ZIP", [("bad.zip", buf_trav.getvalue())], mission_id="msn-bad-1")

    # 2. Missing required CSV columns
    with pytest.raises(MissionImportError, match="missing required column"):
        importer.import_mission("Bad CSV", [("bad.csv", b"zone,drone_id\nMain Gate,D1\n")], mission_id="msn-bad-2")

    # 3. Corrupted image
    with pytest.raises(MissionImportError, match="Invalid or corrupted image"):
        importer.import_mission("Bad IMG", [("corrupt.jpg", b"not-a-jpeg")], mission_id="msn-bad-3")

    # 4. Duplicate frame_id inside upload
    dup_csv = (
        "timestamp,zone,drone_id,frame_id\n"
        "2026-12-28T01:00:00+00:00,Main Gate,D1,FRM-1\n"
        "2026-12-28T01:05:00+00:00,Main Gate,D1,FRM-1\n"
    ).encode("utf-8")
    with pytest.raises(MissionImportError, match="Duplicate frame_id"):
        importer.import_mission("Dup CSV", [("dup.csv", dup_csv)], mission_id="msn-bad-4")

    # Verify zero partial missions were persisted
    assert [m["mission_id"] for m in db.list_missions()] == [DEFAULT_MISSION_ID]


def test_failed_file_finalisation_marks_mission_failed_never_ready(tmp_path: Path) -> None:
    db = SkyguardDatabase(db_path=tmp_path / "fail_finalise.db")
    importer = MissionImporter(db=db, missions_dir=tmp_path / "missions")

    csv_payload = (
        "timestamp,zone,drone_id,description\n"
        "2026-12-28T08:00:00+00:00,Main Gate,DRONE-1,Gate check\n"
    ).encode("utf-8")

    with patch.object(
        MissionImporter,
        "_finalise_staged_files",
        side_effect=OSError("Disk full during move"),
    ):
        with pytest.raises(MissionImportError, match="marked 'failed'"):
            importer.import_mission(
                "Fail Finalise",
                [("gate.csv", csv_payload)],
                mission_id="msn-fail-1",
                run_vision=False,
            )

    missions = {m["mission_id"]: m for m in db.list_missions()}
    assert missions["msn-fail-1"]["status"] == "failed"
