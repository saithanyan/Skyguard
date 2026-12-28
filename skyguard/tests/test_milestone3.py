"""Milestone 3 unit tests for SKYGUARD Vision Intelligence (mocked models for fast CI)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import VISION_MANIFEST_PATH, VISION_SAMPLES_DIR
from database.db import SkyguardDatabase
from vision.blip_captioner import BlipCaptioner, BlipCaptionerError
from vision.clip_analyzer import ClipAnalyzer, ClipAnalyzerError
from vision.image_loader import ImageLoadError, load_image
from vision.vision_pipeline import VisionPipeline


class _FakeBlipProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((1, 3, 224, 224))}

    def decode(self, token_ids, skip_special_tokens=True):
        return "an aerial view of cars on a city street"


class _FakeBlipModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3, 4]])


class _FakeClipProcessor:
    def __call__(self, text, images, return_tensors="pt", padding=True):
        return {"input_ids": torch.zeros((len(text), 4), dtype=torch.long)}


class _FakeClipModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        # Return deterministic descending/varied logits for 3 candidates
        n = kwargs["input_ids"].shape[0]
        scores = torch.tensor([[18.5 + (idx * 2.1) for idx in range(n)]])
        return SimpleNamespace(logits_per_image=scores)


def test_vision_samples_manifest_and_image_loader(tmp_path: Path) -> None:
    from PIL import Image

    assert VISION_MANIFEST_PATH.exists(), "manifest.json is missing"
    manifest = json.loads(VISION_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "attribution" in manifest
    assert "samples" in manifest and isinstance(manifest["samples"], list)

    sample_img = tmp_path / "sample_frame.jpg"
    Image.new("RGB", (160, 120), color=(40, 90, 160)).save(sample_img, format="JPEG")
    loaded = load_image(sample_img)
    assert loaded["image"].mode == "RGB"
    assert loaded["width"] == 160
    assert loaded["height"] == 120


def test_invalid_image_handling(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "does_not_exist.jpg")

    # Unsupported extension
    txt_file = tmp_path / "not_an_image.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ImageLoadError):
        load_image(txt_file)

    # Corrupted JPEG
    bad_jpg = tmp_path / "corrupt.jpg"
    bad_jpg.write_bytes(b"not-valid-jpeg-bytes")
    with pytest.raises(ImageLoadError):
        load_image(bad_jpg)


def test_blip_captioner_output_structure_and_cpu_inference(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.jpg"
    Image.new("RGB", (160, 120), color=(40, 80, 120)).save(sample_path, format="JPEG")
    loaded = load_image(sample_path)

    captioner = BlipCaptioner(
        device="cpu",
        processor=_FakeBlipProcessor(),
        model=_FakeBlipModel(),
    )
    result = captioner.generate_caption(loaded["image"])

    assert result["caption"] == "an aerial view of cars on a city street"
    assert result["device"] == "cpu"
    assert result["task"] == "image_captioning"
    assert "blip" in result["model_name"].lower()


def test_clip_analyzer_ranking_output_structure(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.jpg"
    Image.new("RGB", (160, 120), color=(40, 80, 120)).save(sample_path, format="JPEG")
    loaded = load_image(sample_path)

    candidates = [
        "open rural field",
        "crowded parking lot",
        "aerial view of vehicles on a road",
    ]
    analyzer = ClipAnalyzer(
        device="cpu",
        processor=_FakeClipProcessor(),
        model=_FakeClipModel(),
    )
    result = analyzer.rank_descriptions(loaded["image"], candidate_descriptions=candidates)

    assert result["device"] == "cpu"
    assert result["task"] == "image_text_similarity_matching"
    assert result["is_calibrated_probability"] is False
    assert result["top_match"] == "aerial view of vehicles on a road"

    ranked = result["ranked_candidates"]
    assert len(ranked) == 3
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    assert ranked[0]["similarity_score"] >= ranked[1]["similarity_score"] >= ranked[2]["similarity_score"]


def test_vision_pipeline_persistence_safe_migration_and_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "migrate_test.db"

    # Simulate a pre-existing Milestone 2 database without vision_observations
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE frames (
                frame_id TEXT PRIMARY KEY,
                telemetry_id TEXT,
                timestamp TEXT NOT NULL,
                drone_id TEXT NOT NULL,
                zone TEXT NOT NULL,
                frame_description TEXT NOT NULL,
                detected_objects_json TEXT NOT NULL,
                activity TEXT NOT NULL,
                lighting TEXT,
                is_synthetic INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            """
            INSERT INTO frames VALUES (
                'FRM-EXISTING-1', 'TEL-1', '2026-12-27T00:00:00+00:00',
                'SG-DRONE-01', 'Main Gate', 'Existing frame', '[]', 'routine_patrol_clear', 'night_ir', 1
            )
            """
        )

    # Safe migration should add vision_observations without deleting existing frames
    db = SkyguardDatabase(db_path=db_path)
    assert db.get_table_counts()["frames"] == 1

    pipeline = VisionPipeline(
        db=db,
        blip_captioner=BlipCaptioner(
            device="cpu", processor=_FakeBlipProcessor(), model=_FakeBlipModel()
        ),
        clip_analyzer=ClipAnalyzer(
            device="cpu", processor=_FakeClipProcessor(), model=_FakeClipModel()
        ),
    )

    sample_path = tmp_path / "sample.jpg"
    Image.new("RGB", (160, 120), color=(40, 80, 120)).save(sample_path, format="JPEG")
    obs1 = pipeline.analyze_image(
        sample_path,
        image_id="VIS-0001",
        candidate_descriptions=["open field", "city road", "aerial vehicles"],
        is_synthetic=False,
    )
    # Re-analyze the exact same image — must not create duplicate rows
    obs2 = pipeline.analyze_image(
        sample_path,
        image_id="VIS-0001",
        candidate_descriptions=["open field", "city road", "aerial vehicles"],
        is_synthetic=False,
    )

    assert obs1["vision_id"] == obs2["vision_id"]
    assert db.get_table_counts()["vision_observations"] == 1
    assert db.get_table_counts()["frames"] == 1

    stored = db.query_vision_observations(image_id="VIS-0001")
    assert len(stored) == 1
    assert stored[0]["caption"] == "an aerial view of cars on a city street"
    assert stored[0]["is_synthetic"] is False


def test_model_loading_failures_raise_clean_errors() -> None:
    with patch("transformers.BlipProcessor.from_pretrained", side_effect=OSError("offline")):
        captioner = BlipCaptioner(model_name="invalid/blip-model", device="cpu")
        with pytest.raises(BlipCaptionerError):
            captioner.load_model()

    with patch("transformers.CLIPProcessor.from_pretrained", side_effect=OSError("offline")):
        analyzer = ClipAnalyzer(model_name="invalid/clip-model", device="cpu")
        with pytest.raises(ClipAnalyzerError):
            analyzer.load_model()
