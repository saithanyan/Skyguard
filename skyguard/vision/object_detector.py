"""Lightweight CPU-compatible YOLO object detector for SKYGUARD."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from config.settings import BASE_DIR, DATA_DIR

SUPPORTED_SECURITY_CLASSES: frozenset[str] = frozenset(
    {"person", "car", "truck", "bus", "bicycle", "motorcycle"}
)


class ObjectDetectorError(Exception):
    """Raised when YOLO model loading or inference fails."""


class ObjectDetector:
    """Runs pretrained COCO YOLO11n/YOLOv8n object detection on CPU."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        device: str = "cpu",
        classes_filter: frozenset[str] | None = SUPPORTED_SECURITY_CLASSES,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.device = device
        self.classes_filter = classes_filter
        self._model = model

    def load_model(self) -> Any:
        """Lazily load the YOLO model on CPU."""
        if self._model is not None:
            return self._model
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / ".ultralytics"))
            from ultralytics import YOLO

            local_candidate = BASE_DIR / self.model_name
            resolved = str(local_candidate) if local_candidate.exists() else self.model_name
            self._model = YOLO(resolved)
            return self._model
        except Exception as exc:
            raise ObjectDetectorError(
                f"Failed to load YOLO detector '{self.model_name}': {exc}"
            ) from exc

    def unload_model(self) -> None:
        """Release cached model reference to free RAM when needed."""
        self._model = None

    def detect_frame(
        self,
        image: Image.Image | np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        timestamp_label: str = "00:00",
    ) -> list[dict[str, Any]]:
        """Run object detection on a single frame and return structured detections."""
        model = self.load_model()
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
            width, height = rgb.size
            input_arr = np.asarray(rgb)
        else:
            input_arr = image
            height, width = int(input_arr.shape[0]), int(input_arr.shape[1])

        try:
            results = model.predict(
                source=input_arr,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise ObjectDetectorError(f"YOLO inference failed on frame {frame_index}: {exc}") from exc

        detections: list[dict[str, Any]] = []
        if not results:
            return detections

        res = results[0]
        names = getattr(res, "names", None) or getattr(model, "names", {})
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return detections

        xyxy_list = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
        conf_list = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
        cls_list = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)

        for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
            cls_idx = int(cls_val)
            class_name = str(names.get(cls_idx, cls_idx) if isinstance(names, dict) else names[cls_idx])
            if self.classes_filter is not None and class_name not in self.classes_filter:
                continue
            x1, y1, x2, y2 = [round(float(v), 1) for v in coords[:4]]
            detections.append(
                {
                    "frame_index": int(frame_index),
                    "timestamp_sec": round(float(timestamp_sec), 2),
                    "timestamp_label": str(timestamp_label),
                    "class_name": class_name,
                    "confidence": round(float(conf_val), 4),
                    "bbox": [x1, y1, x2, y2],
                    "image_width": width,
                    "image_height": height,
                }
            )
        return detections


def draw_detections_on_image(
    image_bytes: bytes,
    detections: list[dict[str, Any]],
) -> bytes:
    """Draw bounding boxes, class names, confidence scores, and track IDs onto JPEG bytes."""
    if not image_bytes or not detections:
        return image_bytes

    import cv2

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return image_bytes

    color_map = {
        "person": (59, 130, 246),      # BGR-ish blue/amber
        "car": (246, 130, 59),         # electric blue in BGR
        "truck": (16, 185, 129),       # emerald green in BGR
        "bus": (245, 158, 11),
        "motorcycle": (168, 85, 247),
        "bicycle": (14, 165, 233),
    }

    for det in detections:
        bbox = det.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cls_name = str(det.get("class_name", "object"))
        conf = float(det.get("confidence", 0.0))
        trk = det.get("track_id")
        bgr_color = color_map.get(cls_name, (246, 130, 59))

        cv2.rectangle(bgr, (x1, y1), (x2, y2), bgr_color, 2)
        label = f"{cls_name} {conf:.2f}"
        if trk:
            label = f"{trk} | {label}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(bgr, (x1, ty1), (x1 + tw + 8, ty1 + th + 6), bgr_color, -1)
        cv2.putText(
            bgr,
            label,
            (x1 + 4, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return encoded.tobytes() if ok else image_bytes
