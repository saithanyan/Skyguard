"""Lightweight single-video IoU + centroid multi-object tracker (visual_unverified)."""

from __future__ import annotations

import math
from typing import Any


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _normalized_centroid_distance(
    box_a: list[float],
    box_b: list[float],
    width: int,
    height: int,
) -> float:
    cx_a = (box_a[0] + box_a[2]) / 2.0
    cy_a = (box_a[1] + box_a[3]) / 2.0
    cx_b = (box_b[0] + box_b[2]) / 2.0
    cy_b = (box_b[1] + box_b[3]) / 2.0
    diag = math.hypot(max(width, 1), max(height, 1))
    return math.hypot(cx_a - cx_b, cy_a - cy_b) / diag


class ObjectTracker:
    """Associates same-class detections across consecutive frames within a single video.

    Tracks are always labelled `visual_unverified` and are never merged across videos.
    """

    def __init__(
        self,
        iou_threshold: float = 0.15,
        max_centroid_dist: float = 0.18,
        max_missed_frames: int = 2,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_centroid_dist = max_centroid_dist
        self.max_missed_frames = max_missed_frames

    def track_frames(
        self,
        per_frame_detections: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Assign `track_id` in-place to detections and return per-video track summaries."""
        active_tracks: dict[str, dict[str, Any]] = {}
        next_idx = 1

        for seq_idx, dets in enumerate(per_frame_detections):
            used_track_ids: set[str] = set()

            # Greedy best-match association by IoU (with centroid fallback for 1 FPS motion)
            for det in dets:
                cls_name = det["class_name"]
                bbox = det["bbox"]
                w = int(det.get("image_width", 1))
                h = int(det.get("image_height", 1))

                best_tid: str | None = None
                best_score = -1.0

                for tid, trk in active_tracks.items():
                    if tid in used_track_ids:
                        continue
                    if trk["class_name"] != cls_name:
                        continue
                    if (seq_idx - trk["_last_seq_idx"]) > self.max_missed_frames + 1:
                        continue

                    iou = _compute_iou(bbox, trk["_last_bbox"])
                    dist = _normalized_centroid_distance(bbox, trk["_last_bbox"], w, h)

                    if iou >= self.iou_threshold:
                        score = 1.0 + iou
                    elif dist <= self.max_centroid_dist:
                        score = 1.0 - dist
                    else:
                        continue

                    if score > best_score:
                        best_score = score
                        best_tid = tid

                if best_tid is None:
                    best_tid = f"TRK-V{next_idx:03d}"
                    next_idx += 1
                    active_tracks[best_tid] = {
                        "track_id": best_tid,
                        "class_name": cls_name,
                        "tracking_mode": "visual_unverified",
                        "first_seen_sec": det["timestamp_sec"],
                        "first_seen_label": det["timestamp_label"],
                        "last_seen_sec": det["timestamp_sec"],
                        "last_seen_label": det["timestamp_label"],
                        "frame_count": 0,
                        "confidences": [],
                        "_seq_indices": set(),
                        "_last_bbox": bbox,
                        "_last_seq_idx": seq_idx,
                    }

                used_track_ids.add(best_tid)
                trk = active_tracks[best_tid]
                trk["last_seen_sec"] = det["timestamp_sec"]
                trk["last_seen_label"] = det["timestamp_label"]
                trk["confidences"].append(float(det["confidence"]))
                trk["_seq_indices"].add(seq_idx)
                trk["frame_count"] = len(trk["_seq_indices"])
                trk["_last_bbox"] = bbox
                trk["_last_seq_idx"] = seq_idx
                det["track_id"] = best_tid

        summaries: list[dict[str, Any]] = []
        for trk in active_tracks.values():
            confs = trk["confidences"]
            summaries.append(
                {
                    "track_id": trk["track_id"],
                    "class_name": trk["class_name"],
                    "tracking_mode": "visual_unverified",
                    "first_seen_sec": trk["first_seen_sec"],
                    "first_seen_label": trk["first_seen_label"],
                    "last_seen_sec": trk["last_seen_sec"],
                    "last_seen_label": trk["last_seen_label"],
                    "frame_count": trk["frame_count"],
                    "max_confidence": round(max(confs), 4) if confs else 0.0,
                    "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
                }
            )
        return summaries
