"""
src/models/vehicle_detector.py
------------------------------
General road-vehicle detector using stock COCO YOLOv8 weights.

Detects all road vehicles (bicycle, car, motorcycle, bus, truck) so that
WheelClassifier can classify them into 2-Wheeler, 3-Wheeler, 4-Wheeler, and
6+ Wheeler before helmet compliance is gated to 2-wheelers only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from utils.config import load_config, resolve_path

# Standard COCO vehicle class ids:
# 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
DEFAULT_COCO_VEHICLE_CLASSES = [1, 2, 3, 5, 7]


@dataclass
class VehicleDetection:
    """One detected road vehicle."""
    bbox: List[float]          # [x1, y1, x2, y2] in pixel coords
    conf: float
    coco_cls: int
    coco_name: str


class VehicleDetector:
    """YOLOv8 COCO vehicle detector for multi-class traffic scenes."""

    def __init__(self, config: dict | None = None):
        cfg = config or load_config()
        v = cfg.get("vehicle_detector", {})
        self.enabled = bool(v.get("enabled", True))
        self.conf_th = float(v.get("conf_threshold", 0.35))
        self.iou_th = float(v.get("iou_threshold", 0.5))
        self.imgsz = int(v.get("imgsz", 640))
        self.vehicle_classes: List[int] = [
            int(c) for c in v.get("coco_vehicle_classes", DEFAULT_COCO_VEHICLE_CLASSES)
        ]
        self.device = cfg["runtime"]["device"]
        self.model = self._load_model(v.get("weights", "yolov8n.pt"))

    def _load_model(self, weights_path: str):
        from ultralytics import YOLO

        resolved = resolve_path(weights_path)
        if os.path.isfile(resolved):
            return YOLO(resolved)
        return YOLO(weights_path)

    def detect(self, frame_bgr: np.ndarray) -> List[VehicleDetection]:
        """Detect all road vehicles in a BGR frame."""
        if not self.enabled:
            return []

        results = self.model.predict(
            frame_bgr,
            conf=self.conf_th,
            iou=self.iou_th,
            imgsz=self.imgsz,
            classes=self.vehicle_classes,
            device=self.device,
            verbose=False,
        )
        detections: List[VehicleDetection] = []
        if not results:
            return detections

        r = results[0]
        if r.boxes is None:
            return detections

        names = getattr(self.model, "names", {}) or {}
        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = box.xyxy.squeeze().tolist()
            detections.append(
                VehicleDetection(
                    bbox=xyxy,
                    conf=conf,
                    coco_cls=cls_id,
                    coco_name=str(names.get(cls_id, cls_id)),
                )
            )
        return detections


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0
