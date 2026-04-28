from __future__ import annotations
"""
inference.py — YOLOv8 model loading and single-frame object detection.

Wraps Ultralytics YOLOv8 so the rest of the pipeline works with a clean
Detection dataclass rather than raw Ultralytics result objects.
"""

import time
from dataclasses import dataclass
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    YOLO_WEIGHTS,
    YOLO_CONFIDENCE,
    YOLO_IOU,
    YOLO_CLASSES,
    YOLO_IMAGE_SIZE,
)
from logger import get_logger

logger = get_logger()

# =============================================================================
# DETECTION DATA CLASS
# =============================================================================

@dataclass
class Detection:
    """Single object detection result.

    Attributes:
        box:        Bounding box as (x1, y1, x2, y2) integers in pixel space.
        label:      COCO class name string (e.g. "car", "person").
        confidence: Detection confidence score in [0, 1].
        class_id:   Integer COCO class index.
    """
    box: tuple[int, int, int, int]
    label: str
    confidence: float
    class_id: int


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_yolo() -> YOLO:
    """Load YOLOv8n model from the configured weights path.

    Ultralytics downloads yolov8n.pt automatically on first run if the file
    is not present at YOLO_WEIGHTS. Subsequent calls use the cached file.

    Returns:
        Loaded YOLO model instance.
    """
    model = YOLO(YOLO_WEIGHTS)
    logger.info(f"YOLOv8 loaded from {YOLO_WEIGHTS}")
    return model


# =============================================================================
# SINGLE-FRAME INFERENCE
# =============================================================================

def run_inference(
    model: YOLO,
    frame: np.ndarray,
) -> tuple[list[Detection], float]:
    """Run YOLOv8 detection on a single BGR frame.

    Args:
        model: Loaded YOLO instance.
        frame: BGR uint8 frame from OpenCV.

    Returns:
        Tuple of:
            detections (list[Detection]) — all detections above confidence threshold.
            inference_ms (float)         — wall-clock inference time in milliseconds.
    """
    t0 = time.perf_counter()

    results = model.predict(
        source=frame,
        conf=YOLO_CONFIDENCE,
        iou=YOLO_IOU,
        classes=YOLO_CLASSES,
        imgsz=YOLO_IMAGE_SIZE,
        verbose=False,
    )

    inference_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[Detection] = []
    if results and results[0].boxes is not None:
        boxes_data = results[0].boxes
        names = model.names

        for i in range(len(boxes_data)):
            xyxy  = boxes_data.xyxy[i].cpu().numpy().astype(int)
            conf  = float(boxes_data.conf[i].cpu().numpy())
            cls_id = int(boxes_data.cls[i].cpu().numpy())
            label = names.get(cls_id, str(cls_id))

            detections.append(Detection(
                box=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                label=label,
                confidence=conf,
                class_id=cls_id,
            ))

    return detections, inference_ms


# =============================================================================
# DETECTION STATISTICS HELPERS
# =============================================================================

def average_confidence(detections: list[Detection]) -> float:
    """Return mean confidence across a list of detections, or 0.0 if empty.

    Args:
        detections: List of Detection objects.

    Returns:
        Mean confidence float in [0, 1].
    """
    if not detections:
        return 0.0
    return float(np.mean([d.confidence for d in detections]))


def detections_by_class(detections: list[Detection]) -> dict[str, list[Detection]]:
    """Group detections by their label string.

    Args:
        detections: List of Detection objects.

    Returns:
        Dict mapping label → list of Detections with that label.
    """
    groups: dict[str, list[Detection]] = {}
    for d in detections:
        groups.setdefault(d.label, []).append(d)
    return groups
