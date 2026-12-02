"""Detection engines for RoadTrace.

The classical engine is a transparent OpenCV baseline. The YOLO engine takes a
loaded Ultralytics model and is intended for custom pothole weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class Pothole:
    x: int
    y: int
    width: int
    height: int
    area_ratio: float
    severity: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 3}
SEVERITY_COLOUR = {
    "low": (90, 200, 120),
    "medium": (0, 190, 255),
    "high": (40, 40, 255),
}


def _severity_from_area(area_ratio: float) -> str:
    if area_ratio >= 0.025:
        return "high"
    if area_ratio >= 0.008:
        return "medium"
    return "low"


def detect_classical(
    image_bgr: np.ndarray,
    min_area_ratio: float = 0.002,
    threshold: int = 80,
) -> list[Pothole]:
    """Detect dark, compact road defects with a black-hat baseline.

    This engine is intentionally simple: it works without a trained model and
    exposes the mask so the user can see what the algorithm responded to.
    """

    if image_bgr is None or image_bgr.size == 0:
        return []

    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, mask = cv2.threshold(blackhat, int(threshold), 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), dtype=np.uint8),
        iterations=1,
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detections: list[Pothole] = []
    frame_area = float(width * height)

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue

        area_ratio = area / frame_area
        if area_ratio < float(min_area_ratio):
            continue

        x, y, box_width, box_height = cv2.boundingRect(contour)
        if box_width < 12 or box_height < 8:
            continue

        aspect = box_width / max(box_height, 1)
        fill = area / max(float(box_width * box_height), 1.0)
        if not 0.35 <= aspect <= 4.0:
            continue
        if fill < 0.25:
            continue

        severity = _severity_from_area(area_ratio)
        confidence = min(
            0.95,
            0.35 + (fill * 0.45) + min(area_ratio * 8.0, 0.15),
        )

        detections.append(
            Pothole(
                x=int(x),
                y=int(y),
                width=int(box_width),
                height=int(box_height),
                area_ratio=round(area_ratio, 6),
                severity=severity,
                confidence=round(float(confidence), 4),
            )
        )

    detections.sort(key=lambda item: item.area_ratio, reverse=True)
    return detections


def detect_yolo(
    image_bgr: np.ndarray,
    model: Any,
    confidence: float = 0.25,
    image_size: int = 640,
) -> list[Pothole]:
    """Run a loaded Ultralytics YOLO model and convert boxes to Pothole items."""

    if image_bgr is None or image_bgr.size == 0 or model is None:
        return []

    height, width = image_bgr.shape[:2]
    frame_area = float(width * height)
    results = model.predict(
        source=image_bgr,
        conf=float(confidence),
        imgsz=int(image_size),
        verbose=False,
    )

    detections: list[Pothole] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            box_width = max(1, x2 - x1)
            box_height = max(1, y2 - y1)
            area_ratio = (box_width * box_height) / frame_area
            detections.append(
                Pothole(
                    x=x1,
                    y=y1,
                    width=box_width,
                    height=box_height,
                    area_ratio=round(float(area_ratio), 6),
                    severity=_severity_from_area(area_ratio),
                    confidence=round(float(box.conf[0]), 4),
                )
            )

    detections.sort(key=lambda item: item.area_ratio, reverse=True)
    return detections


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Pothole],
    show_confidence: bool = True,
) -> np.ndarray:
    """Return an annotated copy of the image."""

    canvas = image_bgr.copy()
    for item in detections:
        colour = SEVERITY_COLOUR.get(item.severity, (255, 255, 255))
        cv2.rectangle(
            canvas,
            (item.x, item.y),
            (item.x + item.width, item.y + item.height),
            colour,
            2,
        )

        label = item.severity.upper()
        if show_confidence:
            label += f"  {item.confidence:.0%}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, scale, thickness
        )
        top = max(0, item.y - text_height - baseline - 8)
        cv2.rectangle(
            canvas,
            (item.x, top),
            (item.x + text_width + 10, item.y),
            colour,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (item.x + 5, item.y - baseline - 4),
            font,
            scale,
            (10, 10, 10),
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def severity_score(detections: list[Pothole]) -> float:
    """Return a 0-100 weighted severity score."""

    if not detections:
        return 0.0
    average_weight = sum(
        SEVERITY_WEIGHT.get(item.severity, 1) for item in detections
    ) / len(detections)
    return round((average_weight / 3.0) * 100.0, 1)


def count_by_severity(detections: list[Pothole]) -> dict[str, int]:
    counts = {"low": 0, "medium": 0, "high": 0}
    for item in detections:
        counts[item.severity] = counts.get(item.severity, 0) + 1
    return counts
