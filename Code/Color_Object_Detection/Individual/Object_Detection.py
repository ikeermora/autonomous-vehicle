"""Script 7: contour-based ball/bucket CANDIDATES, not a trained classifier.

Run in Thonny for a synthetic shape self-check (no camera needed).
Run preview_vision.py to use the camera. Thresholds below are starting values;
validate them on actual objects at multiple distances and viewing angles.
Ambiguous, clipped, or conflicting-color contours remain 'unknown'.
"""

from dataclasses import replace
from math import pi
from time import monotonic

import cv2
import numpy as np

from vision_types import CameraDetection

DEFAULT_RULES = {
    "ball_min_circularity": 0.78,
    "ball_min_aspect": 0.85,
    "ball_max_aspect": 1.18,
    "ball_min_solidity": 0.92,
    "ball_min_extent": 0.60,
    "ball_max_extent": 0.88,
    "bucket_min_aspect": 0.55,
    "bucket_max_aspect": 0.95,
    "bucket_min_circularity": 0.35,
    "bucket_max_circularity": 0.80,
    "bucket_min_solidity": 0.88,
    "bucket_min_extent": 0.70,
    "duplicate_iou": 0.80,
}


def measure_contour(contour, image_shape):
    """Measure a contour. Width is its horizontal span, not rotated width."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0 or perimeter <= 0:
        return None
    points = np.asarray(contour).reshape(-1, 2)
    low, high = points.min(axis=0), points.max(axis=0)
    width, height = (high - low).astype(float)
    if width <= 0 or height <= 0:
        return None
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    image_height, image_width = image_shape[:2]
    return {
        "area": area,
        "circularity": float(min(1.0, 4 * pi * area / perimeter ** 2)),
        "aspect": float(width / height),
        "solidity": float(area / hull_area) if hull_area > 0 else 0.0,
        "extent": float(area / (width * height)),
        "center_x_px": float((low[0] + high[0]) / 2),
        "center_y_px": float((low[1] + high[1]) / 2),
        "width_px": float(width),
        "height_px": float(height),
        "touches_image_edge": bool(
            low[0] <= 1 or low[1] <= 1
            or high[0] >= image_width - 2 or high[1] >= image_height - 2
        )
    }


def classify_object(features, config=None):
    """Require an exclusive shape match; unknown is a valid outcome."""
    if features is None or features["touches_image_edge"]:
        return "unknown"
    rules = {**DEFAULT_RULES, **(config or {}).get("classification", {})}
    ball = (
        features["circularity"] >= rules["ball_min_circularity"]
        and rules["ball_min_aspect"] <= features["aspect"] <= rules["ball_max_aspect"]
        and features["solidity"] >= rules["ball_min_solidity"]
        and rules["ball_min_extent"] <= features["extent"] <= rules["ball_max_extent"]
    )
    bucket = (
        rules["bucket_min_circularity"] <= features["circularity"] <= rules["bucket_max_circularity"]
        and rules["bucket_min_aspect"] <= features["aspect"] <= rules["bucket_max_aspect"]
        and features["solidity"] >= rules["bucket_min_solidity"]
        and features["extent"] >= rules["bucket_min_extent"]
    )
    if ball == bucket:
        return "unknown"
    return "ball" if ball else "bucket"


def _box_iou(first, second):
    def edges(item):
        return (item.center_x_px - item.width_px / 2,
                item.center_y_px - item.height_px / 2,
                item.center_x_px + item.width_px / 2,
                item.center_y_px + item.height_px / 2)
    ax0, ay0, ax1, ay1 = edges(first)
    bx0, by0, bx1, by1 = edges(second)
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = first.width_px * first.height_px + second.width_px * second.height_px - intersection
    return intersection / union if union > 0 else 0.0


def remove_duplicates(candidates, iou_threshold=0.80):
    """Collapse high-overlap duplicates. Conflicting labels lose identity."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("duplicate_iou must be in (0, 1].")
    kept = []
    for item in sorted(candidates, key=lambda item: item.contour_area_px, reverse=True):
        match = next((i for i, other in enumerate(kept)
                      if _box_iou(item, other) >= iou_threshold), None)
        if match is None:
            kept.append(item)
        elif item.color != kept[match].color or item.object_type != kept[match].object_type:
            kept[match] = replace(kept[match], color=None, object_type="unknown")
    return [replace(item, detection_id=i) for i, item in enumerate(kept)]


def detect_objects(contours_by_color, image_shape, config, timestamp=None):
    """Consume script 5's contours; return script 2's CameraDetection list."""
    if timestamp is None:
        timestamp = monotonic()
    candidates = []
    minimum = config["image_processing"]["minimum_contour_area_px"]
    for color, contours in contours_by_color.items():
        for contour in contours:
            features = measure_contour(contour, image_shape)
            if features is None or features["area"] < minimum:
                continue
            candidates.append(CameraDetection(
                detection_id=len(candidates),
                object_type=classify_object(features, config), color=color,
                center_x_px=features["center_x_px"], center_y_px=features["center_y_px"],
                width_px=features["width_px"], height_px=features["height_px"],
                contour_area_px=features["area"], circularity=features["circularity"],
                touches_image_edge=features["touches_image_edge"], timestamp=timestamp
            ))
    threshold = config.get("classification", {}).get("duplicate_iou", DEFAULT_RULES["duplicate_iou"])
    return remove_duplicates(candidates, threshold)


def main():
    """Synthetic shape check only; this does not validate real-world accuracy."""
    from tune_colors import load_project_config
    image = np.zeros((480, 640), dtype=np.uint8)
    cv2.circle(image, (150, 230), 45, 255, -1)
    cv2.rectangle(image, (350, 150), (430, 250), 255, -1)
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = detect_objects({"red": contours}, image.shape, load_project_config())
    for item in detections:
        print(item)
    print("Synthetic demonstration only. Validate rules with actual balls and buckets.")


if __name__ == "__main__":
    main()
