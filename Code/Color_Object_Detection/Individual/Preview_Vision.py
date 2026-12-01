"""Script 9: live camera-only detection preview and reproducible samples.

Run this on the Pi desktop. Imports scripts 1-3 and 5-8 from the same folder.
Q/Escape quits, M toggles mask windows, S records a sample under vision_samples/.
It does not move the robot or connect to LiDAR.
"""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from object_detection import detect_objects
from tune_colors import load_project_config
from vision_geometry import (
    load_camera_geometry, estimate_camera_detection, estimate_observation
)


def draw_detections(frame, detections, observations=None):
    """Return an annotated copy; never draw on the processing input."""
    display = frame.copy()
    colors = {"red": (0, 0, 255), "yellow": (0, 255, 255),
              "green": (0, 255, 0), "blue": (255, 0, 0)}
    if observations is not None and len(detections) != len(observations):
        raise ValueError("Each detection must have one corresponding observation.")
    for index, detection in enumerate(detections):
        color = colors.get(detection.color, (255, 255, 255))
        x = int(round(detection.center_x_px - detection.width_px / 2))
        y = int(round(detection.center_y_px - detection.height_px / 2))
        right = int(round(detection.center_x_px + detection.width_px / 2))
        bottom = int(round(detection.center_y_px + detection.height_px / 2))
        cv2.rectangle(display, (x, y), (right, bottom), color, 2)
        cv2.circle(display, (int(detection.center_x_px), int(detection.center_y_px)), 3, color, -1)
        label = f"{detection.color or 'ambiguous'} {detection.object_type} candidate"
        cv2.putText(display, label, (max(0, x), max(18, y - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)
        if observations is not None:
            observation = observations[index]
            if observation.valid:
                text = f"Robot: {observation.angle:+.1f} deg, {observation.distance:.2f} m approx"
            else:
                text = "No robot range: " + (observation.invalid_reason or "unavailable")
        elif detection.camera_angle_deg is not None:
            text = f"Camera angle: {detection.camera_angle_deg:+.1f} deg"
        else:
            text = "Position unavailable: configure camera calibration"
        cv2.putText(display, text[:90], (max(0, x), min(display.shape[0] - 7, bottom + 17)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    return display


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def record_sample(raw_frame, processed_frame, detections, observations, config,
                  *, frame_id, timestamp, metadata=None, geometry=None, directory=None):
    """Save raw/processed PNGs and JSON, including settings and calibration."""
    parent = Path(directory) if directory is not None else Path(__file__).resolve().parent / "vision_samples"
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    destination = parent / name
    destination.mkdir(parents=True, exist_ok=False)
    for filename, image in (("raw.png", raw_frame), ("processed.png", processed_frame)):
        if not cv2.imwrite(str(destination / filename), image):
            raise OSError(f"Could not save {destination / filename}")
    calibration = None
    if geometry is not None:
        calibration = {
            "camera_matrix": geometry.camera_matrix,
            "distortion_coefficients": geometry.distortion_coefficients,
            "image_size": geometry.image_size
        }
    payload = {
        "frame_id": frame_id, "timestamp": timestamp,
        "timestamp_kind": "host_before_fresh_capture_request",
        "image_channel_order": "BGR", "config": config,
        "calibration": calibration, "metadata": metadata or {},
        "detections": [asdict(item) for item in detections],
        "observations": [asdict(item) for item in observations or []],
        "note": "Shape labels and width-based ranges are prototype estimates."
    }
    with (destination / "sample.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=_json_value, allow_nan=False)
        file.write("\n")
    return destination


def run_preview():
    from camera import initialize_camera, capture_frame, stop_camera
    from color_detection import load_calibration_maps, process_colors

    camera = None
    try:
        config = load_project_config()
        maps = load_calibration_maps(config)
        geometry = load_camera_geometry(config) if maps is not None else None
        if geometry is None:
            print("No calibration selected: showing shape/color candidates only.")
        if any(config["sensor_offsets"][name] is None for name in ("camera_forward_m", "camera_left_m")):
            print("Camera offsets not measured: robot-relative positions will stay invalid.")
        camera = initialize_camera(config)
        print("Q/Escape: quit | M: masks | S: save raw image + settings + results")
        print("All shape labels are CANDIDATES. Validate on actual balls and buckets.")
        show_masks = False
        frame_id = 0
        last_time = monotonic()
        fps = 0.0

        while True:
            raw, timestamp, metadata = capture_frame(camera)
            frame_id += 1
            processed, masks, contours = process_colors(raw, config, maps)
            detections = detect_objects(contours, processed.shape, config, timestamp)
            observations = None
            if geometry is not None:
                detections = [estimate_camera_detection(item, geometry, config) for item in detections]
                observations = [estimate_observation(item, geometry, config) for item in detections]
            display = draw_detections(processed, detections, observations)
            now = monotonic()
            instant = 1 / max(now - last_time, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            last_time = now
            cv2.putText(display, f"{fps:.1f} FPS | request age {(now - timestamp) * 1000:.0f} ms",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Camera Vision Preview", display)
            if show_masks:
                for color, mask in masks.items():
                    cv2.imshow(f"Mask: {color}", mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                show_masks = not show_masks
                if not show_masks:
                    for color in masks:
                        cv2.destroyWindow(f"Mask: {color}")
            elif key == ord("s"):
                path = record_sample(raw, processed, detections, observations, config,
                                     frame_id=frame_id, timestamp=timestamp,
                                     metadata=metadata, geometry=geometry)
                print("Recorded:", path)
    finally:
        try:
            stop_camera(camera)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run_preview()
    except KeyboardInterrupt:
        print("Preview interrupted.")
    except Exception as error:
        print(f"Preview error: {error}")
