"""Script 16: headless Vision process + standalone console launcher.

Run in Thonny on Python 3.13, or: python3.13 vision_main.py
Explicit hardware-free demo: python3.13 vision_main.py --demo --seconds 3
Real mode needs scripts 1-15 together and Picamera2 on the Pi. Do not open a
second program on the same camera or LiDAR port while this runs.

Vision publishes schema-v1 dictionaries through Queue(maxsize=1). Brain should
be started by the SAME parent with this SAME queue, call read_latest_observation,
and handle missing/stale observations. This file does not implement Brain,
movement, UART, bay control, path planning, or ramp-parking verification.
"""

import argparse
import logging
import multiprocessing as mp
import sys
from dataclasses import dataclass
from math import isfinite
from time import monotonic

import cv2
import numpy as np

from course_detection import detect_course, describe_obstacles, load_ground_model
from data_decision import resolve_detections, unavailable_camera_observations, validate_lidar
from object_detection import detect_objects
from sensor_matching import matching_settings
from vision_communication import build_observation, publish_objects, read_latest_observation
from vision_geometry import load_camera_geometry, estimate_camera_detection, estimate_observation

LOGGER = logging.getLogger(__name__)


@dataclass
class FrameResult:
    message: dict
    processed_frame: np.ndarray
    camera_detections: list


def _demo_colors(frame, config, maps=None):
    """Explicit synthetic mode only. No camera module or Picamera2 is imported."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks, contours = {}, {}
    k = config["image_processing"]["morphology_kernel_size"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for color, ranges in config["colors"].items():
        mask = np.zeros(frame.shape[:2], np.uint8)
        for item in ranges:
            mask |= cv2.inRange(hsv, np.array(item["lower"], np.uint8), np.array(item["upper"], np.uint8))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        masks[color] = mask
        contours[color] = [c for c in found if cv2.contourArea(c) >= config["image_processing"]["minimum_contour_area_px"]]
    return frame.copy(), masks, contours


def validate_runtime_config(config):
    from vision_config import validate_config
    validate_config(config)
    matching_settings(config)
    runtime = config.get("runtime", {})
    for key, default in (("startup_timeout_s", 15.0), ("stream_timeout_s", 2.0), ("shutdown_timeout_s", 5.0)):
        value = runtime.get(key, default)
        if isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"runtime.{key} must be positive seconds.")
    limit = runtime.get("maximum_detections", 128)
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("runtime.maximum_detections must be an integer in [1, 500].")
    for key in ("demo",):
        if key in runtime and type(runtime[key]) is not bool:
            raise ValueError(f"runtime.{key} must be Boolean.")


def initialize_vision(config):
    validate_runtime_config(config)
    demo = config.get("runtime", {}).get("demo", False)
    resources = {"camera": None, "lidar_worker": None, "maps": None,
                 "geometry": None, "ground_model": None, "demo": demo,
                 "capture": None, "stop_camera": None, "processor": _demo_colors}
    if demo:
        return resources
    try:
        from camera import initialize_camera, capture_frame, stop_camera
        from color_detection import load_calibration_maps, process_colors
        resources["stop_camera"] = stop_camera
        resources["maps"] = load_calibration_maps(config)
        if resources["maps"] is not None:
            resources["geometry"] = load_camera_geometry(config)
        resources["ground_model"] = load_ground_model(config, resources["geometry"])
        resources["camera"] = initialize_camera(config)
        resources["capture"] = capture_frame
        resources["processor"] = process_colors
        if config["lidar"]["enabled"]:
            from lidar_sensing import LidarWorker
            resources["lidar_worker"] = LidarWorker(config)
            resources["lidar_worker"].start()
        return resources
    except BaseException:
        shutdown_vision(resources)
        raise


def process_frame(frame, frame_id, timestamp, config, *, geometry=None,
                  calibration_maps=None, ground_model=None, lidar_batch=None,
                  capture_completed=None, color_processor=None, demo=False):
    """Pure processing entry point; injectable color processor supports tests."""
    if color_processor is None:
        from color_detection import process_colors
        color_processor = process_colors
    if frame.shape[:2] != (config["camera"]["height_px"], config["camera"]["width_px"]):
        raise ValueError("Camera frame does not match configured resolution.")
    processed, _, contours = color_processor(frame, config, calibration_maps)
    detections = detect_objects(contours, processed.shape, config, timestamp)
    limit = config.get("runtime", {}).get("maximum_detections", 128)
    truncated = len(detections) > limit
    detections = detections[:limit]
    if geometry is None:
        camera_objects = unavailable_camera_observations(detections)
    else:
        detections = [estimate_camera_detection(item, geometry, config) for item in detections]
        camera_objects = [estimate_observation(item, geometry, config) for item in detections]
    now = monotonic()
    observations, matching = resolve_detections(camera_objects, lidar_batch, config, timestamp,
                                               capture_completed=capture_completed, now=now)
    resolved_camera_objects = list(observations)
    course = detect_course(processed, config, ground_model, timestamp)
    obstacles = describe_obstacles(lidar_batch, config, now)
    observations.extend(course.observations)
    observations.extend(obstacles)
    if len(observations) > limit:
        # Keep nearest valid obstacles first; bound the message while signaling truncation.
        obstacles = sorted(obstacles, key=lambda item: item.distance)
        other = resolved_camera_objects + course.observations
        observations = (obstacles + other)[:limit]
        truncated = True
    lidar_ok, lidar_reason = validate_lidar(lidar_batch, config, now)
    camera_offsets = [config["sensor_offsets"].get(key) for key in ("camera_forward_m", "camera_left_m")]
    lidar_offsets = [config["sensor_offsets"].get(key) for key in ("lidar_forward_m", "lidar_left_m", "lidar_heading_offset_deg")]
    capabilities = {
        "camera_positions": geometry is not None and all(v is not None and isfinite(v) for v in camera_offsets),
        "lidar_surface_positions": lidar_ok and all(v is not None and isfinite(v) for v in lidar_offsets),
        "fusion_used": matching["fusion_used"],
        "ramp_detection": course.status.get("ramp") == "ready",
        "boundary_detection": course.status.get("boundary") == "ready",
        "classification_validated": config.get("classification", {}).get("validated", False) is True,
        "ramp_parking_verification": False
    }
    status = "camera_lidar" if matching["fusion_used"] else "camera_only"
    if not capabilities["camera_positions"]:
        status = "positions_unavailable"
    if demo:
        status = "demo_not_hardware"
        capabilities = {key: False for key in capabilities}
        for item in observations:
            item.valid, item.angle, item.distance = False, None, None
            item.invalid_reason = "Synthetic demonstration; not a hardware observation."
        for feature in course.features:
            feature["valid"] = False
    message = build_observation(
        frame_id, timestamp, observations, camera_ok=not demo, lidar_ok=lidar_ok and not demo,
        status=status, capabilities=capabilities,
        diagnostics={"matching": matching, "lidar": lidar_reason, "course": course.status,
                     "truncated": truncated, "synthetic": demo},
        course_features=course.features, maximum_age_s=config["communication"]["maximum_observation_age_s"]
    )
    return FrameResult(message, processed, detections)


def shutdown_vision(resources):
    errors = []
    worker = resources.get("lidar_worker")
    if worker is not None:
        try:
            worker.stop()
        except Exception as error:
            errors.append(f"LiDAR shutdown: {error}")
    if resources.get("stop_camera") is not None:
        try:
            resources["stop_camera"](resources.get("camera"))
        except Exception as error:
            errors.append(f"Camera shutdown: {error}")
    for error in errors:
        LOGGER.error(error)
    return errors


def run_vision(observation_queue, stop_event, config):
    """Child-process entry point. Own all camera/driver objects in this process."""
    resources = None
    frame_id = 0
    try:
        resources = initialize_vision(config)
        while not stop_event.is_set():
            if resources["demo"]:
                timestamp = monotonic()
                frame = np.zeros((config["camera"]["height_px"], config["camera"]["width_px"], 3), np.uint8)
                h, w = frame.shape[:2]
                cv2.circle(frame, (w // 3, h // 2), max(8, min(w, h) // 10), (0, 0, 255), -1)
                completed = monotonic()
            else:
                frame, timestamp, _ = resources["capture"](resources["camera"])
                completed = monotonic()
            frame_id += 1
            worker = resources["lidar_worker"]
            batch = worker.get_latest_scan() if worker is not None else None
            result = process_frame(frame, frame_id, timestamp, config,
                                   geometry=resources["geometry"], calibration_maps=resources["maps"],
                                   ground_model=resources["ground_model"], lidar_batch=batch,
                                   capture_completed=completed, color_processor=resources["processor"],
                                   demo=resources["demo"])
            publish_objects(observation_queue, result.message)
            if resources["demo"]:
                stop_event.wait(0.05)
    except BaseException as error:
        # Fault batches contain NO historical targets and no healthy-camera flag.
        if not isinstance(error, KeyboardInterrupt):
            LOGGER.exception("Vision process fault")
        fault = build_observation(frame_id + 1, monotonic(), [], camera_ok=False,
                                  lidar_ok=False, status="fault", diagnostics={"error": str(error)})
        try:
            publish_objects(observation_queue, fault)
        except Exception:
            LOGGER.exception("Could not publish Vision fault")
    finally:
        if resources is not None:
            shutdown_vision(resources)
        # Parent may have stopped consuming; never hang waiting for the feeder.
        if hasattr(observation_queue, "cancel_join_thread"):
            observation_queue.cancel_join_thread()


def start_vision_process(config):
    validate_runtime_config(config)
    context = mp.get_context("spawn")
    queue = context.Queue(maxsize=1)
    stop = context.Event()
    process = context.Process(target=run_vision, args=(queue, stop, config), name="vision")
    process.start()
    return process, queue, stop


def stop_vision_process(process, queue, stop_event, timeout_s=5.0):
    stop_event.set()
    process.join(timeout_s)
    forced = process.is_alive()
    if forced:
        process.terminate()
        process.join(2.0)
    queue.close()
    queue.join_thread()
    if process.is_alive():
        raise RuntimeError("Vision process did not stop.")
    return forced


def main(argv=None):
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Select Python 3.13 in Thonny before running this launcher.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Explicit synthetic input; no hardware access")
    parser.add_argument("--seconds", type=float, default=None, help="Optional bounded run duration")
    parser.add_argument("--settings", default=None, help="Optional full settings JSON path")
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be positive.")
    from tune_colors import load_project_config
    config = load_project_config(args.settings)
    config.setdefault("runtime", {})["demo"] = args.demo
    process, queue, stop = start_vision_process(config)
    start = last_received = monotonic()
    received_any = False
    last_id = -1
    printed = 0.0
    runtime = config.get("runtime", {})
    try:
        print("Vision started. Ctrl+C stops. Messages are dictionaries for Brain.")
        while args.seconds is None or monotonic() - start < args.seconds:
            now = monotonic()
            message = read_latest_observation(queue, config["communication"]["maximum_observation_age_s"],
                                               now=now, after_frame_id=last_id)
            if message is not None:
                received_any = True
                last_received, last_id = now, message["frame_id"]
                if message["status"] == "fault":
                    raise RuntimeError(message["diagnostics"].get("error", "Vision fault"))
                if now - printed >= 0.5:
                    valid = sum(item["valid"] for item in message["detections"])
                    print(f"frame={last_id} status={message['status']} candidates={len(message['detections'])} valid={valid}")
                    printed = now
            if not process.is_alive():
                raise RuntimeError(f"Vision process exited (code {process.exitcode}).")
            timeout = runtime.get("stream_timeout_s", 2.0) if received_any else runtime.get("startup_timeout_s", 15.0)
            if now - last_received > timeout:
                raise RuntimeError("No fresh Vision messages before the configured timeout.")
            stop.wait(0.02)
    finally:
        if stop_vision_process(process, queue, stop, runtime.get("shutdown_timeout_s", 5.0)):
            print("Vision required forced shutdown; hardware cleanup could not be guaranteed.")


if __name__ == "__main__":
    mp.freeze_support()
    logging.basicConfig(level=logging.WARNING)
    try:
        main()
    except KeyboardInterrupt:
        print("Vision stopped.")
    except Exception as error:
        print(f"Vision error: {error}")
        raise SystemExit(1)
