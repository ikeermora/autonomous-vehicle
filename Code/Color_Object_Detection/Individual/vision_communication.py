"""Script 15: bounded, versioned Vision-to-Brain messages.

Queue payloads are PLAIN DICTIONARIES, not image arrays or live driver objects.
The required frame_id/timestamp/detections fields match the report. Each object
has object_type/color/angle/distance/valid plus source, timing and reference info.
No motors, UART messages or mission decisions are handled here.

Queue operations are bounded and handle Empty/Full, not unreliable empty/qsize
checks. With multiprocessing's feeder, a full queue can briefly be unreadable;
in that case the new batch is dropped and the next cycle tries again.
Brain must enforce freshness AND inspect camera_ok/lidar_ok/capabilities.
"""

import json
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from math import isfinite
from queue import Empty, Full
from time import monotonic

SCHEMA_VERSION = 1
OBJECT_TYPES = {"ball", "bucket", "ramp", "boundary", "obstacle", "unknown"}
SOURCES = {"camera", "camera_lidar", "lidar", "course_camera"}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def build_observation(frame_id, timestamp, detections, *, camera_ok, lidar_ok,
                      status, capabilities=None, diagnostics=None, course_features=None,
                      maximum_age_s=0.25, now=None):
    now = monotonic() if now is None else now
    if not _number(maximum_age_s) or maximum_age_s <= 0:
        raise ValueError("Maximum observation age must be positive.")
    items = []
    for detection in detections:
        item = asdict(detection) if is_dataclass(detection) else deepcopy(detection)
        item.setdefault("timestamp", timestamp)
        item.setdefault("position_source", "camera")
        item.setdefault("object_id", None)
        item.setdefault("invalid_reason", None)
        if (not _number(item["timestamp"]) or item["timestamp"] > now + 0.01
                or now - item["timestamp"] > maximum_age_s):
            item.update(valid=False, angle=None, distance=None, invalid_reason="Measurement is stale or timestamp is invalid.")
            # Preserve invalid numeric timestamps as None so the message is still serializable.
            item["timestamp"] = None
        source = item["position_source"]
        item["distance_reference"] = {
            "camera": "approximate_target_center",
            "camera_lidar": "corrected_target_reference",
            "lidar": "visible_surface",
            "course_camera": "ground_feature"
        }.get(source, "unknown")
        items.append(item)
    message = {
        "schema_version": SCHEMA_VERSION, "frame_id": frame_id, "timestamp": timestamp,
        "detections": items, "camera_ok": camera_ok, "lidar_ok": lidar_ok,
        "status": status, "units": {"distance": "meters", "angle": "degrees", "positive_angle": "left"},
        "capabilities": deepcopy(capabilities or {}), "diagnostics": deepcopy(diagnostics or {}),
        "course_features": deepcopy(course_features or [])
    }
    validate_observation(message)
    return message


def validate_observation(message):
    if not isinstance(message, dict) or message.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported Vision message schema.")
    if type(message.get("frame_id")) is not int or message["frame_id"] < 0:
        raise ValueError("frame_id must be a nonnegative integer.")
    if not _number(message.get("timestamp")) or message["timestamp"] <= 0:
        raise ValueError("Batch timestamp must be positive monotonic seconds.")
    if not isinstance(message.get("detections"), list) or len(message["detections"]) > 1000:
        raise ValueError("detections must be a bounded list.")
    if type(message.get("camera_ok")) is not bool or type(message.get("lidar_ok")) is not bool:
        raise ValueError("Sensor health flags must be Booleans.")
    if not isinstance(message.get("status"), str) or not message["status"]:
        raise ValueError("A nonempty status is required.")
    if message.get("units") != {"distance": "meters", "angle": "degrees", "positive_angle": "left"}:
        raise ValueError("Unexpected coordinate conventions.")
    for item in message["detections"]:
        if not isinstance(item, dict) or item.get("object_type") not in OBJECT_TYPES:
            raise ValueError("Invalid object category.")
        if item.get("color") is not None and not isinstance(item["color"], str):
            raise ValueError("Color must be a string or None.")
        if type(item.get("valid")) is not bool or item.get("position_source") not in SOURCES:
            raise ValueError("Invalid measurement source or validity flag.")
        for name in ("angle", "distance"):
            if item.get(name) is not None and not _number(item[name]):
                raise ValueError("Position numbers must be finite or None.")
        stamp = item.get("timestamp")
        if stamp is not None and (not _number(stamp) or stamp <= 0):
            raise ValueError("Invalid object timestamp.")
        if item["valid"]:
            if (not _number(item.get("angle")) or not -180 <= item["angle"] <= 180
                    or not _number(item.get("distance")) or item["distance"] <= 0
                    or not _number(stamp) or stamp <= 0):
                raise ValueError("A valid object requires a finite angle, positive range and timestamp.")
            if item["object_type"] == "unknown":
                raise ValueError("Unknown objects cannot be published as valid mission targets.")
            if item["object_type"] in ("ball", "bucket") and not item.get("color"):
                raise ValueError("A valid ball/bucket requires a color.")
    if not isinstance(message.get("capabilities"), dict) or not isinstance(message.get("diagnostics"), dict):
        raise ValueError("Capabilities/diagnostics must be dictionaries.")
    # Enforces a simple, transferable schema and rejects nested NaN/Infinity.
    json.dumps(message, allow_nan=False)
    return True


def observation_is_fresh(message, maximum_age_s, now=None):
    now = monotonic() if now is None else now
    if not _number(maximum_age_s) or maximum_age_s <= 0:
        return False
    try:
        validate_observation(message)
    except (ValueError, TypeError, KeyError):
        return False
    if not 0 <= now - message["timestamp"] <= maximum_age_s:
        return False
    for item in message["detections"]:
        if item["valid"] and not 0 <= now - item["timestamp"] <= maximum_age_s:
            return False
    return True


def publish_objects(observation_queue, message):
    """Single-producer bounded latest-batch publication; returns success flag."""
    validate_observation(message)
    try:
        observation_queue.put_nowait(message)
        return True
    except Full:
        try:
            observation_queue.get_nowait()
        except Empty:
            return False
        try:
            observation_queue.put_nowait(message)
            return True
        except Full:
            return False


def read_latest_observation(observation_queue, maximum_age_s=0.25, *, now=None, after_frame_id=None):
    """Nonblocking Brain-side read. None means NO FRESH DATA, not an empty scene."""
    now = monotonic() if now is None else now
    latest = None
    for _ in range(256):
        try:
            message = observation_queue.get_nowait()
        except Empty:
            break
        if not observation_is_fresh(message, maximum_age_s, now):
            continue
        if after_frame_id is not None and message["frame_id"] <= after_frame_id:
            continue
        if latest is None or message["frame_id"] > latest["frame_id"]:
            latest = message
    return latest


if __name__ == "__main__":
    from queue import Queue
    now = monotonic()
    message = build_observation(1, now, [], camera_ok=True, lidar_ok=False, status="camera_only")
    queue = Queue(maxsize=1)
    publish_objects(queue, message)
    print(read_latest_observation(queue))
