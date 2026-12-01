"""Script 13: per-object fallback, freshness, and explicit fusion readiness.

Script 10 stamps the time a scan arrives at the host. Fusion requires a measured
upper bound covering transport delay AND the span of a full scan. Camera time
is bracketed by script 3's pre-request stamp and capture completion, passed by
script 16. Unknown timing does not disable camera-only object observations.
"""

from dataclasses import replace
from math import isfinite
from time import monotonic

from sensor_matching import matching_settings, match_sensor_data
from vision_types import ObjectObservation


def use_camera_only(camera_observations):
    return [replace(item) for item in camera_observations]


def validate_lidar(batch, config, now=None):
    now = monotonic() if now is None else now
    if batch is None:
        return False, "No LiDAR scan available."
    if not batch.healthy or batch.status != "ready":
        return False, batch.reason or f"LiDAR status is {batch.status}."
    if (not isfinite(batch.timestamp) or batch.timestamp <= 0
            or batch.timestamp > now + 0.01
            or now - batch.timestamp > config["communication"]["maximum_observation_age_s"]):
        return False, "LiDAR scan is stale or has an invalid timestamp."
    if batch.coordinate_frame != "lidar_positive_left":
        return False, "Unexpected LiDAR coordinate convention."
    return True, "Recent host-received scan."


def _fusion_timing_ok(batch, frame_timestamp, capture_completed, config):
    settings = matching_settings(config)
    if batch.timestamp_kind != "host_receive":
        return False, "Unsupported LiDAR timestamp kind."
    uncertainty = settings["maximum_lidar_time_uncertainty_s"]
    if uncertainty is None:
        return False, "Measure LiDAR scan/transport timing uncertainty before fusion."
    if not all(isfinite(t) for t in (frame_timestamp, capture_completed)) or capture_completed < frame_timestamp:
        return False, "Invalid camera acquisition interval."
    scan_start, scan_end = batch.timestamp - uncertainty, batch.timestamp
    worst_difference = max(abs(frame_timestamp - scan_end), abs(capture_completed - scan_start))
    if worst_difference > config["communication"]["maximum_sensor_time_difference_s"]:
        return False, "Camera/LiDAR acquisition intervals exceed the synchronization tolerance."
    return True, "Acquisition intervals are within the configured uncertainty bound."


def _expire(observations, now, maximum_age):
    results = []
    for item in observations:
        if (not isfinite(item.timestamp) or item.timestamp > now + 0.01
                or now - item.timestamp > maximum_age):
            results.append(replace(item, angle=None, distance=None, valid=False,
                                   invalid_reason="Observation is stale or has an invalid timestamp."))
        else:
            results.append(item)
    return results


def resolve_detections(camera_observations, lidar_batch, config, frame_timestamp,
                       capture_completed=None, now=None):
    """Return (observations, diagnostics). Failed LiDAR never blocks camera use."""
    now = monotonic() if now is None else now
    capture_completed = frame_timestamp if capture_completed is None else capture_completed
    maximum_age = config["communication"]["maximum_observation_age_s"]
    camera_observations = _expire(use_camera_only(camera_observations), now, maximum_age)
    lidar_ok, reason = validate_lidar(lidar_batch, config, now)
    diagnostics = {"lidar_recent": lidar_ok, "fusion_used": False,
                   "match_count": 0, "matched_group_indices": [], "reason": reason}
    if not lidar_ok:
        return camera_observations, diagnostics
    settings = matching_settings(config)
    if not settings["enabled"]:
        diagnostics["reason"] = "Sensor fusion is disabled; keeping camera estimates."
        return camera_observations, diagnostics
    timing_ok, reason = _fusion_timing_ok(lidar_batch, frame_timestamp, capture_completed, config)
    if not timing_ok:
        diagnostics["reason"] = reason
        return camera_observations, diagnostics
    results, matches = match_sensor_data(camera_observations, lidar_batch.groups, config, lidar_batch.timestamp)
    diagnostics.update(fusion_used=bool(matches), match_count=len(matches),
                       matched_group_indices=[match.group_index for match in matches],
                       reason="Matched compatible objects; unmatched objects retain camera estimates." if matches
                       else "No unambiguous, reference-compatible matches; keeping camera estimates.")
    return _expire(results, now, maximum_age), diagnostics


def unavailable_camera_observations(detections):
    """Preserve classifications while explicitly withholding unavailable positions."""
    return [ObjectObservation(
        object_type=item.object_type, color=item.color, timestamp=item.timestamp,
        valid=False, invalid_reason="Camera calibration is not configured."
    ) for item in detections]


if __name__ == "__main__":
    print("Script 13 is a processing module. Run test_vision.py for fallback tests.")
