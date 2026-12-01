"""Script 14: configurable ramp/boundary candidates and LiDAR obstacles.

No ramp colors or boundary appearance were specified. The detectors therefore
start DISABLED, report that state, and never fabricate a ramp/parking result.
To enable a class, supply tested HSV ranges and set appearance_validated=true.
Ramp localization additionally requires entrance_is_bottom_edge=true only if
the tested visible lower contour edge really is the ramp's ground-level entrance.

Ground projection uses a separately validated homography from UNDISTORTED
pixels to robot (forward, left) meters. It applies only to points ON THE FLOOR:
ramp entrance and floor markings, NOT elevated ramp surface or bucket rims.
Camera motion relative to the chassis (height/pitch included), crop/resolution,
lens changes, or a different robot reference require a new ground calibration.
The robot must also be level on the calibrated floor: this ground model is not
valid while climbing or when the whole robot pitches/rolls relative to the floor.
This module does not verify climbing or full parking on the ramp.
"""

from dataclasses import dataclass, field
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from data_decision import validate_lidar
from sensor_alignment import transform_lidar_position
from vision_types import ObjectObservation


@dataclass
class CourseResult:
    observations: list = field(default_factory=list)
    features: list = field(default_factory=list)
    status: dict = field(default_factory=dict)


def _point_array(points, minimum):
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < minimum or not np.isfinite(array).all():
        raise ValueError(f"Expected at least {minimum} finite 2D points.")
    if np.linalg.matrix_rank(array - array.mean(axis=0)) < 2:
        raise ValueError("Ground calibration points must not be collinear.")
    return array


def project_ground_features(points_px, model, maximum_distance_m=8.0):
    """Project FLOOR pixels; reject horizon singularities and out-of-range results."""
    if model is None or not model.get("validated", False):
        raise ValueError("A validated ground homography is required.")
    if not isfinite(maximum_distance_m) or maximum_distance_m <= 0:
        raise ValueError("Maximum ground-projection distance must be positive.")
    points = np.asarray(points_px, dtype=float).reshape(-1, 2)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Ground pixels must be finite and nonempty.")
    width, height = model["image_size"]
    if ((points < 0).any() or (points[:, 0] >= width).any() or (points[:, 1] >= height).any()):
        raise ValueError("Ground pixel lies outside the calibrated image.")
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ model["homography"].T
    if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError("Ground point is too close to the projection horizon.")
    result = homogeneous[:, :2] / homogeneous[:, 2, None]
    ranges = np.linalg.norm(result, axis=1)
    if (not np.isfinite(result).all() or np.any(ranges <= 0) or np.any(ranges > maximum_distance_m)):
        raise ValueError("Ground position lies outside the configured working range.")
    return result


def calculate_ground_homography(fit_pixels, fit_robot_points, check_pixels,
                                 check_robot_points, geometry, maximum_error_m=0.05):
    """Fit >=4 points; verify >=3 NEW physical positions before marking validated."""
    pixels = _point_array(fit_pixels, 4)
    robot = _point_array(fit_robot_points, 4)
    checks_px = _point_array(check_pixels, 3)
    checks_robot = _point_array(check_robot_points, 3)
    if len(pixels) != len(robot) or len(checks_px) != len(checks_robot):
        raise ValueError("Each image point needs its corresponding measured floor point.")
    if any(np.linalg.norm(point - robot, axis=1).min() < 1e-6 for point in checks_robot):
        raise ValueError("Check positions must be different from fitting positions.")
    if not isfinite(maximum_error_m) or maximum_error_m <= 0:
        raise ValueError("Ground validation tolerance must be positive.")
    matrix, _ = cv2.findHomography(pixels, robot, method=0)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError("Could not fit a nonsingular ground homography.")
    model = {"homography": matrix, "image_size": geometry.image_size, "validated": True,
             "camera_matrix": geometry.camera_matrix, "distortion_coefficients": geometry.distortion_coefficients}
    errors = []
    for p, target in ((pixels, robot), (checks_px, checks_robot)):
        errors.extend(np.linalg.norm(project_ground_features(p, model) - target, axis=1).tolist())
    model["maximum_check_error_m"] = float(max(errors))
    if max(errors) > maximum_error_m:
        raise ValueError("Ground homography failed independent position-error checks.")
    return model


def save_ground_model(model, path, config):
    """Call after calculate_ground_homography; keep the camera fixed afterwards."""
    offsets = config["sensor_offsets"]
    measured = (offsets["camera_forward_m"], offsets["camera_left_m"])
    if any(value is None or not isfinite(value) for value in measured):
        raise ValueError("Measure camera mounting offsets before saving a ground model.")
    if not model.get("validated", False):
        raise ValueError("Ground model has not passed validation.")
    np.savez(path, homography=model["homography"], image_size=model["image_size"],
             camera_matrix=model["camera_matrix"], distortion_coefficients=model["distortion_coefficients"],
             camera_offsets=measured, validated=True,
             maximum_check_error_m=model["maximum_check_error_m"])


def load_ground_model(config, geometry):
    path = config.get("course", {}).get("ground_homography_file")
    if not path:
        return None
    if geometry is None:
        raise ValueError("Camera calibration is required for ground projection.")
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    with np.load(path, allow_pickle=False) as data:
        model = {key: data[key].copy() for key in data.files}
    model["validated"] = bool(model["validated"].item())
    model["image_size"] = tuple(int(value) for value in model["image_size"])
    matrix = model["homography"]
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix)) < 1e-15 or not model["validated"]):
        raise ValueError("Invalid or unvalidated ground homography.")
    if (model["image_size"] != geometry.image_size
            or not np.allclose(model["camera_matrix"], geometry.camera_matrix)
            or not np.allclose(model["distortion_coefficients"], geometry.distortion_coefficients)):
        raise ValueError("Ground model does not match the current camera calibration.")
    measured = (config["sensor_offsets"]["camera_forward_m"], config["sensor_offsets"]["camera_left_m"])
    if any(value is None for value in measured) or not np.allclose(model["camera_offsets"], measured):
        raise ValueError("Camera mounting differs from the ground calibration.")
    return model


def _contours(frame, profile):
    ranges = profile.get("hsv_ranges", [])
    if not ranges:
        raise ValueError("Course appearance requires measured hsv_ranges.")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for item in ranges:
        lower, upper = item["lower"], item["upper"]
        if (len(lower) != 3 or len(upper) != 3
                or any(not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo <= hi <= limit
                       for lo, hi, limit in zip(lower, upper, (179, 255, 255)))):
            raise ValueError("Invalid course HSV range.")
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum_area = float(profile.get("minimum_area_px", 500))
    if not isfinite(minimum_area) or minimum_area <= 0:
        raise ValueError("Course minimum contour area must be positive.")
    return [contour for contour in contours if cv2.contourArea(contour) >= minimum_area]


def detect_ramp(frame, profile):
    """Find a tested colored ramp candidate's lower straight entrance edge."""
    candidates = []
    for contour in _contours(frame, profile):
        x, y, width, height = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x + width >= frame.shape[1] - 1 or y + height >= frame.shape[0] - 1:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.025 * perimeter, True).reshape(-1, 2)
        if not 4 <= len(polygon) <= 6 or not cv2.isContourConvex(polygon):
            continue
        edges = [(a.astype(float), b.astype(float)) for a, b in zip(polygon, np.roll(polygon, -1, axis=0))
                 if abs(float(a[0] - b[0])) >= width * 0.35
                 and abs(float(a[1] - b[1])) <= width * 0.30]
        if edges:
            entrance = max(edges, key=lambda edge: (edge[0][1] + edge[1][1]) / 2)
            candidates.append({"object_type": "ramp", "endpoints_px": np.array(entrance)})
    return candidates


def detect_boundaries(frame, profile):
    """Find elongated colored FLOOR markings; not arbitrary invisible boundaries."""
    candidates = []
    ratio_limit = float(profile.get("minimum_elongation", 4.0))
    if not isfinite(ratio_limit) or ratio_limit <= 1:
        raise ValueError("Boundary elongation must exceed 1.")
    for contour in _contours(frame, profile):
        (x, y), (width, height), angle = cv2.minAreaRect(contour)
        if min(width, height) <= 0 or max(width, height) / min(width, height) < ratio_limit:
            continue
        box = cv2.boxPoints(((x, y), (width, height), angle))
        lengths = np.linalg.norm(np.roll(box, -1, axis=0) - box, axis=1)
        short = int(np.argmin(lengths))
        points = np.array([(box[short] + box[(short + 1) % 4]) / 2,
                           (box[(short + 2) % 4] + box[(short + 3) % 4]) / 2])
        if (points[:, 0] <= 1).any() or (points[:, 1] <= 1).any() or (points[:, 0] >= frame.shape[1] - 2).any() or (points[:, 1] >= frame.shape[0] - 2).any():
            continue
        candidates.append({"object_type": "boundary", "endpoints_px": points})
    return candidates


def estimate_ramp_approach(endpoints_robot):
    """Return entrance midpoint and heading normal to it, pointing away from robot."""
    first, second = np.asarray(endpoints_robot, dtype=float)
    midpoint = (first + second) / 2
    tangent = second - first
    if np.linalg.norm(tangent) <= 1e-6:
        raise ValueError("Ramp entrance edge is degenerate.")
    normal = np.array([-tangent[1], tangent[0]])
    if np.dot(normal, midpoint) < 0:
        normal *= -1
    return midpoint, degrees(atan2(normal[1], normal[0]))


def detect_course(frame, config, model=None, timestamp=None):
    timestamp = monotonic() if timestamp is None else timestamp
    result = CourseResult()
    course = config.get("course", {})
    for name, detector in (("ramp", detect_ramp), ("boundary", detect_boundaries)):
        profile = course.get(name, {})
        if not profile.get("enabled", False):
            result.status[name] = "disabled_unconfigured"
            continue
        ready = profile.get("appearance_validated", False) and model is not None
        if name == "ramp":
            ready = ready and profile.get("entrance_is_bottom_edge", False)
        result.status[name] = "ready" if ready else "candidates_only_unvalidated"
        try:
            candidates = detector(frame, profile)
        except (ValueError, KeyError, TypeError) as error:
            result.status[name] = "configuration_error: " + str(error)
            continue
        for candidate in candidates:
            observation = ObjectObservation(object_type=name, color=None, timestamp=timestamp,
                                            position_source="course_camera", valid=False,
                                            invalid_reason="Course appearance/ground projection has not been validated.")
            feature = {"object_type": name, "endpoints_px": candidate["endpoints_px"].tolist(), "valid": False}
            if ready:
                try:
                    points = project_ground_features(candidate["endpoints_px"], model,
                                                      course.get("maximum_ground_distance_m", 8.0))
                    if name == "ramp":
                        midpoint, heading = estimate_ramp_approach(points)
                        feature["approach_heading_deg"] = heading
                    else:
                        segment = points[1] - points[0]
                        length_squared = float(segment @ segment)
                        if length_squared <= 1e-12:
                            raise ValueError("Boundary segment is degenerate.")
                        fraction = float(np.clip(-(points[0] @ segment) / length_squared, 0, 1))
                        midpoint = points[0] + fraction * segment
                    observation.angle = degrees(atan2(midpoint[1], midpoint[0]))
                    observation.distance = hypot(*midpoint)
                    observation.valid = observation.distance > 0
                    observation.invalid_reason = None if observation.valid else "Zero-range ground feature."
                    feature.update(valid=observation.valid, endpoints_robot_m=points.tolist())
                except ValueError as error:
                    observation.invalid_reason = str(error)
            result.observations.append(observation)
            result.features.append(feature)
    return result


def describe_obstacles(batch, config, now=None):
    """Unclassified surfaces in the LiDAR scan plane, never proof of free space."""
    ready, _ = validate_lidar(batch, config, now)
    if not ready:
        return []
    observations = []
    for group in batch.groups:
        if not group.valid:
            continue
        try:
            forward, left = transform_lidar_position(group.angle_deg, group.distance_m, config)
        except (ValueError, TypeError):
            continue
        observations.append(ObjectObservation(
            object_type="obstacle", color=None, angle=degrees(atan2(left, forward)),
            distance=hypot(forward, left), valid=True, position_source="lidar",
            timestamp=group.timestamp
        ))
    return observations


if __name__ == "__main__":
    print("Course detection starts disabled. See Vision_Setup_12_17.md for configuration.")
    print("Ground calibration uses calculate_ground_homography() and independent floor points.")
    print("This module does not verify full ramp parking.")
