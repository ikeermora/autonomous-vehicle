"""Script 8: camera estimates in meters/degrees, positive left.

Matches script 5's undistortion: same original camera matrix, same image size,
no crop or resize. Assumes the installed camera faces forward without yaw/pitch.
The apparent-width equation is an approximation, especially for spherical balls,
tapered buckets, occlusion, and off-axis views. Validate against measured targets.
valid=True means the geometry checks passed, not that classification is proven.

Running this file performs a synthetic numeric demonstration, without hardware.
"""

from dataclasses import dataclass, replace
from math import atan2, degrees, hypot, isfinite, radians, tan
from pathlib import Path

import cv2
import numpy as np

from vision_types import ObjectObservation


@dataclass(frozen=True)
class CameraGeometry:
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    image_size: tuple[int, int]
    valid_pixels: np.ndarray


def load_camera_geometry(config):
    """Read script 4's calibration; reject incompatible or corrupt data."""
    filename = config["camera"]["calibration_file"]
    if not filename:
        raise ValueError("Set camera.calibration_file after running camera_calibration.py.")
    path = Path(filename)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    with np.load(path, allow_pickle=False) as data:
        matrix = np.array(data["camera_matrix"], dtype=float)
        distortion = np.array(data["distortion_coefficients"], dtype=float)
        image_size = tuple(int(value) for value in data["image_size"])
    expected = (config["camera"]["width_px"], config["camera"]["height_px"])
    if image_size != expected:
        raise ValueError(f"Calibration size {image_size} != camera size {expected}.")
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], (0, 0, 1))
            or not np.isclose(matrix[0, 1], 0)):
        raise ValueError("Camera calibration matrix or distortion values are invalid.")
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, distortion, None, matrix, image_size, cv2.CV_32FC1
    )
    width, height = image_size
    valid = ((map_x >= 0) & (map_x < width - 1)
             & (map_y >= 0) & (map_y < height - 1))
    return CameraGeometry(matrix, distortion, image_size, valid)


def calculate_camera_angle(center_x_px, camera_matrix):
    """Horizontal object angle; center-left is positive."""
    if not isfinite(center_x_px):
        raise ValueError("Pixel center must be finite.")
    fx, cx = float(camera_matrix[0, 0]), float(camera_matrix[0, 2])
    if not isfinite(fx) or fx <= 0 or not isfinite(cx):
        raise ValueError("Invalid camera focal length or optical center.")
    return degrees(atan2(cx - center_x_px, fx))


def estimate_depth(object_type, width_px, config, camera_matrix):
    """Approximate forward depth = actual horizontal width * fx / pixels."""
    keys = {"ball": "ball_diameter_m", "bucket": "bucket_diameter_m"}
    if object_type not in keys:
        raise ValueError("Unknown object type: no physical width can be assigned.")
    width_m = float(config["objects"][keys[object_type]])
    fx = float(camera_matrix[0, 0])
    if not all(isfinite(value) and value > 0 for value in (width_m, width_px, fx)):
        raise ValueError("Object width, pixel width, and focal length must be positive.")
    return width_m * fx / width_px


def calculate_camera_position(depth_m, camera_angle_deg):
    """Return (forward, left) in the camera's horizontal reference frame."""
    if (not isfinite(depth_m) or depth_m <= 0 or not isfinite(camera_angle_deg)
            or abs(camera_angle_deg) >= 90):
        raise ValueError("Invalid forward depth or camera angle.")
    return depth_m, depth_m * tan(radians(camera_angle_deg))


def calculate_robot_position(camera_forward_m, camera_left_m, config):
    """Translate a forward-facing camera position to the robot reference."""
    offsets = config["sensor_offsets"]
    forward = offsets["camera_forward_m"]
    left = offsets["camera_left_m"]
    if forward is None or left is None:
        raise ValueError("Measure and set camera_forward_m and camera_left_m first.")
    if not all(isfinite(value) for value in (forward, left, camera_forward_m, camera_left_m)):
        raise ValueError("Camera mounting offsets and position must be finite.")
    return camera_forward_m + forward, camera_left_m + left


def calculate_robot_angle_distance(forward_m, left_m):
    if not all(isfinite(value) for value in (forward_m, left_m)):
        raise ValueError("Robot position must be finite.")
    distance = hypot(forward_m, left_m)
    if distance <= 0:
        raise ValueError("Target cannot be at the robot reference point.")
    return degrees(atan2(left_m, forward_m)), distance


def estimate_camera_detection(detection, geometry, config):
    """Return a copy with camera angle/depth filled in when possible."""
    angle = calculate_camera_angle(detection.center_x_px, geometry.camera_matrix)
    depth = None
    if detection.object_type in ("ball", "bucket") and not detection.touches_image_edge:
        depth = estimate_depth(detection.object_type, detection.width_px, config, geometry.camera_matrix)
    return replace(detection, camera_angle_deg=angle, camera_depth_m=depth)


def estimate_observation(detection, geometry, config):
    """Create a robot-relative observation, preserving explicit invalid reasons."""
    observation = ObjectObservation(
        object_type=detection.object_type, color=detection.color,
        timestamp=detection.timestamp, position_source="camera",
        # These IDs identify this frame's candidates; they are NOT persistent tracks.
        object_id=None
    )
    try:
        width, height = geometry.image_size
        values = (detection.center_x_px, detection.center_y_px,
                  detection.width_px, detection.height_px)
        if not all(isfinite(value) for value in values):
            raise ValueError("Detection coordinates must be finite.")
        if detection.width_px <= 0 or detection.height_px <= 0:
            raise ValueError("Detection dimensions must be positive.")
        x0 = int(np.floor(detection.center_x_px - detection.width_px / 2))
        y0 = int(np.floor(detection.center_y_px - detection.height_px / 2))
        x1 = int(np.ceil(detection.center_x_px + detection.width_px / 2))
        y1 = int(np.ceil(detection.center_y_px + detection.height_px / 2))
        if detection.touches_image_edge or x0 < 1 or y0 < 1 or x1 >= width - 1 or y1 >= height - 1:
            raise ValueError("Object is clipped or too close to an image edge.")
        if not geometry.valid_pixels[y0:y1 + 1, x0:x1 + 1].all():
            raise ValueError("Object overlaps an invalid undistortion border.")
        if detection.color is None:
            raise ValueError("Color classification is ambiguous.")
        estimated = estimate_camera_detection(detection, geometry, config)
        if estimated.camera_depth_m is None:
            raise ValueError("Object type is unknown; distance is unavailable.")
        camera_position = calculate_camera_position(estimated.camera_depth_m, estimated.camera_angle_deg)
        robot_position = calculate_robot_position(*camera_position, config)
        angle, distance = calculate_robot_angle_distance(*robot_position)
        return replace(observation, angle=angle, distance=distance, valid=True)
    except (ValueError, TypeError, OverflowError) as error:
        return replace(observation, invalid_reason=str(error))


def main():
    from tune_colors import load_project_config
    config = load_project_config()
    # Synthetic geometry: not your actual calibration or measured mounting position.
    matrix = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]])
    angle = calculate_camera_angle(270.0, matrix)
    depth = estimate_depth("ball", 50.0, config, matrix)
    print("Synthetic numeric example only:")
    print(f"Camera angle: {angle:.3f} degrees (positive left)")
    print(f"Forward depth: {depth:.3f} m")
    print("Camera (forward, left):", calculate_camera_position(depth, angle))
    print("Run script 4 and measure camera offsets before using real robot distances.")


if __name__ == "__main__":
    main()
