"""Script 11: static sensor mounting alignment (Python 3.13 / Thonny).

Robot axes: forward and left, meters. Positive angles turn left.
Camera mounting is measured manually; camera yaw/pitch must remain zero.
LiDAR mounting is fitted from paired surface-point measurements, then checked
on NEW positions not used in the fit. This does not calibrate sensor timing.

IMPORTANT: each pair must describe the SAME physical point. Do not pair a
LiDAR near-surface return with a ball/bucket center. Use a small, clearly
identified stationary target intersecting the scan plane. Measure that actual
point's robot-relative forward/left position independently. Read LiDAR angles
from script 10 (already positive-left), NOT the raw clockwise driver output.
The script does not automatically select a LiDAR group or move the robot.

Run: 1 = real calibration, 2 = synthetic numeric demo, Q = cancel.
Real calibration saves sensor_alignment_result.json and updates the full
vision_settings.json used by scripts 6-10, without changing other settings.
"""

import json
from copy import deepcopy
from datetime import datetime, timezone
from math import atan2, cos, degrees, isfinite, radians, sin
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent


def _finite(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return value


def _points(samples):
    lidar_points, robot_points = [], []
    for sample in samples:
        angle = _finite(sample["lidar_angle_deg"], "LiDAR angle")
        distance = _finite(sample["lidar_distance_m"], "LiDAR distance")
        if not -180 <= angle <= 180 or distance <= 0:
            raise ValueError("Use positive-left angles in [-180, 180] and positive ranges.")
        lidar_points.append([distance * cos(radians(angle)), distance * sin(radians(angle))])
        robot_points.append([
            _finite(sample["robot_forward_m"], "Robot forward position"),
            _finite(sample["robot_left_m"], "Robot left position")
        ])
    return np.asarray(lidar_points, dtype=float).reshape(-1, 2), np.asarray(robot_points, dtype=float).reshape(-1, 2)


def _check_coverage(points, minimum_count):
    if len(points) < minimum_count:
        raise ValueError(f"At least {minimum_count} distinct target positions are required.")
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] < 0.25 or singular[1] < 0.05 or singular[1] / singular[0] < 0.05:
        raise ValueError("Spread targets across different angles AND distances; avoid repeated/collinear positions.")


def collect_alignment_samples(minimum_count, label):
    """Enter measurements manually; no fabricated positions or automatic matching."""
    print(f"\n{label}: collect at least {minimum_count} DIFFERENT target positions.")
    print("Enter: lidar_angle_deg, lidar_distance_m, robot_forward_m, robot_left_m")
    print("Left is positive; right is negative. All distances are meters.")
    print("Type DONE to finish or Q to cancel. Keep robot stationary throughout.")
    samples = []
    while True:
        line = input(f"{label} sample {len(samples) + 1}: ").strip()
        if line.lower() == "q":
            raise KeyboardInterrupt
        if line.lower() == "done":
            try:
                source, target = _points(samples)
                _check_coverage(source, minimum_count)
                _check_coverage(target, minimum_count)
                return samples
            except ValueError as error:
                print(error)
                continue
        try:
            values = [float(part.strip()) for part in line.split(",")]
            if len(values) != 4:
                raise ValueError("Exactly four comma-separated numbers are required.")
            sample = dict(zip(("lidar_angle_deg", "lidar_distance_m", "robot_forward_m", "robot_left_m"), values))
            _points([sample])
            samples.append(sample)
        except ValueError as error:
            print("Invalid sample:", error)


def calculate_alignment(samples):
    """Fit robot_position = R @ lidar_position + translation (no scale fitting)."""
    source, target = _points(samples)
    _check_coverage(source, 4)
    _check_coverage(target, 4)
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = target_center - rotation @ source_center
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("Alignment produced non-finite results.")
    return {
        "lidar_forward_m": float(translation[0]),
        "lidar_left_m": float(translation[1]),
        "lidar_heading_offset_deg": degrees(atan2(rotation[1, 0], rotation[0, 0]))
    }


def transform_lidar_position(angle_deg, distance_m, config):
    """Transform a script-10 sensor-relative surface position into robot axes."""
    angle_deg = _finite(angle_deg, "LiDAR angle")
    distance_m = _finite(distance_m, "LiDAR distance")
    if not -180 <= angle_deg <= 180 or distance_m <= 0:
        raise ValueError("Invalid normalized LiDAR angle or range.")
    offsets = config["sensor_offsets"]
    required = ("lidar_forward_m", "lidar_left_m", "lidar_heading_offset_deg")
    if any(offsets.get(name) is None for name in required):
        raise ValueError("LiDAR mounting offsets have not been calibrated.")
    forward, left, heading = (_finite(offsets[name], name) for name in required)
    angle = radians(angle_deg + heading)
    return forward + distance_m * cos(angle), left + distance_m * sin(angle)


def verify_alignment(samples, alignment, maximum_error_m=0.05):
    """Evaluate a fixed transform; never refit on the independent check samples."""
    limit = _finite(maximum_error_m, "Maximum position error")
    if limit <= 0:
        raise ValueError("Maximum position error must be positive.")
    source, target = _points(samples)
    _check_coverage(source, 3)
    _check_coverage(target, 3)
    config = {"sensor_offsets": alignment}
    predicted = np.array([transform_lidar_position(s["lidar_angle_deg"], s["lidar_distance_m"], config) for s in samples])
    errors = np.linalg.norm(predicted - target, axis=1)
    return {
        "passed": bool(np.all(errors <= limit)),
        "maximum_allowed_error_m": limit,
        "rms_error_m": float(np.sqrt(np.mean(errors ** 2))),
        "maximum_error_m": float(errors.max()),
        "per_sample_error_m": errors.tolist()
    }


def save_alignment(config, alignment, camera_offsets, fit_samples, check_samples,
                   maximum_error_m=0.05, settings_path=None, report_path=None):
    """Recheck independent samples and save explicit measured camera offsets."""
    from tune_colors import save_color_ranges, SETTINGS_FILE

    if not fit_samples or not check_samples:
        raise ValueError("Both fit and independent check samples are required.")
    fit_positions = {(s["robot_forward_m"], s["robot_left_m"]) for s in fit_samples}
    if any((s["robot_forward_m"], s["robot_left_m"]) in fit_positions for s in check_samples):
        raise ValueError("Check targets must be at NEW positions, separate from fit targets.")
    fit_result = verify_alignment(fit_samples, alignment, maximum_error_m)
    check_result = verify_alignment(check_samples, alignment, maximum_error_m)
    if not fit_result["passed"] or not check_result["passed"]:
        raise ValueError("Alignment failed the selected error tolerance; settings were not changed.")
    updated = deepcopy(config)
    for name in ("camera_forward_m", "camera_left_m"):
        if camera_offsets.get(name) is None:
            raise ValueError(f"Measure {name} before saving.")
        updated["sensor_offsets"][name] = _finite(camera_offsets[name], name)
    for name in ("lidar_forward_m", "lidar_left_m", "lidar_heading_offset_deg"):
        updated["sensor_offsets"][name] = _finite(alignment[name], name)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_convention": "meters; forward/left; positive-left degrees",
        "method": "2D rigid fit against independently measured surface points",
        "camera_mounting_method": "manual measurement; assumes zero yaw and pitch",
        "sensor_offsets": updated["sensor_offsets"],
        "fit": fit_result, "independent_check": check_result,
        "fit_samples": fit_samples, "check_samples": check_samples,
        "timing_calibrated": False
    }
    report_path = Path(report_path) if report_path is not None else PROJECT_DIR / "sensor_alignment_result.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Save diagnostic evidence first. Failure to save settings does not imply success.
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    destination = save_color_ranges(updated, settings_path if settings_path is not None else SETTINGS_FILE)
    return destination, report_path


def _prompt_number(label, default=None):
    while True:
        text = input(label + (f" [{default}]" if default is not None else "") + ": ").strip()
        if text.lower() == "q":
            raise KeyboardInterrupt
        try:
            return _finite(default if not text and default is not None else text, label)
        except (ValueError, TypeError):
            print("Enter a finite number, or Q to cancel.")


def synthetic_demo():
    """Does not open sensors, read project settings, or save files."""
    def sample(x, y):
        heading = radians(12.0)
        return {"lidar_angle_deg": degrees(atan2(y, x)), "lidar_distance_m": float(np.hypot(x, y)),
                "robot_forward_m": 0.12 + cos(heading) * x - sin(heading) * y,
                "robot_left_m": -0.08 + sin(heading) * x + cos(heading) * y}
    fit = [sample(x, y) for x, y in ((1, -.5), (1.5, .3), (2, -.2), (2.5, .7))]
    checks = [sample(x, y) for x, y in ((.8, .2), (1.7, -.7), (2.2, .5))]
    alignment = calculate_alignment(fit)
    print("SYNTHETIC EXAMPLE ONLY; these are NOT your robot offsets.")
    print(json.dumps(alignment, indent=2))
    print(json.dumps(verify_alignment(checks, alignment), indent=2))


def main():
    print("1: real mounting calibration | 2: synthetic demo | Q: cancel")
    choice = input("Choose: ").strip().lower()
    if choice == "2":
        synthetic_demo()
        return
    if choice != "1":
        print("Cancelled; no files changed.")
        return
    from tune_colors import load_project_config
    config = load_project_config()
    print("Use the SAME robot reference point as Brain and Movement.")
    print("Measure camera optical-center position: forward positive, left positive.")
    camera_offsets = {
        "camera_forward_m": _prompt_number("Camera forward offset (m)"),
        "camera_left_m": _prompt_number("Camera left offset (m); negative if right")
    }
    print("Use script 10's normalized sensor-relative readings of the SAME measured surface point.")
    print("Do not use a ball/bucket center against a near-surface LiDAR range.")
    fit = collect_alignment_samples(4, "FIT")
    alignment = calculate_alignment(fit)
    print("Estimated LiDAR mounting:", alignment)
    checks = collect_alignment_samples(3, "INDEPENDENT CHECK")
    limit = _prompt_number("Maximum acceptable point error (m); choose for your application", 0.05)
    result = verify_alignment(checks, alignment, limit)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        print("Independent check failed. Nothing saved; review target pairing and measurements.")
        return
    if input("Save these measured offsets into vision_settings.json? Type SAVE: ").strip() != "SAVE":
        print("Not saved.")
        return
    settings, report = save_alignment(config, alignment, camera_offsets, fit, checks, limit)
    print("Saved settings:", settings)
    print("Saved verification:", report)
    print("This is static mounting calibration only. Timing remains uncalibrated.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Alignment cancelled.")
    except Exception as error:
        print(f"Alignment error: {error}")
