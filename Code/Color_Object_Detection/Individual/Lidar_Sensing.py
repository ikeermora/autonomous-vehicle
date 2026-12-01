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