"""Script 6: tune HSV ranges on the Pi desktop (Python 3.13).

Keep scripts 1-10 in one folder. Saves a FULL configuration to
vision_settings.json; scripts 7-10 load that file through load_project_config.
Your earlier scripts 1-5 are unchanged. For their standalone demonstrations,
use load_config(str(SETTINGS_FILE)) or copy tuned ranges into DEFAULT_CONFIG.

Controls in the preview window: N/P = next/previous color, R = next range,
S = save all settings, Q/Escape = quit. Red's two ranges are edited separately.
Use the same exposure/white-balance and lighting you will use during operation.
"""

import json
import os
import tempfile
from pathlib import Path

import cv2

from vision_config import load_config, validate_config

PROJECT_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = PROJECT_DIR / "vision_settings.json"
CONTROLS = "HSV controls"
SLIDERS = ("Low H", "Low S", "Low V", "High H", "High S", "High V")


def load_project_config(path=None):
    """Read saved full settings, or script 1's defaults on the first run."""
    selected = Path(path) if path is not None else SETTINGS_FILE
    if path is not None or selected.exists():
        return load_config(str(selected))
    return load_config()


def show_color_controls(color_range):
    """Create controls once; a color may contain multiple separate ranges."""
    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    values = color_range["lower"] + color_range["upper"]
    for name, value, limit in zip(SLIDERS, values, (179, 255, 255) * 2):
        cv2.createTrackbar(name, CONTROLS, int(value), limit, lambda value: None)


def set_color_controls(color_range):
    for name, value in zip(SLIDERS, color_range["lower"] + color_range["upper"]):
        cv2.setTrackbarPos(name, CONTROLS, int(value))


def read_color_controls():
    values = [cv2.getTrackbarPos(name, CONTROLS) for name in SLIDERS]
    lower, upper = values[:3], values[3:]
    if any(low > high for low, high in zip(lower, upper)):
        return None
    return {"lower": lower, "upper": upper}


def save_color_ranges(config, path=SETTINGS_FILE):
    """Validate and atomically save ALL settings, preserving other sections."""
    validate_config(config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(config, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def preview_masks():
    """Run the interactive tuner. Camera imports occur only for a live run."""
    from camera import initialize_camera, capture_frame, stop_camera
    from color_detection import (
        load_calibration_maps, preprocess_frame, convert_to_hsv,
        create_color_mask, clean_mask
    )

    camera = None
    dirty = False
    try:
        config = load_project_config()
        maps = load_calibration_maps(config)
        colors = list(config["colors"])
        color_index = range_index = 0
        show_color_controls(config["colors"][colors[0]][0])
        camera = initialize_camera(config)
        print("N/P: color | R: range | S: save | Q/Escape: quit")
        print("Existing settings:", SETTINGS_FILE)
        print("White pixels match the color. Use actual balls AND buckets.")
        if maps is None:
            print("No distortion correction; masks can still be tuned.")

        while True:
            color = colors[color_index]
            edited_range = read_color_controls()
            valid_sliders = edited_range is not None
            if valid_sliders:
                old = config["colors"][color][range_index]
                if old != edited_range:
                    config["colors"][color][range_index] = edited_range
                    dirty = True

            frame, _, _ = capture_frame(camera)
            frame = preprocess_frame(frame, maps)
            hsv = convert_to_hsv(frame)
            mask = create_color_mask(hsv, config["colors"][color])
            mask = clean_mask(mask, config["image_processing"]["morphology_kernel_size"])
            selected = cv2.bitwise_and(frame, frame, mask=mask)
            text = f"{color} range {range_index + 1}/{len(config['colors'][color])}"
            if not valid_sliders:
                text += " | FIX: lower must be <= upper"
            cv2.putText(selected, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 1)
            cv2.imshow("Color tuning", selected)
            cv2.imshow("Combined color mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if not valid_sliders:
                continue
            if key == ord("s"):
                print("Saved:", save_color_ranges(config))
                dirty = False
            elif key in (ord("n"), ord("p")):
                direction = 1 if key == ord("n") else -1
                color_index = (color_index + direction) % len(colors)
                range_index = 0
                set_color_controls(config["colors"][colors[color_index]][0])
            elif key == ord("r"):
                range_index = (range_index + 1) % len(config["colors"][color])
                set_color_controls(config["colors"][color][range_index])
    finally:
        try:
            stop_camera(camera)
        finally:
            cv2.destroyAllWindows()
            if dirty:
                print("Unsaved HSV changes were discarded. Press S before quitting to save.")


if __name__ == "__main__":
    try:
        preview_masks()
    except KeyboardInterrupt:
        print("Color tuning interrupted.")
    except Exception as error:
        print(f"Color tuning error: {error}")
