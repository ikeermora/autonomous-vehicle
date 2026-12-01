from pathlib import Path

import cv2
import numpy as np

from camera import initialize_camera, capture_frame, stop_camera
from vision_config import load_config


def load_calibration_maps(config):
    """Load calibration and prepare reusable image-correction maps."""

    filename = config["camera"]["calibration_file"]

    if filename is None:
        return None

    path = Path(filename)

    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    with np.load(path, allow_pickle=False) as calibration:
        matrix = calibration["camera_matrix"]
        distortion = calibration["distortion_coefficients"]
        image_size = tuple(
            int(value) for value in calibration["image_size"]
        )

    expected_size = (
        config["camera"]["width_px"],
        config["camera"]["height_px"]
    )

    if image_size != expected_size:
        raise ValueError(
            f"Calibration size {image_size} does not match "
            f"configured camera size {expected_size}."
        )

    # Keep the original camera matrix and image dimensions.
    # Later geometry calculations must use this same matrix.
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix,
        distortion,
        None,
        matrix,
        image_size,
        cv2.CV_32FC1
    )

    return map_x, map_y


def preprocess_frame(frame, calibration_maps=None):
    """Correct lens distortion when calibration is available."""

    if frame is None or frame.size == 0:
        raise ValueError("Cannot process an empty camera frame.")

    if calibration_maps is None:
        return frame.copy()

    map_x, map_y = calibration_maps

    if frame.shape[:2] != map_x.shape:
        raise ValueError("Frame size does not match calibration maps.")

    return cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )


def convert_to_hsv(frame):
    """Convert the camera's BGR image to HSV."""

    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def create_color_mask(hsv_frame, color_ranges):
    """Combine all configured HSV ranges for one color."""

    mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)

    for color_range in color_ranges:
        lower = np.array(color_range["lower"], dtype=np.uint8)
        upper = np.array(color_range["upper"], dtype=np.uint8)

        range_mask = cv2.inRange(hsv_frame, lower, upper)
        mask = cv2.bitwise_or(mask, range_mask)

    return mask


def clean_mask(mask, kernel_size):
    """Remove small noise and close small gaps."""

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    return cleaned


def find_contours(mask, minimum_area):
    """Return external contours above the configured area threshold."""

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= minimum_area
    ]


def process_colors(frame, config, calibration_maps=None):
    """Return the corrected image, masks, and contours by color."""

    processed_frame = preprocess_frame(frame, calibration_maps)
    hsv_frame = convert_to_hsv(processed_frame)

    settings = config["image_processing"]
    masks = {}
    contours_by_color = {}

    for color, ranges in config["colors"].items():
        mask = create_color_mask(hsv_frame, ranges)

        cleaned_mask = clean_mask(
            mask,
            settings["morphology_kernel_size"]
        )

        contours = find_contours(
            cleaned_mask,
            settings["minimum_contour_area_px"]
        )

        masks[color] = cleaned_mask
        contours_by_color[color] = contours

    return processed_frame, masks, contours_by_color


def main():
    camera = None

    display_colors = {
        "red": (0, 0, 255),
        "yellow": (0, 255, 255),
        "green": (0, 255, 0),
        "blue": (255, 0, 0)
    }

    try:
        config = load_config()
        calibration_maps = load_calibration_maps(config)

        if calibration_maps is None:
            print("Running without lens-distortion correction.")

        camera = initialize_camera(config)

        print("Color detection started.")
        print("Click a camera window and press Q or Escape to stop.")

        while True:
            frame, timestamp, metadata = capture_frame(camera)

            processed_frame, masks, contours_by_color = process_colors(
                frame,
                config,
                calibration_maps
            )

            display = processed_frame.copy()

            for color, contours in contours_by_color.items():
                drawing_color = display_colors.get(
                    color,
                    (255, 255, 255)
                )

                for contour in contours:
                    cv2.drawContours(
                        display,
                        [contour],
                        -1,
                        drawing_color,
                        2
                    )

                    x, y, width, height = cv2.boundingRect(contour)

                    cv2.putText(
                        display,
                        color,
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        drawing_color,
                        2
                    )

                cv2.imshow(f"{color} mask", masks[color])

            cv2.imshow("Color Detection", display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("Color detection interrupted.")

    except Exception as error:
        print("Color detection error:", error)

    finally:
        try:
            stop_camera(camera)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()