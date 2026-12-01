from pathlib import Path

import cv2
import numpy as np

from camera import initialize_camera, capture_frame, stop_camera
from vision_config import load_config


# Internal corners: columns, rows.
BOARD_SIZE = (9, 6)

# Example: 25 mm squares. Replace with your measured square size.
SQUARE_SIZE_M = 0.025

MINIMUM_IMAGES = 15

OUTPUT_FILE = (
    Path(__file__).resolve().parent / "camera_calibration.npz"
)


def collect_calibration_images(camera):
    """Collect checkerboard corner measurements from live images."""

    columns, rows = BOARD_SIZE

    board_points = np.zeros(
        (columns * rows, 3),
        dtype=np.float32
    )

    board_points[:, :2] = (
        np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
        * SQUARE_SIZE_M
    )

    object_points = []
    image_points = []
    image_size = None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    print("Click the camera window before pressing keys.")
    print("S: save detected checkerboard")
    print("C: calculate after collecting at least 15 images")
    print("Q: cancel")

    while True:
        frame, timestamp, metadata = capture_frame(camera)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current_size = (gray.shape[1], gray.shape[0])

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise RuntimeError("Camera resolution changed during capture.")

        found, corners = cv2.findChessboardCorners(
            gray,
            BOARD_SIZE,
            flags=(
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
        )

        display = frame.copy()

        if found:
            corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            cv2.drawChessboardCorners(
                display,
                BOARD_SIZE,
                corners,
                found
            )

        message = (
            f"Saved: {len(image_points)} | "
            f"Board: {'FOUND' if found else 'NOT FOUND'}"
        )

        cv2.putText(
            display,
            message,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if found else (0, 0, 255),
            2
        )

        cv2.imshow("Camera Calibration", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            if found:
                object_points.append(board_points.copy())
                image_points.append(corners.copy())

                print(f"Saved sample {len(image_points)}.")
                print("Move or tilt the board before the next sample.")
            else:
                print("Entire checkerboard must be detected first.")

        elif key == ord("c"):
            if len(image_points) >= MINIMUM_IMAGES:
                return object_points, image_points, image_size

            print(f"Collect at least {MINIMUM_IMAGES} samples.")

        elif key == ord("q"):
            raise KeyboardInterrupt


def calculate_calibration(object_points, image_points, image_size):
    """Calculate camera intrinsics and distortion coefficients."""

    rms_error, matrix, distortion, rotations, translations = (
        cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None
        )
    )

    if (
        not np.isfinite(rms_error)
        or not np.all(np.isfinite(matrix))
        or not np.all(np.isfinite(distortion))
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
    ):
        raise RuntimeError("Calibration produced invalid values.")

    return {
        "camera_matrix": matrix,
        "distortion_coefficients": distortion,
        "rotation_vectors": rotations,
        "translation_vectors": translations,
        "image_size": image_size,
        "rms_error_px": rms_error
    }


def check_calibration_error(result, object_points, image_points):
    """Calculate the RMS reprojection error for each saved image."""

    errors = []

    for index, points in enumerate(object_points):
        projected, _ = cv2.projectPoints(
            points,
            result["rotation_vectors"][index],
            result["translation_vectors"][index],
            result["camera_matrix"],
            result["distortion_coefficients"]
        )

        differences = (
            image_points[index].reshape(-1, 2)
            - projected.reshape(-1, 2)
        )

        error = np.sqrt(
            np.mean(np.sum(differences ** 2, axis=1))
        )

        errors.append(float(error))

    result["per_image_error_px"] = np.array(errors)

    print()
    print(f"Overall RMS error: {result['rms_error_px']:.3f} pixels")
    print(f"Worst image error: {max(errors):.3f} pixels")

    return errors


def save_calibration(result, path):
    """Save numerical calibration results for later scripts."""

    np.savez(
        path,
        camera_matrix=result["camera_matrix"],
        distortion_coefficients=result["distortion_coefficients"],
        image_size=np.array(result["image_size"]),
        rms_error_px=result["rms_error_px"],
        per_image_error_px=result["per_image_error_px"],
        board_size=np.array(BOARD_SIZE),
        square_size_m=SQUARE_SIZE_M
    )

    print()
    print("Calibration saved to:")
    print(path)

    matrix = result["camera_matrix"]

    print(f"Horizontal focal length: {matrix[0, 0]:.2f} pixels")
    print(f"Vertical focal length:   {matrix[1, 1]:.2f} pixels")
    print(f"Optical center X:        {matrix[0, 2]:.2f} pixels")
    print(f"Optical center Y:        {matrix[1, 2]:.2f} pixels")


def main():
    camera = None

    try:
        config = load_config()
        camera = initialize_camera(config)

        object_points, image_points, image_size = (
            collect_calibration_images(camera)
        )

        # Release the camera before performing calibration.
        active_camera = camera
        camera = None
        stop_camera(active_camera)
        cv2.destroyAllWindows()

        print("Calculating calibration...")

        result = calculate_calibration(
            object_points,
            image_points,
            image_size
        )

        check_calibration_error(
            result,
            object_points,
            image_points
        )

        save_calibration(result, OUTPUT_FILE)

    except KeyboardInterrupt:
        print("Calibration cancelled.")

    except Exception as error:
        print("Calibration error:", error)

    finally:
        try:
            stop_camera(camera)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()