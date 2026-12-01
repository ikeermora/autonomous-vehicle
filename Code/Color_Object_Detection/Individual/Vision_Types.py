from time import monotonic, sleep

from picamera2 import Picamera2

from vision_config import load_config, validate_config


def initialize_camera(config):
    """Configure and start the Raspberry Pi camera."""

    validate_config(config)

    settings = config["camera"]
    camera = Picamera2()

    try:
        camera_configuration = camera.create_video_configuration(
            main={
                "size": (
                    settings["width_px"],
                    settings["height_px"]
                ),
                "format": "RGB888"
            },
            controls={
                "FrameRate": settings["frame_rate"]
            },
            buffer_count=4,
            queue=False
        )

        camera.configure(camera_configuration)
        camera.start()

        # Initial settling time for automatic exposure and white balance.
        sleep(2)

        return camera

    except Exception:
        camera.close()
        raise


def capture_frame(camera):
    """Capture an image and its associated metadata."""

    # Conservative timestamp taken before requesting a fresh frame.
    # This is not the exact sensor exposure timestamp.
    timestamp = monotonic()

    request = camera.capture_request(flush=True)

    try:
        frame = request.make_array("main")
        metadata = request.get_metadata()

    finally:
        # Return the capture buffer even if extraction fails.
        request.release()

    if frame is None or frame.size == 0:
        raise RuntimeError("The camera returned an empty image.")

    return frame, timestamp, metadata


def stop_camera(camera):
    """Stop capture and release the camera."""

    if camera is not None:
        try:
            camera.stop()
        finally:
            camera.close()


if __name__ == "__main__":
    camera = None

    try:
        config = load_config()
        camera = initialize_camera(config)

        print("Camera started successfully.")

        for frame_id in range(1, 6):
            frame, timestamp, metadata = capture_frame(camera)

            height, width = frame.shape[:2]

            print(
                f"Frame {frame_id}: "
                f"{width} x {height} pixels, "
                f"timestamp={timestamp:.3f} s"
            )

            print(
                "Exposure:",
                metadata.get("ExposureTime", "Unavailable"),
                "microseconds"
            )

        print("Successfully captured five frames.")

    except KeyboardInterrupt:
        print("Camera test interrupted.")

    except Exception as error:
        print("Camera error:", error)

    finally:
        stop_camera(camera)
        print("Camera resources released.")