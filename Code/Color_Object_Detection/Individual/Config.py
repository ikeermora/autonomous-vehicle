from dataclasses import dataclass, field, asdict
from time import monotonic


@dataclass
class CameraDetection:
    """An object detected in a camera image."""

    detection_id: int
    object_type: str
    color: str | None

    center_x_px: float
    center_y_px: float
    width_px: float
    height_px: float

    contour_area_px: float = 0.0
    circularity: float | None = None
    touches_image_edge: bool = False

    # Camera-relative estimates.
    # Forward depth is different from camera-to-object range.
    camera_angle_deg: float | None = None
    camera_depth_m: float | None = None

    timestamp: float = field(default_factory=monotonic)


@dataclass
class LidarGroup:
    """A group of neighboring LiDAR returns."""

    group_id: int

    # Relative to the LiDAR, before mounting-offset correction.
    # Angles must already be normalized to positive-left.
    angle_deg: float
    distance_m: float
    width_m: float

    point_count: int
    valid: bool = False

    # Each point contains: (angle_deg, distance_m).
    points: list[tuple[float, float]] = field(default_factory=list)

    timestamp: float = field(default_factory=monotonic)


@dataclass
class ObjectObservation:
    """A finalized object observation for Brain."""

    object_type: str
    color: str | None

    # Relative to the agreed robot reference point.
    # Distance: horizontal range in meters.
    # Angle: degrees, positive left and negative right.
    angle: float | None = None
    distance: float | None = None

    valid: bool = False

    # Suggested values: "camera", "camera_lidar", or "lidar".
    position_source: str = "camera"

    object_id: int | None = None
    invalid_reason: str | None = None

    timestamp: float = field(default_factory=monotonic)


@dataclass
class VisionObservation:
    """One observation batch published by Vision."""

    frame_id: int

    # Set this to the frame acquisition time in the running system.
    timestamp: float

    detections: list[ObjectObservation] = field(default_factory=list)

    camera_ok: bool = False
    lidar_ok: bool = False

    # Suggested values: "initializing", "ready",
    # "camera_only", or "fault".
    status: str = "initializing"


if __name__ == "__main__":
    # Demonstration values only. No sensors are accessed.
    sample_time = monotonic()

    camera_object = CameraDetection(
        detection_id=0,
        object_type="ball",
        color="red",
        center_x_px=250.0,
        center_y_px=300.0,
        width_px=80.0,
        height_px=79.0,
        contour_area_px=4900.0,
        circularity=0.90,
        timestamp=sample_time
    )

    final_object = ObjectObservation(
        object_type=camera_object.object_type,
        color=camera_object.color,
        angle=8.0,
        distance=1.5,
        valid=True,
        position_source="camera",
        object_id=0,
        timestamp=sample_time
    )

    observation = VisionObservation(
        frame_id=1,
        timestamp=sample_time,
        detections=[final_object],
        camera_ok=True,
        lidar_ok=False,
        status="camera_only"
    )

    print("Vision data structures created successfully.")
    print()
    print("Object type:", final_object.object_type)
    print("Color:", final_object.color)
    print("Angle:", final_object.angle, "degrees")
    print("Distance:", final_object.distance, "meters")
    print("Valid:", final_object.valid)
    print()
    print("Complete observation:")
    print(asdict(observation))