"""Script 12: one-to-one camera/LiDAR association in robot coordinates.

Camera positions are approximate target centers. LiDAR groups are visible
surfaces. Fusion requires a MEASURED, validated surface_to_target_offset_m
for the relevant class, applied along the sensor ray before mounting alignment.
That scalar model is only suitable where tested; it is not an exact sphere fit.
Without it, the camera estimate is retained. Never silently use zero correction.
The matcher rejects ambiguous assignments and does not reuse a sensor group.
No hardware is opened by this module.
"""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, isfinite, radians, sin

from sensor_alignment import transform_lidar_position

DEFAULT_MATCHING = {
    "enabled": False,
    "maximum_angle_difference_deg": 8.0,
    "maximum_position_difference_m": 0.25,
    "maximum_visible_group_width_m": 0.60,
    "minimum_score_margin": 0.15,
    "maximum_lidar_time_uncertainty_s": None,
    "surface_to_target_offset_m": {"ball": None, "bucket": None}
}


@dataclass(frozen=True)
class MatchCandidate:
    camera_index: int
    group_index: int
    score: float
    angle_difference_deg: float
    position_difference_m: float
    robot_angle_deg: float
    robot_distance_m: float


def matching_settings(config):
    supplied = config.get("matching", {})
    settings = {**DEFAULT_MATCHING, **supplied}
    settings["surface_to_target_offset_m"] = {
        **DEFAULT_MATCHING["surface_to_target_offset_m"],
        **supplied.get("surface_to_target_offset_m", {})
    }
    if not isinstance(settings["enabled"], bool):
        raise ValueError("matching.enabled must be a Boolean.")
    for key in ("maximum_angle_difference_deg", "maximum_position_difference_m",
                "maximum_visible_group_width_m", "minimum_score_margin"):
        value = settings[key]
        if isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"matching.{key} must be finite and positive.")
    if settings["maximum_angle_difference_deg"] > 180:
        raise ValueError("Angle matching tolerance cannot exceed 180 degrees.")
    for value in settings["surface_to_target_offset_m"].values():
        if value is not None and (isinstance(value, bool) or not isfinite(value) or value < 0):
            raise ValueError("Surface-to-target offsets must be None or nonnegative meters.")
    uncertainty = settings["maximum_lidar_time_uncertainty_s"]
    if uncertainty is not None and (isinstance(uncertainty, bool) or not isfinite(uncertainty) or uncertainty < 0):
        raise ValueError("LiDAR timing uncertainty must be None or nonnegative seconds.")
    return settings


def align_coordinates(camera_observation, lidar_group, config):
    """Return camera and corrected LiDAR positions as (forward, left)."""
    if not camera_observation.valid or not lidar_group.valid:
        raise ValueError("Both measurements must be valid.")
    values = (camera_observation.angle, camera_observation.distance,
              lidar_group.angle_deg, lidar_group.distance_m, lidar_group.width_m)
    if any(value is None or not isfinite(value) for value in values):
        raise ValueError("Matching measurements must be finite.")
    if camera_observation.distance <= 0 or lidar_group.distance_m <= 0 or lidar_group.width_m <= 0:
        raise ValueError("Matching ranges/width must be positive.")
    settings = matching_settings(config)
    correction = settings["surface_to_target_offset_m"].get(camera_observation.object_type)
    if correction is None:
        raise ValueError("No validated surface-to-target reference correction for this class.")
    angle = radians(camera_observation.angle)
    camera_xy = (camera_observation.distance * cos(angle), camera_observation.distance * sin(angle))
    lidar_xy = transform_lidar_position(lidar_group.angle_deg, lidar_group.distance_m + correction, config)
    return camera_xy, lidar_xy


def compare_measurements(camera_xy, lidar_xy):
    camera_angle = degrees(atan2(camera_xy[1], camera_xy[0]))
    lidar_angle = degrees(atan2(lidar_xy[1], lidar_xy[0]))
    angular = abs((camera_angle - lidar_angle + 180) % 360 - 180)
    positional = hypot(camera_xy[0] - lidar_xy[0], camera_xy[1] - lidar_xy[1])
    return angular, positional


def check_tolerances(angle_difference, position_difference, config):
    settings = matching_settings(config)
    return (isfinite(angle_difference) and isfinite(position_difference)
            and 0 <= angle_difference <= settings["maximum_angle_difference_deg"]
            and 0 <= position_difference <= settings["maximum_position_difference_m"])


def select_matches(candidates, minimum_score_margin=0.15):
    """Accept only unique mutual best pairs with a clear score margin.

    A lower score is better. Alternatives are examined before assignment, so
    ambiguous competing objects are not arbitrarily assigned to the same group.
    This conservative algorithm may leave valid-but-ambiguous targets unmatched.
    """
    if not isfinite(minimum_score_margin) or minimum_score_margin <= 0:
        raise ValueError("Match score margin must be positive.")
    accepted = []
    used_objects, used_groups = set(), set()
    for candidate in sorted(candidates, key=lambda item: item.score):
        if not isfinite(candidate.score):
            continue
        object_options = sorted((c for c in candidates if c.camera_index == candidate.camera_index), key=lambda c: c.score)
        group_options = sorted((c for c in candidates if c.group_index == candidate.group_index), key=lambda c: c.score)
        if candidate is not object_options[0] or candidate is not group_options[0]:
            continue
        if any(len(options) > 1 and options[1].score - candidate.score < minimum_score_margin
               for options in (object_options, group_options)):
            continue
        if candidate.camera_index in used_objects or candidate.group_index in used_groups:
            continue
        accepted.append(candidate)
        used_objects.add(candidate.camera_index)
        used_groups.add(candidate.group_index)
    return accepted


def finalize_objects(camera_observations, matches, scan_timestamp):
    results = [replace(item) for item in camera_observations]
    for match in matches:
        original = results[match.camera_index]
        # Keep the OLDER source timestamp; new fusion must not rejuvenate data.
        results[match.camera_index] = replace(
            original, angle=match.robot_angle_deg, distance=match.robot_distance_m,
            timestamp=min(original.timestamp, scan_timestamp),
            position_source="camera_lidar", valid=True, invalid_reason=None
        )
    return results


def match_sensor_data(camera_observations, lidar_groups, config, scan_timestamp):
    settings = matching_settings(config)
    candidates = []
    if not settings["enabled"]:
        return [replace(item) for item in camera_observations], []
    for camera_index, observation in enumerate(camera_observations):
        if observation.object_type not in ("ball", "bucket") or not observation.valid:
            continue
        for group_index, group in enumerate(lidar_groups):
            if (not group.valid or not isfinite(group.width_m)
                    or group.width_m > settings["maximum_visible_group_width_m"]
                    or not isfinite(group.timestamp)
                    or abs(group.timestamp - scan_timestamp) > 1e-6):
                continue
            try:
                camera_xy, lidar_xy = align_coordinates(observation, group, config)
            except (ValueError, TypeError):
                continue
            angular, positional = compare_measurements(camera_xy, lidar_xy)
            if check_tolerances(angular, positional, config):
                score = (angular / settings["maximum_angle_difference_deg"]
                         + positional / settings["maximum_position_difference_m"])
                candidates.append(MatchCandidate(
                    camera_index, group_index, score, angular, positional,
                    degrees(atan2(lidar_xy[1], lidar_xy[0])), hypot(*lidar_xy)
                ))
    matches = select_matches(candidates, settings["minimum_score_margin"])
    return finalize_objects(camera_observations, matches, scan_timestamp), matches


if __name__ == "__main__":
    print("Script 12 is a processing module; run test_vision.py or vision_main.py.")
    print("Fusion defaults OFF until timing, mounting, and target-reference corrections are measured.")
