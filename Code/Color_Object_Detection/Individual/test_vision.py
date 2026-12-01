"""Script 17: repeatable software checks, with NO camera/LiDAR access.

Run this saved file in Thonny using Python 3.13, or python3.13 test_vision.py.
Requires scripts 1, 2, and 6-16 plus NumPy/OpenCV. Tests use synthetic images,
measurements and queues. They do NOT certify physical detection, timing,
obstacle coverage, collection, deposits, or ramp parking.
"""

import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np

import course_detection as course
import data_decision as decision
import sensor_matching as matching
import vision_communication as communication
import vision_main as runtime
from lidar_sensing import ScanBatch
from vision_config import load_config
from vision_geometry import CameraGeometry
from vision_types import LidarGroup, ObjectObservation


def _observed_target(angle=0.0, distance=1.0, timestamp=99.96, color="red"):
    return ObjectObservation("ball", color, angle=angle, distance=distance, valid=True,
                             position_source="camera", timestamp=timestamp)


class VisionChecks(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["camera"].update(width_px=640, height_px=480, calibration_file=None)
        self.config["sensor_offsets"].update(camera_forward_m=0.0, camera_left_m=0.0,
                                             lidar_forward_m=0.0, lidar_left_m=0.0,
                                             lidar_heading_offset_deg=0.0)
        self.config["colors"] = {"red": [{"lower": [0, 100, 60], "upper": [10, 255, 255]}],
                                 "green": [{"lower": [40, 80, 50], "upper": [85, 255, 255]}]}
        self.config["matching"] = {"enabled": True, "maximum_lidar_time_uncertainty_s": 0.02,
                                    "surface_to_target_offset_m": {"ball": 0.1, "bucket": None}}
        self.config["communication"].update(maximum_observation_age_s=0.25,
                                             maximum_sensor_time_difference_s=0.15)
        self.config["runtime"] = {"demo": False}
        self.config["classification"] = {}
        self.config["course"] = {}
        self.target = _observed_target()
        self.group = LidarGroup(0, 0.0, 0.9, 0.1, 5, True, timestamp=99.97)
        self.batch = ScanBatch(scan_id=1, timestamp=99.97, groups=[self.group],
                                raw_point_count=20, usable_point_count=20,
                                healthy=True, status="ready")
        matrix = np.array([[500., 0, 320.], [0, 500., 240.], [0, 0, 1.]])
        self.geometry = CameraGeometry(matrix, np.zeros(5), (640, 480), np.ones((480, 640), bool))
        self.model = {"validated": True, "image_size": (640, 480),
                       "homography": np.array([[0., -.01, 5.], [-.01, 0., 3.2], [0., 0., 1.]])}

    def resolve(self, observations=None, batch="default", **kwargs):
        return decision.resolve_detections(observations or [self.target],
            self.batch if batch == "default" else batch, self.config,
            frame_timestamp=99.96, capture_completed=99.97, now=100.0, **kwargs)

    def message(self, frame_id=1, timestamp=100.0, detections=None, **kwargs):
        return communication.build_observation(frame_id, timestamp,
            [_observed_target(timestamp=timestamp)] if detections is None else detections,
            camera_ok=True, lidar_ok=False, status="camera_only", now=100.0, **kwargs)

    def test_mounting_and_reference_correction(self):
        camera_xy, lidar_xy = matching.align_coordinates(self.target, self.group, self.config)
        np.testing.assert_allclose(camera_xy, lidar_xy, atol=1e-12)

    def test_missing_reference_offset_prevents_fusion(self):
        self.config["matching"]["surface_to_target_offset_m"]["ball"] = None
        results, info = self.resolve()
        self.assertEqual(results[0].position_source, "camera")
        self.assertFalse(info["fusion_used"])

    def test_unique_matching_fuses(self):
        results, info = self.resolve()
        self.assertTrue(info["fusion_used"])
        self.assertEqual(results[0].position_source, "camera_lidar")
        self.assertEqual(results[0].color, "red")
        self.assertAlmostEqual(results[0].distance, 1.0)

    def test_fused_timestamp_is_older_source(self):
        self.batch.timestamp = 99.95
        self.group.timestamp = self.batch.timestamp
        results, info = self.resolve()
        self.assertTrue(info["fusion_used"])
        self.assertEqual(results[0].timestamp, 99.95)

    def test_unmatched_object_keeps_camera(self):
        other = _observed_target(angle=50., color="green")
        results, info = self.resolve([self.target, other])
        self.assertEqual(info["match_count"], 1)
        self.assertEqual(results[1].position_source, "camera")

    def test_ambiguous_competition_does_not_reuse_group(self):
        results, info = self.resolve([self.target, replace(self.target, color="green")])
        self.assertEqual(info["match_count"], 0)
        self.assertTrue(all(item.position_source == "camera" for item in results))

    def test_duplicate_groups_are_ambiguous(self):
        self.batch.groups.append(replace(self.group, group_id=1))
        self.assertFalse(self.resolve()[1]["fusion_used"])

    def test_group_from_different_scan_not_fused(self):
        self.group.timestamp = 90.0
        self.assertFalse(self.resolve()[1]["fusion_used"])

    def test_angle_wrap(self):
        angular, _ = matching.compare_measurements((np.cos(np.deg2rad(179)), np.sin(np.deg2rad(179))),
                                                   (np.cos(np.deg2rad(-179)), np.sin(np.deg2rad(-179))))
        self.assertAlmostEqual(angular, 2.)

    def test_lidar_failure_falls_back(self):
        self.batch.healthy = False
        self.batch.status = "fault"
        results, info = self.resolve()
        self.assertTrue(results[0].valid)
        self.assertFalse(info["lidar_recent"])

    def test_no_lidar_falls_back(self):
        results, info = self.resolve(batch=None)
        self.assertEqual(results[0].position_source, "camera")
        self.assertFalse(info["fusion_used"])

    def test_stale_lidar_falls_back(self):
        self.batch.timestamp = 90.0
        self.assertFalse(self.resolve()[1]["lidar_recent"])

    def test_missing_timing_bound_falls_back(self):
        self.config["matching"]["maximum_lidar_time_uncertainty_s"] = None
        self.assertFalse(self.resolve()[1]["fusion_used"])

    def test_time_mismatch_falls_back(self):
        self.config["communication"]["maximum_sensor_time_difference_s"] = 0.005
        self.assertFalse(self.resolve()[1]["fusion_used"])

    def test_stale_camera_is_invalid(self):
        results, info = self.resolve([replace(self.target, timestamp=90.)])
        self.assertFalse(results[0].valid)
        self.assertIsNone(results[0].distance)

    def test_disabled_matching_keeps_camera(self):
        self.config["matching"]["enabled"] = False
        self.assertFalse(self.resolve()[1]["fusion_used"])

    def test_surface_obstacles_use_robot_offsets(self):
        self.config["sensor_offsets"]["lidar_left_m"] = 0.1
        objects = course.describe_obstacles(self.batch, self.config, now=100.)
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].object_type, "obstacle")
        self.assertGreater(objects[0].angle, 0)

    def test_missing_lidar_mounting_no_robot_obstacles(self):
        self.config["sensor_offsets"]["lidar_left_m"] = None
        self.assertEqual(course.describe_obstacles(self.batch, self.config, now=100.), [])

    def test_course_disabled_is_explicit(self):
        result = course.detect_course(np.zeros((480, 640, 3), np.uint8), self.config, timestamp=100.)
        self.assertEqual(result.observations, [])
        self.assertEqual(result.status["ramp"], "disabled_unconfigured")

    def test_ground_projection(self):
        result = course.project_ground_features([[320., 300.]], self.model)
        np.testing.assert_allclose(result, [[2., 0.]], atol=1e-12)

    def test_ground_projection_rejects_horizon(self):
        self.model["homography"][2] = [0, 0, 0]
        with self.assertRaises(ValueError):
            course.project_ground_features([[320., 300.]], self.model)

    def test_ground_projection_rejects_outside_image(self):
        with self.assertRaises(ValueError):
            course.project_ground_features([[-1., 300.]], self.model)

    def test_independent_ground_calibration(self):
        fit = np.array([[100, 200], [500, 200], [100, 400], [500, 400]], float)
        checks = np.array([[200, 250], [400, 350], [320, 300]], float)
        target = course.project_ground_features(fit, self.model)
        check_target = course.project_ground_features(checks, self.model)
        model = course.calculate_ground_homography(fit, target, checks, check_target, self.geometry)
        self.assertTrue(model["validated"])
        self.assertLess(model["maximum_check_error_m"], 1e-5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ground.npz"
            course.save_ground_model(model, path, self.config)
            self.config["course"]["ground_homography_file"] = str(path)
            loaded = course.load_ground_model(self.config, self.geometry)
            self.assertTrue(loaded["validated"])
            self.config["sensor_offsets"]["camera_left_m"] = .2
            with self.assertRaises(ValueError):
                course.load_ground_model(self.config, self.geometry)

    def test_ground_model_rejects_reused_check_position(self):
        fit = np.array([[100, 200], [500, 200], [100, 400], [500, 400]], float)
        checks = np.array([[100, 200], [400, 350], [320, 300]], float)
        with self.assertRaises(ValueError):
            course.calculate_ground_homography(fit, course.project_ground_features(fit, self.model),
                checks, course.project_ground_features(checks, self.model), self.geometry)

    def test_ramp_appearance_must_be_validated(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(image, (200, 200), (400, 350), (0, 255, 0), -1)
        self.config["course"]["ramp"] = {"enabled": True, "hsv_ranges": self.config["colors"]["green"]}
        result = course.detect_course(image, self.config, self.model, timestamp=100.)
        self.assertTrue(result.observations)
        self.assertFalse(result.observations[0].valid)

    def test_configured_ramp_ground_entrance(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(image, (200, 200), (400, 350), (0, 255, 0), -1)
        self.config["course"]["ramp"] = {"enabled": True, "appearance_validated": True,
            "entrance_is_bottom_edge": True, "hsv_ranges": self.config["colors"]["green"]}
        result = course.detect_course(image, self.config, self.model, timestamp=100.)
        self.assertTrue(result.observations[0].valid)
        self.assertAlmostEqual(result.features[0]["approach_heading_deg"], 0., places=4)

    def test_boundary_floor_segment(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(image, (80, 200), (100, 400), (0, 255, 0), -1)
        self.config["course"]["boundary"] = {"enabled": True, "appearance_validated": True,
                                                "hsv_ranges": self.config["colors"]["green"]}
        result = course.detect_course(image, self.config, self.model, timestamp=100.)
        self.assertTrue(result.observations[0].valid)
        self.assertEqual(result.observations[0].object_type, "boundary")

    def test_message_schema(self):
        self.assertTrue(communication.validate_observation(self.message()))

    def test_message_rejects_nonfinite_valid_position(self):
        with self.assertRaises(ValueError):
            self.message(detections=[replace(self.target, timestamp=100., distance=float("nan"))])

    def test_message_rejects_unknown_valid_target(self):
        with self.assertRaises(ValueError):
            self.message(detections=[replace(self.target, timestamp=100., object_type="unknown")])

    def test_stale_item_invalidated(self):
        message = self.message(detections=[replace(self.target, timestamp=90.)])
        self.assertFalse(message["detections"][0]["valid"])
        self.assertIsNone(message["detections"][0]["distance"])

    def test_empty_scene_differs_from_fault(self):
        healthy = self.message(detections=[])
        self.assertTrue(healthy["camera_ok"])
        self.assertEqual(healthy["detections"], [])
        fault = communication.build_observation(2, 100., [], camera_ok=False, lidar_ok=False,
                                               status="fault", now=100.)
        self.assertFalse(fault["camera_ok"])

    def test_bounded_queue_replaces_old_batch(self):
        queue = Queue(maxsize=1)
        self.assertTrue(communication.publish_objects(queue, self.message(1)))
        self.assertTrue(communication.publish_objects(queue, self.message(2)))
        self.assertEqual(queue.get_nowait()["frame_id"], 2)

    def test_queue_feeder_race_is_bounded(self):
        class FeederRace:
            def put_nowait(self, message): raise Full
            def get_nowait(self): raise Empty
        self.assertFalse(communication.publish_objects(FeederRace(), self.message()))

    def test_read_latest_drops_stale(self):
        queue = Queue()
        queue.put(self.message(1, 90., detections=[]))
        queue.put(self.message(2))
        self.assertEqual(communication.read_latest_observation(queue, now=100.)["frame_id"], 2)

    def test_no_new_message_returns_none(self):
        queue = Queue()
        queue.put(self.message(1))
        self.assertIsNone(communication.read_latest_observation(queue, now=100., after_frame_id=1))

    def test_freshness_checks_object_time(self):
        message = self.message()
        message["detections"][0]["timestamp"] = 90.
        self.assertFalse(communication.observation_is_fresh(message, .25, now=100.))

    def test_camera_pipeline_without_geometry(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(image, (200, 240), 40, (0, 0, 255), -1)
        now = monotonic()
        result = runtime.process_frame(image, 1, now, self.config, capture_completed=now,
                                        color_processor=runtime._demo_colors)
        self.assertEqual(result.message["status"], "positions_unavailable")
        self.assertTrue(result.message["detections"])
        self.assertFalse(any(item["valid"] for item in result.message["detections"]))

    def test_camera_pipeline_with_geometry(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(image, (200, 240), 40, (0, 0, 255), -1)
        now = monotonic()
        result = runtime.process_frame(image, 1, now, self.config, geometry=self.geometry,
                                        capture_completed=now, color_processor=runtime._demo_colors)
        self.assertTrue(result.message["detections"][0]["valid"])
        self.assertGreater(result.message["detections"][0]["angle"], 0)

    def test_detection_limit_reports_truncation(self):
        self.config["runtime"]["maximum_detections"] = 1
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(image, (200, 240), 40, (0, 0, 255), -1)
        cv2.circle(image, (400, 240), 40, (0, 0, 255), -1)
        now = monotonic()
        result = runtime.process_frame(image, 1, now, self.config, geometry=self.geometry,
                                        capture_completed=now, color_processor=runtime._demo_colors)
        self.assertEqual(len(result.message["detections"]), 1)
        self.assertTrue(result.message["diagnostics"]["truncated"])

    def test_demo_never_publishes_valid_targets(self):
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(image, (200, 240), 40, (0, 0, 255), -1)
        now = monotonic()
        result = runtime.process_frame(image, 1, now, self.config, geometry=self.geometry,
            capture_completed=now, color_processor=runtime._demo_colors, demo=True)
        self.assertEqual(result.message["status"], "demo_not_hardware")
        self.assertFalse(result.message["camera_ok"])
        self.assertFalse(any(item["valid"] for item in result.message["detections"]))

    def test_fault_has_no_previous_targets(self):
        queue = Queue(maxsize=1)
        with patch.object(runtime, "initialize_vision", side_effect=RuntimeError("camera unavailable")):
            with self.assertLogs("vision_main", level="ERROR"):
                runtime.run_vision(queue, Event(), self.config)
        message = queue.get_nowait()
        self.assertEqual(message["status"], "fault")
        self.assertEqual(message["detections"], [])

    def test_cleanup_attempts_both_sensors(self):
        calls = []
        class Worker:
            def stop(self):
                calls.append("lidar")
                raise RuntimeError("driver did not stop")
        with self.assertLogs("vision_main", level="ERROR"):
            errors = runtime.shutdown_vision({"lidar_worker": Worker(), "camera": object(),
                "stop_camera": lambda camera: calls.append("camera")})
        self.assertEqual(calls, ["lidar", "camera"])
        self.assertEqual(len(errors), 1)

    def test_spawned_demo_starts_and_stops(self):
        self.config["runtime"]["demo"] = True
        self.config["lidar"]["enabled"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(self.config), encoding="utf-8")
            completed = subprocess.run([sys.executable, str(Path(runtime.__file__)), "--demo", "--seconds", "2",
                                        "--settings", str(path)], capture_output=True, text=True, timeout=20)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("demo_not_hardware", completed.stdout)


if __name__ == "__main__":
    mp.freeze_support()
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Select the Python 3.13 interpreter before running these tests.")
    print("Synthetic software tests only; no hardware will be opened.")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VisionChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
