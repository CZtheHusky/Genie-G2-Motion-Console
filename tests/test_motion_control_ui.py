import math
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from g2_motion_control_ui import controller as controller_module
from g2_motion_control_ui.config import MotionControlConfig, ArmSpec, JogMotionConfig
from g2_motion_control_ui.body_height import (
    BODY_HEIGHT_JOINT_NAMES,
    BodyHeightCurve,
    body_height_from_joints,
)
from g2_motion_control_ui.body_shift import BodyShiftPlanner
from g2_motion_control_ui.controller import (
    MotionControlService,
    BACKUP_FILENAME_PREFIX,
    BACKUP_FORMAT,
    BodyHeightCommand,
    BodyShiftCommand,
    ChassisJogCommand,
    ChassisBackendUnavailable,
    DIAGNOSTIC_HEAD_STATE_TOPIC,
    GRIPPER_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    GripperCommand,
    GDKDeltaEndEffectorPlannerRobotInterface,
    GDKMotionPlanRobotInterface,
    GDKStrictMotionPlanRobotInterface,
    JogCommand,
    JointJogCommand,
    JointPresetRestoreCommand,
    MotionControlError,
    MotionPlanError,
    MockMotionRobotInterface,
    WaistTurnCommand,
    apply_base_frame_jog,
    build_physical_estop_status,
    build_relative_move_dds_message,
    build_chassis_relative_target,
    build_chassis_twist_pulse,
    build_robot_diagnostics,
    battery_status_with_charge_estimate,
    opening_percent_to_gripper_rad,
    _battery_status_from_chassis_power_state,
    _matrix_to_rpy,
    _rpy_to_matrix,
    _volatile_best_effort_dds_qos,
)
from g2_motion_control_ui.joint_presets import (
    HEAD_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    JointPreset,
    JointPresetLibrary,
    LEFT_ARM_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    UPPER_BODY_JOINT_NAMES,
    WAIST_JOINT_NAMES,
)
from g2_motion_control_ui.preferences import JogPreferences, PreferencesStore
from g2_motion_control_ui.recording import VideoRecordingManager
from g2_motion_control_ui.video import frame_to_jpeg
from g2_common.geometry import Transform3D
from g2_common.vision import ImageFrame
from g2_motion_control_ui.cli import AUTH_TOKEN_ENV, _load_auth_token


class _ScriptedGripperRobot(MockMotionRobotInterface):
    def __init__(self, *, initial_position: float, samples: list[float | None]):
        super().__init__()
        self.joint_name = "idx31_gripper_l_inner_joint1"
        self.joint_positions[self.joint_name] = initial_position
        self.samples = list(samples)
        self.command_started = False

    def current_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        if self.command_started and self.joint_name in joint_names:
            if self.samples:
                sample = self.samples.pop(0)
                if sample is None:
                    return {}
                self.joint_positions[self.joint_name] = sample
        return super().current_joint_positions(joint_names)

    def move_gripper(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, object]:
        self.command_started = True
        return super().move_gripper(arm, joint_name, target_position_rad, motion)


class MotionControlUiTest(unittest.TestCase):
    def test_diagnostic_dds_qos_requests_volatile_best_effort(self):
        class FakeDds:
            class GDKQoSHistory:
                KEEP_LAST = "keep_last"

            class GDKQoSReliability:
                BEST_EFFORT = "best_effort"

            class GDKQoSDurability:
                VOLATILE = "volatile"

            @staticmethod
            def GDKQoS(**kwargs):
                return dict(kwargs)

        qos = _volatile_best_effort_dds_qos(FakeDds, depth=7)

        self.assertEqual(
            qos,
            {
                "history": "keep_last",
                "depth": 7,
                "reliability": "best_effort",
                "durability": "volatile",
            },
        )

    def test_diagnostic_dds_qos_falls_back_for_legacy_gdk(self):
        class LegacyDds:
            @staticmethod
            def GDKQoS(**kwargs):
                if kwargs:
                    raise TypeError("keyword QoS is not supported")
                return "legacy-default-qos"

        self.assertEqual(_volatile_best_effort_dds_qos(LegacyDds), "legacy-default-qos")

    def test_translation_is_in_base_frame(self):
        current = Transform3D.from_quat([0.0, 0.0, 0.0], [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
        target = apply_base_frame_jog(current, JogCommand("left", "dx", 10.0, "mm"))
        np.testing.assert_allclose(target.translation, [0.01, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(target.rotation, current.rotation, atol=1e-9)

    def test_rotation_jog_updates_display_rpy_components(self):
        current = Transform3D.from_quat([0.0, 0.0, 0.0], [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
        target = apply_base_frame_jog(current, JogCommand("left", "dr", 1.0, "deg"))
        np.testing.assert_allclose(np.degrees(_matrix_to_rpy(target.rotation)), [1.0, 0.0, 90.0], atol=1e-9)

        target = apply_base_frame_jog(current, JogCommand("left", "dp", 1.0, "deg"))
        np.testing.assert_allclose(np.degrees(_matrix_to_rpy(target.rotation)), [0.0, 1.0, 90.0], atol=1e-9)

        target = apply_base_frame_jog(current, JogCommand("left", "dyaw", 1.0, "deg"))
        np.testing.assert_allclose(np.degrees(_matrix_to_rpy(target.rotation)), [0.0, 0.0, 91.0], atol=1e-9)

    def test_rpy_matrix_round_trip_matches_display_formula(self):
        expected = np.radians([12.0, -20.0, 45.0])
        actual = _matrix_to_rpy(_rpy_to_matrix(float(expected[0]), float(expected[1]), float(expected[2])))
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_rotation_jog_rejects_pitch_singularity(self):
        current = Transform3D([0.0, 0.0, 0.0], _rpy_to_matrix(0.0, math.radians(89.5), 0.0))
        with self.assertRaisesRegex(ValueError, "RPY singularity"):
            apply_base_frame_jog(current, JogCommand("left", "dp", 1.0, "deg"))

    def test_dry_run_does_not_execute_motion(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)
        result = service.jog(JogCommand("left", "dz", 5.0, "mm", confirm_motion=True))
        self.assertFalse(result.executed)
        self.assertEqual(robot.commands, [])

    def test_motion_requires_server_enable_and_ui_confirm(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)
        dry = service.jog(JogCommand("left", "dz", 5.0, "mm", confirm_motion=False))
        self.assertFalse(dry.executed)
        self.assertEqual(robot.commands, [])
        real = service.jog(JogCommand("left", "dz", 5.0, "mm", confirm_motion=True))
        self.assertTrue(real.executed)
        self.assertEqual(len(robot.commands), 1)

    def test_preferences_are_persisted_and_reloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            store = PreferencesStore(path)
            saved = store.save(
                JogPreferences().with_updates(
                    active_arm="right",
                    linear_presets_mm=[2, 4, 8],
                    angular_presets_deg=[1, 3, 9],
                    body_height_presets_mm=[10, 30, 60],
                    body_shift_presets_mm=[10, 40, 70],
                    waist_turn_presets_deg=[5, 30, 90],
                    chassis_distance_presets_m=[0.02, 0.05, 0.1],
                    chassis_yaw_presets_deg=[5, 15, 30],
                    selected_linear_step_mm=4,
                    selected_angular_step_deg=3,
                    selected_body_height_step_mm=30,
                    selected_body_shift_step_mm=40,
                    selected_waist_turn_step_deg=30,
                    selected_chassis_distance_m=0.05,
                    selected_chassis_yaw_deg=15,
                    manual_joint_backend="legacy-planner",
                    eef_control_backend="strict-motion-plan",
                    chassis_wheel_align_delay_s=0.25,
                    body_shift_max_height_drift_m=0.12,
                )
            )
            loaded = PreferencesStore(path).load()
            self.assertEqual(loaded.active_arm, "right")
            self.assertEqual(loaded.linear_presets_mm, (2.0, 4.0, 8.0))
            self.assertEqual(loaded.angular_presets_deg, (1.0, 3.0, 9.0))
            self.assertEqual(loaded.body_height_presets_mm, (10.0, 30.0, 60.0))
            self.assertEqual(loaded.body_shift_presets_mm, (10.0, 40.0, 70.0))
            self.assertEqual(loaded.waist_turn_presets_deg, (5.0, 30.0, 90.0))
            self.assertEqual(loaded.chassis_distance_presets_m, (0.02, 0.05, 0.1))
            self.assertEqual(loaded.chassis_yaw_presets_deg, (5.0, 15.0, 30.0))
            self.assertEqual(loaded.selected_linear_step_mm, 4.0)
            self.assertEqual(loaded.selected_angular_step_deg, 3.0)
            self.assertEqual(loaded.selected_body_height_step_mm, 30.0)
            self.assertEqual(loaded.selected_body_shift_step_mm, 40.0)
            self.assertEqual(loaded.selected_waist_turn_step_deg, 30.0)
            self.assertEqual(loaded.selected_chassis_distance_m, 0.05)
            self.assertEqual(loaded.selected_chassis_yaw_deg, 15.0)
            self.assertEqual(loaded.manual_joint_backend, "legacy-planner")
            self.assertEqual(loaded.eef_control_backend, "strict-motion-plan")
            self.assertEqual(loaded.chassis_wheel_align_delay_s, 0.25)
            self.assertEqual(loaded.body_shift_max_height_drift_m, 0.12)
            self.assertIsNotNone(saved.updated_at)

    def test_legacy_preferences_default_selected_steps_to_first_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            path.write_text(
                """
{
  "active_arm": "right",
  "linear_presets_mm": [2, 4, 8],
  "angular_presets_deg": [1, 3, 9]
}
""".strip()
            )
            loaded = PreferencesStore(path).load()
            self.assertEqual(loaded.active_arm, "right")
            self.assertEqual(loaded.selected_linear_step_mm, 2.0)
            self.assertEqual(loaded.selected_angular_step_deg, 1.0)
            self.assertEqual(loaded.selected_body_height_step_mm, 10.0)
            self.assertEqual(loaded.selected_body_shift_step_mm, 10.0)
            self.assertEqual(loaded.selected_waist_turn_step_deg, 5.0)
            self.assertEqual(loaded.selected_chassis_distance_m, 0.02)
            self.assertEqual(loaded.selected_chassis_yaw_deg, 1.0)
            self.assertEqual(loaded.manual_joint_backend, "wireless-joint-position")
            self.assertEqual(loaded.eef_control_backend, "eef-delta")
            self.assertEqual(loaded.body_shift_max_height_drift_m, 0.08)

    def test_service_migrates_removed_unsafe_eef_backend_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            path.write_text('{"eef_control_backend": "unsafe-ee"}\n')

            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(),
                preferences_store=PreferencesStore(path),
            )

            self.assertEqual(service.preferences()["eef_control_backend"], "eef-delta")
            self.assertTrue(any("unsafe-ee" in warning for warning in service.status()["preference_warnings"]))
            self.assertEqual(json.loads(path.read_text())["eef_control_backend"], "eef-delta")

    def test_invalid_selected_steps_fall_back_when_loading_preferences(self):
        preferences = JogPreferences.from_dict(
            {
                "linear_presets_mm": [2, 4, 8],
                "angular_presets_deg": [1, 3, 9],
                "body_height_presets_mm": [10, 20],
                "body_shift_presets_mm": [10, 20],
                "waist_turn_presets_deg": [5, 15],
                "chassis_distance_presets_m": [0.02, 0.05],
                "chassis_yaw_presets_deg": [5, 15],
                "selected_linear_step_mm": 99,
                "selected_angular_step_deg": "bad",
                "selected_body_height_step_mm": 80,
                "selected_body_shift_step_mm": 80,
                "selected_waist_turn_step_deg": 80,
                "selected_chassis_distance_m": 0.9,
                "selected_chassis_yaw_deg": 90,
            }
        )
        self.assertEqual(preferences.selected_linear_step_mm, 2.0)
        self.assertEqual(preferences.selected_angular_step_deg, 1.0)
        self.assertEqual(preferences.selected_body_height_step_mm, 10.0)
        self.assertEqual(preferences.selected_body_shift_step_mm, 10.0)
        self.assertEqual(preferences.selected_waist_turn_step_deg, 5.0)
        self.assertEqual(preferences.selected_chassis_distance_m, 0.02)
        self.assertEqual(preferences.selected_chassis_yaw_deg, 5.0)

    def test_legacy_chassis_yaw_rad_preferences_load_as_degrees(self):
        preferences = JogPreferences.from_dict(
            {
                "chassis_yaw_presets_rad": [math.radians(5), math.radians(15), math.radians(30)],
                "selected_chassis_yaw_rad": math.radians(15),
            },
            strict=True,
        )

        self.assertEqual(preferences.chassis_yaw_presets_deg, (5.0, 15.0, 30.0))
        self.assertEqual(preferences.selected_chassis_yaw_deg, 15.0)

    def test_chassis_yaw_preferences_round_to_integer_degrees(self):
        preferences = JogPreferences.from_dict(
            {
                "chassis_yaw_presets_deg": [4.999999999, 14.999999999, 30.2, 30.4],
                "selected_chassis_yaw_deg": 14.999999999,
            },
            strict=True,
        )

        self.assertEqual(preferences.chassis_yaw_presets_deg, (5.0, 15.0, 30.0))
        self.assertEqual(preferences.selected_chassis_yaw_deg, 15.0)

    def test_selected_steps_must_match_options_on_update(self):
        with self.assertRaises(ValueError):
            JogPreferences().with_updates(selected_linear_step_mm=99)

    def test_service_rejects_step_preferences_above_motion_limits(self):
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig())
        with self.assertRaises(ValueError):
            service.update_preferences(angular_presets_deg=[16])
        with self.assertRaises(ValueError):
            service.update_preferences(chassis_distance_presets_m=[1.1])
        with self.assertRaises(ValueError):
            service.update_preferences(chassis_yaw_presets_deg=[46])
        with self.assertRaises(ValueError):
            service.update_preferences(body_height_presets_mm=[101])
        with self.assertRaises(ValueError):
            service.update_preferences(body_shift_presets_mm=[101])
        with self.assertRaises(ValueError):
            service.update_preferences(waist_turn_presets_deg=[91])
        with self.assertRaises(ValueError):
            service.update_preferences(chassis_wheel_align_delay_s=2.1)
        with self.assertRaises(ValueError):
            service.update_preferences(body_shift_max_height_drift_m=-0.1)
        with self.assertRaises(ValueError):
            service.update_preferences(body_shift_max_height_drift_m=1.1)

    def test_service_reads_robot_sn_from_identity_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = Path(tmp) / "robot_identity.yaml"
            identity.write_text(
                """
type: mobile_manipulator
SN: ROBOT0001
customer: lab
""".strip()
            )

            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(robot_identity_path=str(identity)),
            )

        status = service.status()
        self.assertEqual(status["robot_sn"], "ROBOT0001")
        self.assertEqual(status["robot_identity_source"], str(identity))

    def test_status_exposes_two_battery_soc_values_and_charging_estimate(self):
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig())

        status = service.status()

        self.assertTrue(status["battery_status"]["available"])
        self.assertEqual(status["battery_status"]["count"], 2)
        self.assertEqual([item["soc_percent"] for item in status["battery_status"]["batteries"]], [88.0, 76.0])
        self.assertEqual([item["charging_state"] for item in status["battery_status"]["batteries"]], ["charging", "charging"])
        self.assertEqual([item["is_charging"] for item in status["battery_status"]["batteries"]], [True, True])
        self.assertTrue(status["battery_status"]["is_charging"])
        self.assertAlmostEqual(status["battery_status"]["charge_power_w"], 42.0 * 2.1 + 41.6 * 2.0)
        self.assertEqual(status["battery_status"]["charge_power_source"], "battery_states")
        self.assertAlmostEqual(
            status["battery_status"]["estimated_full_time_h"],
            (825.6 * 0.12 + 825.6 * 0.24) / (42.0 * 2.1 + 41.6 * 2.0),
        )
        self.assertIsNone(status["battery_status"]["discharge_power_w"])
        self.assertIsNone(status["battery_status"]["estimated_runtime_h"])

    def test_robot_diagnostics_reports_joint_chassis_power_and_pnc_faults(self):
        diagnostics = build_robot_diagnostics(
            whole_body_status={
                "left_arm_error": 3,
                "right_arm_error": 0,
                "left_end_error": 0,
                "right_end_error": 0,
                "waist_error": 0,
                "lift_error": 0,
                "neck_error": 0,
                "chassis_error": 0,
                "left_arm_estop": False,
                "right_arm_estop": False,
            },
            upper_body_joint_states={
                "states": [
                    {"name": "idx21_arm_l_joint1", "position": 0.1, "motor_position": 0.1, "error_code": 42},
                    {"name": "idx22_arm_l_joint2", "position": 0.2, "motor_position": 0.2, "error_code": 0},
                    {"name": "idx11_head_joint1", "position": 0.3, "motor_position": 0.3, "error_code": 0},
                ]
            },
            chassis_joint_state={
                "name": ["idx111_chassis_lwheel_front_joint1", "idx121_chassis_lwheel_rear_joint1"],
                "position": [1.0, 2.0],
                "error_code": [0, 7],
                "mode": [0, 0],
            },
            chassis_power_state={
                "emergency_stop_pedal_state": 1,
                "emergency_stop_pedal_fault_state": 1,
                "chassis_left_traction_motor_power_state": 1,
                "power_48v_bus_power_on_fault_state": 1,
                "chassis_power_board_fault_state": 0,
                "battery_states": [
                    {
                        "battery_bms_soc": 55.0,
                        "battery_bms_output_voltage": 48.0,
                        "battery_bms_other_fault_state": 9,
                    }
                ],
            },
            pnc_task_state={"id": 12, "state": 8, "type": 4, "message": "blocked"},
        )

        self.assertEqual(diagnostics["summary"]["severity"], "error")
        messages = [issue["message"] for issue in diagnostics["issues"]]
        self.assertTrue(any("left_arm_error" in message for message in messages))
        self.assertTrue(any("idx21_arm_l_joint1 error_code=42" in message for message in messages))
        self.assertTrue(any("idx121_chassis_lwheel_rear_joint1 error_code=7" in message for message in messages))
        self.assertFalse(any("急停踏板" in message for message in messages))
        self.assertTrue(any("48V" in message for message in messages))
        self.assertTrue(any("电池 1" in message for message in messages))
        self.assertTrue(any("PNC task failed" in message for message in messages))
        self.assertEqual(diagnostics["chassis_power"]["power_states"]["chassis_left_traction_motor_power_state"], 1)
        self.assertNotIn("emergency_stop_pedal_state", diagnostics["chassis_power"])
        self.assertNotIn("emergency_stop_pedal_fault_state", diagnostics["chassis_power"]["fault_values"])
        self.assertFalse(any(issue["code"] == "chassis_left_traction_motor_power_state" for issue in diagnostics["issues"]))
        self.assertEqual(diagnostics["pnc_task"]["state"]["state_label"], "FAIL")
        upper_joints = {joint["name"]: joint for joint in diagnostics["upper_body_joints"]["joints"]}
        upper_joint = upper_joints["idx21_arm_l_joint1"]
        self.assertEqual(upper_joint["joint_group"], "左臂")
        self.assertAlmostEqual(upper_joint["position_deg"], math.degrees(0.1))
        self.assertNotIn("motor_position", upper_joint)
        self.assertAlmostEqual(upper_joint["lower_limit_deg"], math.degrees(JOINT_LIMITS_RAD["idx21_arm_l_joint1"][0]))
        self.assertAlmostEqual(upper_joint["upper_limit_deg"], math.degrees(JOINT_LIMITS_RAD["idx21_arm_l_joint1"][1]))
        head_joint = upper_joints["idx11_head_joint1"]
        self.assertEqual(head_joint["joint_group"], "头部")
        self.assertAlmostEqual(head_joint["position_deg"], math.degrees(0.3))
        chassis_joint = diagnostics["chassis_joints"]["joints"][1]
        self.assertNotIn("lower_limit_deg", chassis_joint)
        self.assertNotIn("upper_limit_deg", chassis_joint)

    def test_status_exposes_robot_diagnostics(self):
        robot = MockMotionRobotInterface()
        robot.joint_error_codes["idx21_arm_l_joint1"] = 5
        robot.chassis_joint_states["idx111_chassis_lwheel_front_joint1"]["error_code"] = 6
        robot.chassis_power_state["emergency_stop_pedal_fault_state"] = 1
        robot.chassis_power_state["power_48v_bus_power_on_fault_state"] = 1
        service = MotionControlService(robot, MotionControlConfig())

        diagnostics = service.status()["diagnostics"]

        self.assertEqual(diagnostics["summary"]["severity"], "error")
        self.assertEqual(diagnostics["upper_body_joints"]["error_count"], 1)
        self.assertEqual(diagnostics["chassis_joints"]["error_count"], 1)
        self.assertFalse(any(issue["code"] == "emergency_stop_pedal_fault_state" for issue in diagnostics["issues"]))
        self.assertTrue(any(issue["code"] == "power_48v_bus_power_on_fault_state" for issue in diagnostics["issues"]))

    def test_physical_estop_status_uses_button_fields(self):
        ok = build_physical_estop_status(
            chest_power_state={"emergency_stop_button_req": 0, "emergency_stop_button_fault_state": 0},
            power_mode_state={"power_state": 2, "charge_state": 1},
        )
        self.assertEqual(ok["state"], "ok")
        self.assertEqual(ok["label"], "急停正常")
        self.assertFalse(ok["evidence"]["power_mode"]["is_robot_estop"])

        robot_estop = build_physical_estop_status(
            chest_power_state={"emergency_stop_button_req": 0, "emergency_stop_button_fault_state": 1},
            power_mode_state={"power_state": 5, "charge_state": 1},
        )
        self.assertEqual(robot_estop["state"], "triggered")
        self.assertEqual(robot_estop["label"], "急停已触发")
        self.assertTrue(robot_estop["triggered"])
        self.assertTrue(robot_estop["fault"])
        self.assertEqual(robot_estop["power_state_label"], "急停")

        triggered = build_physical_estop_status(
            chest_power_state={"emergency_stop_button_req": 1, "emergency_stop_button_fault_state": 1}
        )
        self.assertEqual(triggered["state"], "triggered")
        self.assertEqual(triggered["label"], "急停已触发")
        self.assertTrue(triggered["fault"])

        fault = build_physical_estop_status(
            chest_power_state={"emergency_stop_button_req": 0, "emergency_stop_button_fault_state": 1},
            power_mode_state={"power_state": 2, "charge_state": 2},
        )
        self.assertEqual(fault["state"], "ok")
        self.assertEqual(fault["label"], "急停正常")
        self.assertFalse(fault["triggered"])
        self.assertTrue(fault["fault"])

        unknown = build_physical_estop_status(errors={"/hal/chest_power_state": "no sample received yet"})
        self.assertEqual(unknown["state"], "unknown")
        self.assertFalse(unknown["available"])
        self.assertIn("/hal/chest_power_state", unknown["errors"])

    def test_physical_estop_diagnostics_include_status_code_meanings(self):
        diagnostics = build_robot_diagnostics(
            physical_estop_status=build_physical_estop_status(
                chest_power_state={"emergency_stop_button_req": 1, "emergency_stop_button_fault_state": 1},
                power_mode_state={"power_state": 5, "charge_state": 2},
            )
        )

        group = diagnostics["physical_estop"]
        self.assertTrue(group["available"])
        fields = {field["name"]: field for field in group["fields"]}
        self.assertEqual(fields["power_state"]["meaning"], "急停")
        self.assertEqual(fields["charge_state"]["meaning"], "放电")
        self.assertEqual(fields["emergency_stop_button_req"]["meaning"], "已触发")
        self.assertEqual(fields["emergency_stop_button_fault_state"]["meaning"], "故障")
        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertEqual(issues_by_code["power_state"]["meaning"], "急停")
        self.assertEqual(issues_by_code["emergency_stop_button_req"]["meaning"], "已触发")
        self.assertEqual(issues_by_code["emergency_stop_button_fault_state"]["meaning"], "故障")

        diagnostics = build_robot_diagnostics(
            physical_estop_status=build_physical_estop_status(
                chest_power_state={"emergency_stop_button_req": 0, "emergency_stop_button_fault_state": 1},
                power_mode_state={"power_state": 2, "charge_state": 2},
            )
        )
        self.assertEqual(diagnostics["physical_estop"]["state"], "ok")
        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertNotIn("power_state", issues_by_code)
        self.assertNotIn("emergency_stop_button_req", issues_by_code)
        self.assertEqual(issues_by_code["emergency_stop_button_fault_state"]["meaning"], "故障")

    def test_upper_body_joint_diagnostics_merge_missing_head_from_dds(self):
        diagnostics = build_robot_diagnostics(
            upper_body_joint_states={
                "states": [
                    {"name": "idx21_arm_l_joint1", "position": 0.1, "error_code": 0},
                    {"name": "idx22_arm_l_joint2", "position": 0.2, "error_code": 0},
                ]
            },
            upper_body_joint_state_dds={
                "name": ["idx11_head_joint1", "idx12_head_joint2", "idx21_arm_l_joint1"],
                "position": [0.3, 0.4, 9.9],
                "error_code": [0, 0, 0],
            },
        )

        joints = diagnostics["upper_body_joints"]["joints"]
        by_name = {joint["name"]: joint for joint in joints}
        self.assertIn("idx11_head_joint1", by_name)
        self.assertIn("idx12_head_joint2", by_name)
        self.assertEqual(by_name["idx11_head_joint1"]["joint_group"], "头部")
        self.assertAlmostEqual(by_name["idx11_head_joint1"]["position_deg"], math.degrees(0.3))
        self.assertAlmostEqual(by_name["idx21_arm_l_joint1"]["position_deg"], math.degrees(0.1))
        self.assertEqual([joint["name"] for joint in joints].count("idx21_arm_l_joint1"), 1)

    def test_upper_body_joint_diagnostics_reports_missing_head_joints(self):
        diagnostics = build_robot_diagnostics(
            upper_body_joint_states={
                "states": [
                    {"name": "idx01_body_joint1", "position": 0.0, "error_code": 0},
                    {"name": "idx21_arm_l_joint1", "position": 0.1, "error_code": 0},
                ]
            }
        )

        self.assertEqual(diagnostics["summary"]["severity"], "error")
        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertIn(DIAGNOSTIC_HEAD_STATE_TOPIC, issues_by_code)
        self.assertEqual(issues_by_code[DIAGNOSTIC_HEAD_STATE_TOPIC]["meaning"], "头部状态数据缺失")
        joints = {joint["name"]: joint for joint in diagnostics["upper_body_joints"]["joints"]}
        for name in HEAD_JOINT_NAMES:
            self.assertIn(name, joints)
            self.assertEqual(joints[name]["status"], "error")
            self.assertEqual(joints[name]["diagnostic_note"], "头部关节状态缺失")
            self.assertIn(name, issues_by_code)

    def test_upper_body_joint_diagnostics_reports_missing_body_and_arm_joints(self):
        diagnostics = build_robot_diagnostics(
            upper_body_joint_states={
                "states": [
                    {"name": "idx01_body_joint1", "position": 0.0, "error_code": 0},
                    {"name": "idx21_arm_l_joint1", "position": 0.1, "error_code": 0},
                    {"name": "idx11_head_joint1", "position": 0.2, "error_code": 0},
                    {"name": "idx12_head_joint2", "position": 0.3, "error_code": 0},
                    {"name": "idx13_head_joint3", "position": 0.4, "error_code": 0},
                ]
            },
            head_state_dds={"motor_states": []},
        )

        self.assertEqual(diagnostics["summary"]["severity"], "error")
        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        joints = {joint["name"]: joint for joint in diagnostics["upper_body_joints"]["joints"]}
        self.assertEqual(joints["idx02_body_joint2"]["status"], "error")
        self.assertEqual(joints["idx02_body_joint2"]["diagnostic_note"], "躯干关节状态缺失")
        self.assertEqual(joints["idx22_arm_l_joint2"]["status"], "error")
        self.assertEqual(joints["idx22_arm_l_joint2"]["diagnostic_note"], "手臂关节状态缺失")
        self.assertEqual(joints["idx61_arm_r_joint1"]["status"], "error")
        self.assertEqual(joints["idx61_arm_r_joint1"]["source"], "/hal/joint_state")
        self.assertEqual(issues_by_code["idx02_body_joint2"]["meaning"], "躯干关节状态缺失")
        self.assertEqual(issues_by_code["idx22_arm_l_joint2"]["meaning"], "手臂关节状态缺失")
        self.assertNotIn(DIAGNOSTIC_HEAD_STATE_TOPIC, issues_by_code)

    def test_upper_body_joint_diagnostics_uses_neck_state_for_head_errors(self):
        diagnostics = build_robot_diagnostics(
            upper_body_joint_states={
                "states": [
                    {"name": "idx21_arm_l_joint1", "position": 0.1, "error_code": 0},
                ]
            },
            head_state_dds={
                "name": ["joint_head_yaw", "joint_head_pitch"],
                "motor_states": [
                    {
                        "position": 0.3,
                        "velocity": 0.4,
                        "current": 1.2,
                        "voltage": 48.0,
                        "temperature": 42.0,
                        "status": 7,
                        "err_code": 512,
                    },
                    {
                        "position": 0.5,
                        "velocity": 0.6,
                        "current": 1.4,
                        "status": 0,
                        "err_code": 0,
                    },
                ],
            },
        )

        joints = {joint["name"]: joint for joint in diagnostics["upper_body_joints"]["joints"]}
        yaw = joints["idx11_head_joint1"]
        pitch = joints["idx12_head_joint2"]
        self.assertEqual(yaw["status"], "error")
        self.assertEqual(yaw["error_code"], 512)
        self.assertAlmostEqual(yaw["position_deg"], math.degrees(0.3))
        self.assertEqual(yaw["mode"], 7)
        self.assertEqual(yaw["motor_current"], 1.2)
        self.assertEqual(pitch["status"], "ok")
        self.assertAlmostEqual(pitch["position_deg"], math.degrees(0.5))
        self.assertIn(DIAGNOSTIC_HEAD_STATE_TOPIC, diagnostics["upper_body_joints"]["source"])
        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertIn("idx11_head_joint1", issues_by_code)
        self.assertIn("idx13_head_joint3", issues_by_code)
        self.assertNotIn(DIAGNOSTIC_HEAD_STATE_TOPIC, issues_by_code)

    def test_joint_diagnostics_do_not_ship_known_error_meanings_by_default(self):
        controller_module._diagnostic_joint_error_meaning_maps.cache_clear()
        diagnostics = build_robot_diagnostics(
            upper_body_joint_states={
                "states": [
                    {"name": "idx11_head_joint1", "error_code": 512},
                    {"name": "idx12_head_joint2", "error_code": 514},
                    {"name": "idx61_arm_r_joint1", "error_code": 65332},
                    {"name": "idx62_arm_r_joint2", "error_code": 123456789},
                ]
            },
            chassis_joint_state={
                "name": ["idx121_chassis_lwheel_rear_joint1"],
                "error_code": [7],
            },
        )

        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertEqual(issues_by_code["idx11_head_joint1"].get("meaning", ""), "")
        self.assertEqual(issues_by_code["idx12_head_joint2"].get("meaning", ""), "")
        self.assertEqual(issues_by_code["idx61_arm_r_joint1"].get("meaning", ""), "")
        self.assertEqual(issues_by_code["idx62_arm_r_joint2"].get("meaning", ""), "")
        self.assertEqual(issues_by_code["idx121_chassis_lwheel_rear_joint1"].get("meaning", ""), "")
        controller_module._diagnostic_joint_error_meaning_maps.cache_clear()

    def test_joint_diagnostics_can_load_user_supplied_error_meanings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "user_error_codes.md"
            doc_path.write_text(
                "\n".join(
                    [
                        "## 头部和腰部关节错误码",
                        "| 故障码（十六进制） | 故障码（十进制） | 含义 | 原因 |",
                        "|-------------------|------------------|------|------|",
                        "| `0x00000200` | 512 | 位置超限错误 | 电机当前角度超过设置限位 |",
                        "## 手臂关节错误码",
                        "| 故障码（十六进制） | 故障码（十进制） | 含义 | 原因 |",
                        "|-------------------|------------------|------|------|",
                        "| `0xFF34` | 65332 | 速度跟随误差过大 | 控制参数不合适 |",
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                controller_module.os.environ,
                {controller_module.DIAGNOSTIC_JOINT_ERROR_CODE_DOC_ENV: str(doc_path)},
            ):
                controller_module._diagnostic_joint_error_meaning_maps.cache_clear()
                diagnostics = build_robot_diagnostics(
                    upper_body_joint_states={
                        "states": [
                            {"name": "idx11_head_joint1", "error_code": 512},
                            {"name": "idx61_arm_r_joint1", "error_code": 65332},
                        ]
                    },
                )

        issues_by_code = {issue["code"]: issue for issue in diagnostics["issues"]}
        self.assertIn("位置超限错误", issues_by_code["idx11_head_joint1"].get("meaning", ""))
        self.assertIn("速度跟随误差过大", issues_by_code["idx61_arm_r_joint1"].get("meaning", ""))
        controller_module._diagnostic_joint_error_meaning_maps.cache_clear()

    def test_chassis_power_state_parser_exposes_charging_status_power_and_time(self):
        chassis_power_state = types.SimpleNamespace(
            timestamp=123,
            charge_plug_insert_state=1,
            charge_plug_input_voltage=51.0,
            charge_plug_input_current=15.0,
            battery_states=[
                types.SimpleNamespace(
                    battery_soc=82.0,
                    battery_soh=99,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                    battery_charging_current=4.2,
                    battery_temperature=29.0,
                    battery_charging_status=1,
                    battery_charging_mos_switch_state=1,
                ),
                types.SimpleNamespace(
                    battery_soc=80.8,
                    battery_soh=99,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                    battery_charging_current=4.2,
                    battery_temperature=29.0,
                    battery_charging_status=1,
                    battery_charging_mos_switch_state=1,
                ),
            ],
        )

        status = battery_status_with_charge_estimate(
            _battery_status_from_chassis_power_state(chassis_power_state),
            battery_capacity_wh_per_battery=825.6,
        )

        self.assertTrue(status["charge_plug_inserted"])
        self.assertTrue(status["is_charging"])
        self.assertEqual([item["charging_state"] for item in status["batteries"]], ["charging", "charging"])
        self.assertEqual([item["charging_status"] for item in status["batteries"]], [1, 1])
        self.assertAlmostEqual(status["charge_power_w"], 50.5 * 4.2 * 2)
        self.assertEqual(status["charge_power_source"], "battery_states")
        self.assertAlmostEqual(
            status["estimated_full_time_h"],
            (825.6 * 0.18 + 825.6 * 0.192) / (50.5 * 4.2 * 2),
        )
        self.assertIsNone(status["discharge_power_w"])
        self.assertIsNone(status["estimated_runtime_h"])

    def test_chassis_power_state_parser_does_not_show_plug_power_when_batteries_are_full(self):
        chassis_power_state = types.SimpleNamespace(
            timestamp=124,
            charge_plug_insert_state=1,
            charge_plug_input_voltage=51.0,
            charge_plug_input_current=15.0,
            battery_states=[
                types.SimpleNamespace(
                    battery_soc=100.0,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                    battery_charging_current=0.0,
                    battery_charging_status=0,
                ),
                types.SimpleNamespace(
                    battery_soc=99.8,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                    battery_charging_current=0.0,
                    battery_charging_status=0,
                ),
            ],
        )

        status = battery_status_with_charge_estimate(
            _battery_status_from_chassis_power_state(chassis_power_state),
            battery_capacity_wh_per_battery=825.6,
        )

        self.assertTrue(status["charge_plug_inserted"])
        self.assertFalse(status["is_charging"])
        self.assertEqual([item["charging_state"] for item in status["batteries"]], ["not_charging", "not_charging"])
        self.assertIsNone(status["charge_power_w"])
        self.assertIsNone(status["charge_power_source"])
        self.assertIsNone(status["estimated_full_time_h"])

    def test_chassis_power_state_parser_keeps_plug_power_fallback_when_battery_charge_current_is_missing(self):
        chassis_power_state = types.SimpleNamespace(
            timestamp=125,
            charge_plug_insert_state=1,
            charge_plug_input_voltage=51.0,
            charge_plug_input_current=10.0,
            battery_states=[
                types.SimpleNamespace(
                    battery_soc=80.0,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                ),
                types.SimpleNamespace(
                    battery_soc=70.0,
                    battery_output_voltage=50.5,
                    battery_output_current=0.0,
                ),
            ],
        )

        status = battery_status_with_charge_estimate(
            _battery_status_from_chassis_power_state(chassis_power_state),
            battery_capacity_wh_per_battery=825.6,
        )

        self.assertTrue(status["charge_plug_inserted"])
        self.assertTrue(status["is_charging"])
        self.assertEqual([item["charging_state"] for item in status["batteries"]], ["unknown", "unknown"])
        self.assertAlmostEqual(status["charge_power_w"], 51.0 * 10.0)
        self.assertEqual(status["charge_power_source"], "charge_plug")
        self.assertAlmostEqual(
            status["estimated_full_time_h"],
            (825.6 * 0.20 + 825.6 * 0.30) / (51.0 * 10.0),
        )

    def test_chassis_power_state_parser_estimates_discharge_power_and_runtime(self):
        chassis_power_state = types.SimpleNamespace(
            timestamp=456,
            charge_plug_insert_state=0,
            charge_plug_input_voltage=1.0,
            charge_plug_input_current=0.0,
            battery_states=[
                types.SimpleNamespace(
                    battery_soc=75.0,
                    battery_soh=99,
                    battery_output_voltage=49.5,
                    battery_output_current=2.8,
                    battery_charging_current=0.0,
                    battery_temperature=30.0,
                    battery_charging_status=0,
                ),
                types.SimpleNamespace(
                    battery_soc=65.0,
                    battery_soh=99,
                    battery_output_voltage=49.0,
                    battery_output_current=2.9,
                    battery_charging_current=0.0,
                    battery_temperature=30.0,
                    battery_charging_status=0,
                ),
            ],
        )

        status = battery_status_with_charge_estimate(
            _battery_status_from_chassis_power_state(chassis_power_state),
            battery_capacity_wh_per_battery=825.6,
        )

        discharge_power_w = 49.5 * 2.8 + 49.0 * 2.9
        self.assertFalse(status["charge_plug_inserted"])
        self.assertFalse(status["is_charging"])
        self.assertEqual([item["charging_state"] for item in status["batteries"]], ["not_charging", "not_charging"])
        self.assertIsNone(status["charge_power_w"])
        self.assertIsNone(status["estimated_full_time_h"])
        self.assertAlmostEqual(status["discharge_power_w"], discharge_power_w)
        self.assertEqual(status["discharge_power_source"], "battery_states")
        self.assertAlmostEqual(
            status["estimated_runtime_h"],
            (825.6 * 0.75 + 825.6 * 0.65) / discharge_power_w,
        )

    def test_service_uses_runtime_step_defaults(self):
        motion = JogMotionConfig(
            max_single_translation_m=0.30,
            max_single_rotation_rad=math.radians(25.0),
            body_height_max_single_step_m=0.12,
            body_shift_max_single_step_m=0.11,
            waist_turn_max_single_rotation_rad=math.radians(80.0),
            max_chassis_translation_m=0.8,
            max_chassis_yaw_rad=math.radians(60.0),
            default_linear_presets_mm=(2.0, 20.0, 200.0),
            default_angular_presets_deg=(3.0, 20.0),
            default_body_height_presets_mm=(15.0, 90.0),
            default_body_shift_presets_mm=(15.0, 80.0),
            default_waist_turn_presets_deg=(10.0, 70.0),
            default_chassis_distance_presets_m=(0.1, 0.7),
            default_chassis_yaw_presets_deg=(5.0, 45.0),
            chassis_wheel_align_delay_s=0.15,
            body_shift_max_height_drift_m=0.9,
        )
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(motion=motion))

        preferences = service.preferences()
        self.assertEqual(preferences["linear_presets_mm"], [2.0, 20.0, 200.0])
        self.assertEqual(preferences["angular_presets_deg"], [3.0, 20.0])
        self.assertEqual(preferences["body_height_presets_mm"], [15.0, 90.0])
        self.assertEqual(preferences["body_shift_presets_mm"], [15.0, 80.0])
        self.assertEqual(preferences["waist_turn_presets_deg"], [10.0, 70.0])
        self.assertEqual(preferences["chassis_distance_presets_m"], [0.1, 0.7])
        self.assertEqual(preferences["chassis_yaw_presets_deg"], [5.0, 45.0])
        self.assertEqual(preferences["chassis_wheel_align_delay_s"], 0.15)
        self.assertEqual(preferences["body_shift_max_height_drift_m"], 0.08)
        self.assertEqual(preferences["selected_linear_step_mm"], 2.0)
        status = service.status()
        self.assertEqual(status["step_config"]["linear"]["max"], 300.0)
        self.assertEqual(status["step_config"]["angular"]["max"], 25.0)
        self.assertEqual(status["step_config"]["body_height"]["max"], 120.0)
        self.assertEqual(status["step_config"]["body_shift"]["max"], 110.0)
        self.assertEqual(status["step_config"]["waist_turn"]["max"], 80.0)
        self.assertEqual(status["step_config"]["chassis_distance"]["max"], 0.8)
        self.assertAlmostEqual(status["step_config"]["chassis_yaw"]["max"], 60.0)
        self.assertEqual(status["body_shift_control"]["max_height_drift_m"], 0.08)
        self.assertEqual(status["body_shift_control"]["max_height_drift_limit_m"], 0.9)

    def test_service_rejects_runtime_default_steps_above_motion_limits(self):
        motion = JogMotionConfig(
            max_single_translation_m=0.10,
            default_linear_presets_mm=(200.0,),
        )

        with self.assertRaises(ValueError):
            MotionControlService(MockMotionRobotInterface(), MotionControlConfig(motion=motion))

    def test_service_clips_saved_preferences_to_runtime_step_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            path.write_text(
                json.dumps(
                    {
                        "linear_presets_mm": [1, 250],
                        "angular_presets_deg": [5, 20],
                        "body_height_presets_mm": [10, 150],
                        "body_shift_presets_mm": [10, 150],
                        "waist_turn_presets_deg": [5, 150],
                        "chassis_distance_presets_m": [0.1, 0.9],
                        "chassis_yaw_presets_deg": [5, 80],
                        "selected_linear_step_mm": 250,
                        "selected_angular_step_deg": 20,
                        "selected_body_height_step_mm": 150,
                        "selected_body_shift_step_mm": 150,
                        "selected_waist_turn_step_deg": 150,
                        "selected_chassis_distance_m": 0.9,
                        "selected_chassis_yaw_deg": 80,
                    }
                )
            )
            motion = JogMotionConfig(
                max_single_translation_m=0.10,
                max_single_rotation_rad=math.radians(10.0),
                default_angular_presets_deg=(5.0, 10.0),
                body_height_max_single_step_m=0.10,
                body_shift_max_single_step_m=0.10,
                waist_turn_max_single_rotation_rad=math.radians(90.0),
                max_chassis_translation_m=0.5,
                default_chassis_distance_presets_m=(0.1, 0.5),
                max_chassis_yaw_rad=math.radians(45.0),
            )

            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(motion=motion),
                preferences_store=PreferencesStore(path),
            )

            preferences = service.preferences()
            self.assertEqual(preferences["linear_presets_mm"], [1.0])
            self.assertEqual(preferences["angular_presets_deg"], [5.0])
            self.assertEqual(preferences["body_height_presets_mm"], [10.0])
            self.assertEqual(preferences["body_shift_presets_mm"], [10.0])
            self.assertEqual(preferences["waist_turn_presets_deg"], [5.0])
            self.assertEqual(preferences["chassis_distance_presets_m"], [0.1])
            self.assertEqual(preferences["chassis_yaw_presets_deg"], [5.0])
            self.assertEqual(preferences["selected_linear_step_mm"], 1.0)
            self.assertEqual(preferences["selected_angular_step_deg"], 5.0)
            self.assertEqual(preferences["selected_body_height_step_mm"], 10.0)
            self.assertEqual(preferences["selected_body_shift_step_mm"], 10.0)
            self.assertEqual(preferences["selected_waist_turn_step_deg"], 5.0)
            self.assertEqual(preferences["selected_chassis_distance_m"], 0.1)
            self.assertEqual(preferences["selected_chassis_yaw_deg"], 5.0)
            self.assertTrue(service.status()["preference_warnings"])
            persisted = json.loads(path.read_text())
            self.assertEqual(persisted["linear_presets_mm"], [1.0])
            self.assertEqual(persisted["selected_chassis_yaw_deg"], 5.0)

    def test_default_rotation_limits_are_15deg_joint_and_45deg_chassis(self):
        motion = JogMotionConfig()
        self.assertAlmostEqual(math.degrees(motion.max_single_rotation_rad), 15.0)
        self.assertAlmostEqual(math.degrees(motion.max_chassis_yaw_rad), 45.0)
        self.assertAlmostEqual(math.degrees(motion.waist_turn_max_single_rotation_rad), 90.0)

        with self.assertRaises(ValueError):
            build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 46.0, "deg"), motion)

    def test_service_persists_selected_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(), preferences_store=PreferencesStore(path))
            service.update_preferences(
                linear_presets_mm=[2, 4, 8],
                angular_presets_deg=[1, 3, 9],
                body_height_presets_mm=[10, 25, 40],
                body_shift_presets_mm=[10, 30, 50],
                waist_turn_presets_deg=[5, 20, 60],
                chassis_distance_presets_m=[0.02, 0.05, 0.1],
                chassis_yaw_presets_deg=[5, 15, 30],
                selected_linear_step_mm=4,
                selected_angular_step_deg=3,
                selected_body_height_step_mm=25,
                selected_body_shift_step_mm=30,
                selected_waist_turn_step_deg=20,
                selected_chassis_distance_m=0.05,
                selected_chassis_yaw_deg=15,
                eef_control_backend="planner",
                chassis_wheel_align_delay_s=0.35,
                body_shift_max_height_drift_m=0.2,
            )
            loaded = PreferencesStore(path).load()
            self.assertEqual(loaded.selected_linear_step_mm, 4.0)
            self.assertEqual(loaded.selected_angular_step_deg, 3.0)
            self.assertEqual(loaded.selected_body_height_step_mm, 25.0)
            self.assertEqual(loaded.selected_body_shift_step_mm, 30.0)
            self.assertEqual(loaded.selected_waist_turn_step_deg, 20.0)
            self.assertEqual(loaded.selected_chassis_distance_m, 0.05)
            self.assertEqual(loaded.selected_chassis_yaw_deg, 15.0)
            self.assertEqual(loaded.eef_control_backend, "planner")
            self.assertEqual(loaded.chassis_wheel_align_delay_s, 0.35)
            self.assertEqual(loaded.body_shift_max_height_drift_m, 0.2)

    def test_service_persists_active_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(), preferences_store=PreferencesStore(path))
            self.assertEqual(service.active_arm, "left")
            service.set_active_arm("right")
            loaded = PreferencesStore(path).load()
            self.assertEqual(loaded.active_arm, "right")

    def test_joint_preset_library_saves_and_reloads_custom_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = JointPresetLibrary([], saved_dir=tmp)
            positions = {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES}
            preset = library.save_preset("拿取姿态", positions)

            self.assertTrue(preset.name.startswith("saved_pose."))
            self.assertEqual(preset.label, "拿取姿态")
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 1)

            reloaded = JointPresetLibrary([], saved_dir=tmp).list_presets()
            self.assertEqual([item.label for item in reloaded], ["拿取姿态"])
            self.assertEqual(reloaded[0].joint_positions["idx21_arm_l_joint1"], 0.0)

    def test_joint_preset_library_loads_recorded_command_presets_by_joint_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recorded_commands.json"
            path.write_text(
                json.dumps(
                    {
                        "joint_names_reference": ["idx11_head_joint1", "idx13_head_joint3", "idx12_head_joint2"],
                        "recorded_commands": [
                            {
                                "index": 3,
                                "joint_names": ["idx11_head_joint1", "idx13_head_joint3", "idx12_head_joint2"],
                                "joint_positions": [0.1, 0.3, 0.2],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            presets = JointPresetLibrary([path], saved_dir=None).list_presets()

            self.assertEqual([preset.name for preset in presets], ["recorded_commands.3"])
            self.assertEqual(presets[0].joint_positions["idx11_head_joint1"], 0.1)
            self.assertEqual(presets[0].joint_positions["idx12_head_joint2"], 0.2)
            self.assertEqual(presets[0].joint_positions["idx13_head_joint3"], 0.3)

    def test_save_current_joint_preset_requires_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(saved_joint_preset_dir=tmp))
            with self.assertRaises(ValueError):
                service.save_current_joint_preset("  ")

    def test_save_current_joint_preset_persists_mock_upper_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            robot = MockMotionRobotInterface()
            robot.joint_positions["idx21_arm_l_joint1"] = 0.2
            service = MotionControlService(robot, MotionControlConfig(saved_joint_preset_dir=tmp))

            result = service.save_current_joint_preset("自定义姿态")
            presets = service.joint_presets()["presets"]

            self.assertEqual(result.label, "自定义姿态")
            self.assertEqual(result.joint_count, len(UPPER_BODY_JOINT_NAMES))
            self.assertEqual(result.missing_joint_names, [])
            self.assertEqual([preset["label"] for preset in presets if preset["name"] == result.preset_name], ["自定义姿态"])

    def test_delete_saved_joint_preset_removes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = JointPresetLibrary([], saved_dir=tmp)
            preset = library.save_preset("可删除姿态", {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES})
            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(saved_joint_preset_dir=tmp),
                joint_preset_library=library,
            )

            result = service.delete_joint_preset(preset.name)

            self.assertEqual(result.preset_name, preset.name)
            self.assertEqual(result.message, "deleted")
            self.assertEqual(list(Path(tmp).glob("*.json")), [])
            self.assertNotIn(preset.name, [item["name"] for item in service.joint_presets()["presets"]])

    def test_delete_joint_preset_rejects_builtin_preset(self):
        preset = JointPreset(
            "initial_pose.stand",
            "initial_pose.stand",
            "builtin.json",
            {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES},
        )
        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(),
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        with self.assertRaises(ValueError):
            service.delete_joint_preset("initial_pose.stand")

    def test_backup_exports_preferences_and_saved_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved_dir = root / "saved"
            preferences_path = root / "preferences.json"
            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(saved_joint_preset_dir=saved_dir),
                preferences_store=PreferencesStore(preferences_path),
            )
            service.update_preferences(
                active_arm="right",
                linear_presets_mm=[2, 4, 8],
                angular_presets_deg=[1, 3, 9],
                waist_turn_presets_deg=[5, 45, 90],
                chassis_distance_presets_m=[0.02, 0.05, 0.5],
                chassis_yaw_presets_deg=[5, 30, 45],
                selected_linear_step_mm=4,
                selected_angular_step_deg=3,
                selected_waist_turn_step_deg=45,
                selected_chassis_distance_m=0.5,
                selected_chassis_yaw_deg=45,
            )
            service.joint_preset_library.save_preset(
                "备份姿态",
                {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES},
            )

            backup = service.export_backup()

            self.assertRegex(backup["filename"], rf"^{BACKUP_FILENAME_PREFIX}_\d{{8}}T\d{{6}}Z\.json$")
            payload = backup["payload"]
            self.assertEqual(payload["format"], BACKUP_FORMAT)
            self.assertEqual(payload["preferences"]["active_arm"], "right")
            self.assertEqual(payload["preferences"]["selected_linear_step_mm"], 4.0)
            self.assertEqual(payload["preferences"]["selected_waist_turn_step_deg"], 45.0)
            self.assertEqual(payload["preferences"]["selected_chassis_yaw_deg"], 45.0)
            self.assertEqual(payload["counts"]["saved_joint_presets"], 1)
            self.assertEqual([preset["label"] for preset in payload["saved_joint_presets"]], ["备份姿态"])
            self.assertIn("idx21_arm_l_joint1", payload["saved_joint_presets"][0]["joint_positions"])

    def test_restore_backup_restores_preferences_and_appends_saved_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(saved_joint_preset_dir=root / "source_saved"),
                preferences_store=PreferencesStore(root / "source_preferences.json"),
            )
            source_service.update_preferences(
                active_arm="right",
                waist_turn_presets_deg=[5, 30, 90],
                chassis_distance_presets_m=[0.02, 0.05, 0.1],
                chassis_yaw_presets_deg=[5, 15, 30],
                selected_waist_turn_step_deg=30,
                selected_chassis_distance_m=0.1,
                selected_chassis_yaw_deg=30,
            )
            source_service.joint_preset_library.save_preset(
                "跨机姿态",
                {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES},
            )
            backup_payload = source_service.export_backup()["payload"]

            target_saved_dir = root / "target_saved"
            target_preferences_path = root / "target_preferences.json"
            target_service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(saved_joint_preset_dir=target_saved_dir),
                preferences_store=PreferencesStore(target_preferences_path),
            )

            result = target_service.restore_backup(backup_payload)

            self.assertTrue(result["preferences_restored"])
            self.assertEqual(result["restored_saved_joint_preset_count"], 1)
            self.assertEqual(PreferencesStore(target_preferences_path).load().active_arm, "right")
            self.assertEqual(PreferencesStore(target_preferences_path).load().selected_waist_turn_step_deg, 30.0)
            self.assertEqual(PreferencesStore(target_preferences_path).load().selected_chassis_distance_m, 0.1)
            self.assertEqual(PreferencesStore(target_preferences_path).load().selected_chassis_yaw_deg, 30.0)
            self.assertEqual(len(list(target_saved_dir.glob("*.json"))), 1)
            labels = [preset["label"] for preset in target_service.joint_presets()["presets"]]
            self.assertIn("跨机姿态", labels)

    def test_restore_backup_clips_preferences_to_runtime_step_limits(self):
        motion = JogMotionConfig(
            max_single_translation_m=0.10,
            max_single_rotation_rad=math.radians(10.0),
            body_height_max_single_step_m=0.10,
            body_shift_max_single_step_m=0.10,
            max_chassis_translation_m=0.5,
            body_shift_max_height_drift_m=0.5,
            default_angular_presets_deg=(5.0, 10.0),
            default_chassis_distance_presets_m=(0.1, 0.5),
            max_chassis_yaw_rad=math.radians(45.0),
        )
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(motion=motion))
        payload = {
            "format": BACKUP_FORMAT,
            "preferences": {
                "linear_presets_mm": [1, 250],
                "angular_presets_deg": [5, 20],
                "body_height_presets_mm": [10, 150],
                "body_shift_presets_mm": [10, 150],
                "waist_turn_presets_deg": [5, 150],
                "chassis_distance_presets_m": [0.1, 0.9],
                "chassis_yaw_presets_deg": [5, 80],
                "selected_linear_step_mm": 250,
                "selected_angular_step_deg": 20,
                "selected_body_height_step_mm": 150,
                "selected_body_shift_step_mm": 150,
                "selected_waist_turn_step_deg": 150,
                "selected_chassis_distance_m": 0.9,
                "selected_chassis_yaw_deg": 80,
                "body_shift_max_height_drift_m": 0.9,
            },
            "saved_joint_presets": [],
        }

        result = service.restore_backup(payload)

        self.assertTrue(result["preferences_restored"])
        self.assertTrue(result["preference_warnings"])
        self.assertEqual(result["preferences"]["linear_presets_mm"], [1.0])
        self.assertEqual(result["preferences"]["angular_presets_deg"], [5.0])
        self.assertEqual(result["preferences"]["body_height_presets_mm"], [10.0])
        self.assertEqual(result["preferences"]["body_shift_presets_mm"], [10.0])
        self.assertEqual(result["preferences"]["waist_turn_presets_deg"], [5.0])
        self.assertEqual(result["preferences"]["chassis_distance_presets_m"], [0.1])
        self.assertEqual(result["preferences"]["chassis_yaw_presets_deg"], [5.0])
        self.assertEqual(result["preferences"]["selected_linear_step_mm"], 1.0)
        self.assertEqual(result["preferences"]["selected_chassis_yaw_deg"], 5.0)
        self.assertEqual(result["preferences"]["body_shift_max_height_drift_m"], 0.5)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_exports_backup_as_timestamped_json_download(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            service = MotionControlService(
                MockMotionRobotInterface(),
                MotionControlConfig(saved_joint_preset_dir=tmp),
            )
            service.joint_preset_library.save_preset(
                "下载姿态",
                {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES},
            )
            client = TestClient(create_app(service))

            response = client.get("/api/backup")

            self.assertEqual(response.status_code, 200)
            disposition = response.headers["content-disposition"]
            self.assertIn(f'{BACKUP_FILENAME_PREFIX}_', disposition)
            self.assertIn(".json", disposition)
            payload = response.json()
            self.assertEqual(payload["format"], BACKUP_FORMAT)
            self.assertEqual(payload["counts"]["saved_joint_presets"], 1)

    def test_camera_feeds_use_configured_camera_types(self):
        robot = _RecordingImageRobot()
        config = MotionControlConfig(
            head_camera_type="kHeadColor",
            left=ArmSpec("left", "arm_l_end_link", "kHandLeftColor", "kLeftArm", "left_end_effector_pose"),
            right=ArmSpec("right", "arm_r_end_link", "kHandRightColor", "kRightArm", "right_end_effector_pose"),
        )
        service = MotionControlService(robot, config)

        service.latest_image_for_feed("head")
        service.latest_image_for_feed("left")
        service.latest_image_for_feed("right")

        self.assertEqual(robot.requested_cameras, ["kHeadColor", "kHandLeftColor", "kHandRightColor"])
        self.assertEqual(service.camera_type_for_feed("head"), "kHeadColor")
        with self.assertRaises(ValueError):
            service.camera_type_for_feed("bad")

    def test_status_exposes_camera_feeds(self):
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig())
        status = service.status()
        self.assertEqual(status["camera_feeds"]["head"]["camera_type"], "kHeadColor")
        self.assertEqual(status["camera_feeds"]["left"]["camera_type"], "kHandLeftColor")
        self.assertEqual(status["camera_feeds"]["right"]["camera_type"], "kHandRightColor")
        self.assertIn("idx21_arm_l_joint1", status["current_joint_positions"])
        self.assertIn("idx31_gripper_l_inner_joint1", status["current_gripper_positions"])
        self.assertEqual(status["gripper_control"]["method"], "auto gripper backend")
        self.assertEqual(status["gripper_control"]["configured_backend"], "auto")
        self.assertEqual(
            status["gripper_control"]["backend_order"],
            ["move-end-effector-joint", "joint-servo", "move-ee-pos", "dds-ee-command"],
        )
        self.assertEqual(status["gripper_control"]["ee_command_topics"]["left"], "/wbc/left_ee_command")
        self.assertEqual(status["gripper_control"]["target_type"], "omnipicker")
        self.assertEqual(status["gripper_control"]["dds_command_duration_s"], 1.0)
        completion = status["gripper_control"]["completion_confirmation"]
        self.assertEqual(completion["schema_version"], 1)
        self.assertEqual(completion["modes"], ["target", "target_or_stable"])
        self.assertEqual(completion["poll_period_s"], 0.10)
        self.assertEqual(status["chassis_control"]["method"], "auto chassis backend")
        self.assertEqual(status["chassis_control"]["configured_backend"], "auto")
        self.assertEqual(status["chassis_control"]["translation_unit"], "m")
        self.assertEqual(status["chassis_control"]["yaw_unit"], "deg")
        self.assertEqual(status["chassis_control"]["max_translation_m"], 1.0)
        self.assertAlmostEqual(status["chassis_control"]["max_yaw_deg"], 45.0)
        self.assertEqual(status["chassis_control"]["linear_speed_mps"], 0.10)
        self.assertEqual(status["chassis_control"]["angular_speed_radps"], 0.20)
        self.assertEqual(status["chassis_control"]["wheel_align_delay_s"], 0.0)
        self.assertEqual(status["chassis_control"]["auto_backend_order"], ["relative-move-gdk", "relative-move-dds", "twist-pulse"])
        self.assertEqual(status["step_config"]["max_preset_count"], 10)
        self.assertEqual(status["step_config"]["linear"]["unit"], "mm")
        self.assertEqual(status["step_config"]["linear"]["max"], 100.0)
        self.assertEqual(status["step_config"]["linear"]["default_presets"], [1.0, 5.0, 10.0, 20.0, 50.0, 100.0])
        self.assertAlmostEqual(status["step_config"]["angular"]["max"], 15.0)
        self.assertEqual(status["step_config"]["body_height"]["max"], 100.0)
        self.assertEqual(status["step_config"]["body_shift"]["max"], 100.0)
        self.assertEqual(status["step_config"]["waist_turn"]["max"], 90.0)
        self.assertEqual(status["step_config"]["chassis_distance"]["max"], 1.0)
        self.assertEqual(status["step_config"]["chassis_yaw"]["max"], 45.0)
        self.assertTrue(status["step_config"]["chassis_yaw"]["integer"])
        self.assertEqual(status["manual_joint_control"]["configured_backend"], "wireless-joint-position")
        self.assertEqual(status["manual_joint_control"]["method"], "wireless_terminal_motion_plan_with_feedback_verification")
        self.assertEqual(status["manual_joint_control"]["wireless_primary_backend"], "terminal-motion-plan")
        self.assertEqual(status["manual_joint_control"]["wireless_move_type"], "PLAN_JOINT_SPACE")
        self.assertAlmostEqual(status["manual_joint_control"]["feedback_tolerance_deg"], 0.1)
        self.assertTrue(status["manual_joint_control"]["env_collision"])
        self.assertTrue(status["manual_joint_control"]["self_collision"])
        self.assertEqual(status["body_shift_control"]["max_height_drift_m"], 0.08)
        self.assertEqual(status["body_shift_control"]["max_height_drift_limit_m"], 1.0)
        self.assertTrue(status["manual_joint_control"]["com_check"])
        self.assertTrue(status["manual_joint_control"]["direct_fallback"])
        self.assertEqual(status["body_height_control"]["method"], "wireless_terminal_motion_plan_control")
        self.assertEqual(status["body_height_control"]["preset_restore_backend"], "wireless-joint-position")
        self.assertEqual(status["body_height_control"]["configured_preset_restore_backend"], "auto")
        self.assertEqual(
            status["body_height_control"]["backend_order"],
            ["terminal-motion-plan", "joint-position-service", "joint-control-request"],
        )
        self.assertTrue(status["body_height_control"]["env_collision"])
        self.assertTrue(status["body_height_control"]["self_collision"])
        self.assertTrue(status["body_height_control"]["direct_fallback"])
        self.assertEqual(status["body_height_control"]["controlled_joint_names"], list(BODY_HEIGHT_JOINT_NAMES))
        self.assertEqual(status["body_height_control"]["held_joint_names"], list(WAIST_JOINT_NAMES[3:]))
        self.assertEqual(status["body_height_control"]["input_unit"], "mm")
        self.assertEqual(status["body_shift_control"]["method"], "wireless_terminal_motion_plan_control")
        self.assertEqual(status["body_shift_control"]["preset_restore_backend"], "wireless-joint-position")
        self.assertEqual(status["body_shift_control"]["configured_preset_restore_backend"], "auto")
        self.assertEqual(
            status["body_shift_control"]["backend_order"],
            ["terminal-motion-plan", "joint-position-service", "joint-control-request"],
        )
        self.assertTrue(status["body_shift_control"]["env_collision"])
        self.assertTrue(status["body_shift_control"]["self_collision"])
        self.assertTrue(status["body_shift_control"]["com_check"])
        self.assertTrue(status["body_shift_control"]["direct_fallback"])
        self.assertEqual(status["body_shift_control"]["controlled_joint_names"], list(BODY_HEIGHT_JOINT_NAMES))
        self.assertEqual(status["body_shift_control"]["held_joint_names"], list(WAIST_JOINT_NAMES[3:]))
        self.assertEqual(status["body_shift_control"]["input_unit"], "mm")
        self.assertTrue(status["body_shift"]["available"])
        self.assertEqual(status["waist_turn_control"]["method"], "wireless_terminal_motion_plan_control")
        self.assertEqual(status["waist_turn_control"]["preset_restore_backend"], "wireless-joint-position")
        self.assertEqual(status["waist_turn_control"]["configured_preset_restore_backend"], "auto")
        self.assertEqual(
            status["waist_turn_control"]["backend_order"],
            ["terminal-motion-plan", "joint-position-service", "joint-control-request"],
        )
        self.assertTrue(status["waist_turn_control"]["env_collision"])
        self.assertTrue(status["waist_turn_control"]["self_collision"])
        self.assertTrue(status["waist_turn_control"]["com_check"])
        self.assertTrue(status["waist_turn_control"]["direct_fallback"])
        self.assertEqual(status["waist_turn_control"]["controlled_joint_names"], [WAIST_JOINT_NAMES[4]])
        self.assertEqual(status["waist_turn_control"]["held_waist_joint_names"], list(WAIST_JOINT_NAMES[:4]))
        self.assertEqual(status["waist_turn_control"]["input_unit"], "deg")
        self.assertTrue(status["waist_turn"]["available"])
        self.assertFalse(status["video_recording"]["active"])

    def test_video_recording_start_stop_records_three_camera_feeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoders = []

            def factory(path, fps):
                encoder = _FakeVideoEncoder(path, fps)
                encoders.append(encoder)
                return encoder

            config = MotionControlConfig(
                recording_dir=tmp,
                motion=JogMotionConfig(recording_fps=40.0),
            )
            manager = VideoRecordingManager(tmp, config.motion.recording_fps, encoder_factory=factory)
            service = MotionControlService(
                _ColorImageRobot(),
                config,
                video_recorder=manager,
            )

            started = service.start_video_recording()
            self.assertTrue(started["active"])
            self.assertEqual(started["message"], "recording_started")
            self.assertEqual(set(started["feeds"]), {"head", "left", "right"})
            self.assertEqual(len(encoders), 3)
            self.assertTrue(_wait_for_recorded_frames(service))

            duplicate = service.start_video_recording()
            self.assertEqual(duplicate["message"], "already_recording")

            stopped = service.stop_video_recording()
            self.assertFalse(stopped["active"])
            self.assertEqual(stopped["message"], "recording_stopped")
            timestamps = set()
            for feed, state in stopped["feeds"].items():
                self.assertGreater(state["frame_count"], 0, feed)
                self.assertTrue(state["output_exists"], feed)
                camera_type = state["camera_type"]
                name = Path(state["output_path"]).name
                self.assertTrue(name.startswith(f"{camera_type}_"))
                self.assertTrue(name.endswith(".mp4"))
                timestamps.add(name.removeprefix(f"{camera_type}_").removesuffix(".mp4"))
            self.assertEqual(len(timestamps), 1)

            stopped_again = service.stop_video_recording()
            self.assertEqual(stopped_again["message"], "not_recording")

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_video_recording_api_start_status_stop(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            def factory(path, fps):
                return _FakeVideoEncoder(path, fps)

            config = MotionControlConfig(recording_dir=tmp, motion=JogMotionConfig(recording_fps=40.0))
            service = MotionControlService(
                _ColorImageRobot(),
                config,
                video_recorder=VideoRecordingManager(tmp, config.motion.recording_fps, encoder_factory=factory),
            )
            client = TestClient(create_app(service))

            start = client.post("/api/video-recording/start")
            self.assertEqual(start.status_code, 200)
            self.assertTrue(start.json()["active"])
            self.assertTrue(_wait_for_recorded_frames(service))

            status = client.get("/api/video-recording/status")
            self.assertEqual(status.status_code, 200)
            self.assertTrue(status.json()["active"])

            stop = client.post("/api/video-recording/stop")
            self.assertEqual(stop.status_code, 200)
            self.assertEqual(stop.json()["message"], "recording_stopped")

    def test_opening_percent_to_gripper_rad_maps_omnipicker_range(self):
        self.assertAlmostEqual(opening_percent_to_gripper_rad(0), GRIPPER_CLOSED_RAD)
        self.assertAlmostEqual(opening_percent_to_gripper_rad(100), GRIPPER_OPEN_RAD)
        self.assertAlmostEqual(opening_percent_to_gripper_rad(50), (GRIPPER_OPEN_RAD + GRIPPER_CLOSED_RAD) / 2)
        with self.assertRaises(ValueError):
            opening_percent_to_gripper_rad(-1)
        with self.assertRaises(ValueError):
            opening_percent_to_gripper_rad(101)

    def test_gripper_control_dry_run_does_not_execute_motion(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)
        result = service.gripper_control(GripperCommand("left", 100.0, confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertEqual(robot.gripper_commands, [])
        self.assertEqual(result.joint_name, "idx31_gripper_l_inner_joint1")
        self.assertAlmostEqual(result.target_position_rad, GRIPPER_OPEN_RAD)
        self.assertEqual(result.completion["status"], "not_requested")

    def test_gripper_control_executes_mock_when_enabled_and_confirmed(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)
        result = service.gripper_control(GripperCommand("right", 0.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(robot.gripper_commands, [("right", GRIPPER_CLOSED_RAD)])
        self.assertAlmostEqual(robot.joint_positions["idx71_gripper_r_inner_joint1"], GRIPPER_CLOSED_RAD)
        self.assertEqual(result.completion["status"], "not_requested")

    def test_gripper_completion_requires_three_target_samples(self):
        robot = _ScriptedGripperRobot(initial_position=GRIPPER_OPEN_RAD, samples=[-0.2, -0.01, -0.01, -0.01])
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.gripper_control(
            GripperCommand(
                "left",
                0.0,
                confirm_motion=True,
                wait_for_completion=True,
                completion_mode="target",
                completion_timeout_s=1.0,
            )
        )

        self.assertEqual(result.completion["status"], "succeeded")
        self.assertEqual(result.completion["reason"], "target_reached")
        self.assertEqual(result.completion["sample_count"], 4)

    def test_gripper_completion_accepts_closing_motion_stable_before_target(self):
        robot = _ScriptedGripperRobot(
            initial_position=GRIPPER_OPEN_RAD,
            samples=[-0.65, -0.55, -0.45, -0.40, -0.40, -0.40, -0.40, -0.40, -0.40],
        )
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.gripper_control(
            GripperCommand(
                "left",
                0.0,
                confirm_motion=True,
                wait_for_completion=True,
                completion_mode="target_or_stable",
                completion_timeout_s=1.5,
            )
        )

        self.assertEqual(result.completion["status"], "succeeded")
        self.assertEqual(result.completion["reason"], "stable_before_target")
        self.assertAlmostEqual(result.completion["final_position_rad"], -0.40)

    def test_gripper_completion_does_not_treat_opening_stall_as_success(self):
        robot = _ScriptedGripperRobot(initial_position=GRIPPER_CLOSED_RAD, samples=[-0.40] * 10)
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.gripper_control(
            GripperCommand(
                "left",
                100.0,
                confirm_motion=True,
                wait_for_completion=True,
                completion_mode="target_or_stable",
                completion_timeout_s=0.5,
            )
        )

        self.assertEqual(result.completion["status"], "timeout")
        self.assertEqual(result.completion["reason"], "completion_timeout")

    def test_gripper_completion_fails_loud_when_feedback_is_missing(self):
        robot = _ScriptedGripperRobot(initial_position=GRIPPER_OPEN_RAD, samples=[None])
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.gripper_control(
            GripperCommand(
                "left",
                0.0,
                confirm_motion=True,
                wait_for_completion=True,
                completion_timeout_s=0.5,
            )
        )

        self.assertEqual(result.completion["status"], "error")
        self.assertEqual(result.completion["reason"], "position_unavailable")

    def test_gdk_gripper_feedback_falls_back_to_get_end_state(self):
        robot = _FakePlannerRobot()
        robot.joint_positions.pop("idx31_gripper_l_inner_joint1")
        robot.end_positions["idx31_gripper_l_inner_joint1"] = -0.42
        interface = GDKMotionPlanRobotInterface(_FakeContext(robot=robot))

        positions = interface.current_joint_positions(["idx31_gripper_l_inner_joint1"])

        self.assertEqual(positions, {"idx31_gripper_l_inner_joint1": -0.42})

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_gripper_route_returns_requested_completion_result(self):
        from g2_motion_control_ui.server import GripperRequest, create_app

        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(), motion_enabled=True)
        app = create_app(service)
        route = next(route for route in app.routes if getattr(route, "path", "") == "/api/gripper")
        payload = route.endpoint(
            GripperRequest(
                arm="left",
                opening_percent=0,
                confirm_motion=True,
                wait_for_completion=True,
                completion_mode="target",
                completion_timeout_s=1.0,
            )
        )

        self.assertTrue(payload["completion"]["confirmed"])
        self.assertEqual(payload["completion"]["reason"], "target_reached")

    def test_planner_gripper_control_auto_uses_move_end_effector_joint(self):
        context = _FakeContext()
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.gripper_control(GripperCommand("left", 100.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_gripper_backend"], "move-end-effector-joint")
        request = context.robot.last_move_end_effector_joint
        self.assertEqual(request["group"], "left_tool")
        self.assertEqual(request["positions"], [GRIPPER_OPEN_RAD])
        self.assertEqual(request["velocities"], [0.0])
        self.assertIsNone(context.robot.last_move_ee_pos)

    def test_planner_gripper_control_auto_falls_back_to_joint_servo(self):
        context = _FakeContext(robot=_FakeNoEndEffectorJointRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.gripper_control(GripperCommand("right", 0.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_gripper_backend"], "joint-servo")
        self.assertIn("fallback_attempts", result.control_response)
        request = context.robot.last_joint_servo_control
        self.assertEqual(request["joint_names"], ["idx71_gripper_r_inner_joint1"])
        self.assertEqual(request["joint_positions"], [GRIPPER_CLOSED_RAD])
        self.assertEqual(request["enable_low_latency"], False)

    def test_planner_gripper_control_auto_falls_back_to_dds_ee_command(self):
        context = _FakeContext(robot=_FakeFailingGripperGdkRobot())
        config = MotionControlConfig(motion=JogMotionConfig(gripper_dds_command_duration_s=0.02))
        service = MotionControlService(GDKMotionPlanRobotInterface(context), config, motion_enabled=True)
        fake_pb_module = types.ModuleType("sensor_msgs_pb.msg.JointState_pb2")
        fake_pb_module.JointState = _FakeJointStatePb

        with mock.patch.dict(
            sys.modules,
            {
                "sensor_msgs_pb": types.ModuleType("sensor_msgs_pb"),
                "sensor_msgs_pb.msg": types.ModuleType("sensor_msgs_pb.msg"),
                "sensor_msgs_pb.msg.JointState_pb2": fake_pb_module,
            },
        ):
            result = service.gripper_control(GripperCommand("left", 100.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_gripper_backend"], "dds-ee-command")
        self.assertIn("fallback_attempts", result.control_response)
        published = context.gdk.dds.last_publish
        self.assertEqual(published["topic"], "/wbc/left_ee_command")
        self.assertEqual(published["message"].name, ["idx31_gripper_l_inner_joint1"])
        self.assertEqual(published["message"].position, [GRIPPER_OPEN_RAD])
        self.assertEqual(published["message"].velocity, [0.0])
        self.assertEqual(published["message"].effort, [0.0])
        self.assertGreaterEqual(result.control_response["publish_count"], 1)

    def test_planner_gripper_control_explicit_dds_joint_servo_still_available(self):
        context = _FakeContext(robot=_FakeFailingGripperGdkRobot())
        config = MotionControlConfig(motion=JogMotionConfig(gripper_backend="dds-joint-servo"))
        service = MotionControlService(GDKMotionPlanRobotInterface(context), config, motion_enabled=True)
        fake_pb_module = types.ModuleType("genie_msgs_pb.msg.JointPositionServo_pb2")
        fake_pb_module.JointPositionServo = _FakeJointPositionServoPb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionServo_pb2": fake_pb_module,
            },
        ):
            result = service.gripper_control(GripperCommand("left", 100.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_gripper_backend"], "dds-joint-servo")
        published = context.gdk.dds.last_publish
        self.assertEqual(published["topic"], "/wbc/joint_control")
        self.assertEqual(published["message"].joint_names, ["idx31_gripper_l_inner_joint1"])
        self.assertEqual(published["message"].joint_positions, [GRIPPER_OPEN_RAD])

    def test_planner_gripper_control_explicit_old_backend_uses_move_ee_pos(self):
        context = _FakeContext()
        config = MotionControlConfig(motion=JogMotionConfig(gripper_backend="move-ee-pos"))
        service = MotionControlService(GDKMotionPlanRobotInterface(context), config, motion_enabled=True)
        result = service.gripper_control(GripperCommand("left", 100.0, confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_gripper_backend"], "move-ee-pos")
        request = context.robot.last_move_ee_pos
        self.assertEqual(request.group, "left_tool")
        self.assertEqual(request.target_type, "omnipicker")
        self.assertEqual(request.states[0].name, "idx31_gripper_l_inner_joint1")
        self.assertAlmostEqual(request.states[0].position, GRIPPER_OPEN_RAD)

    def test_joint_jog_dry_run_does_not_execute_motion(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)
        result = service.joint_jog(JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertAlmostEqual(result.target_joint_positions["idx21_arm_l_joint1"], math.radians(5.0))

    def test_joint_jog_executes_mock_when_enabled_and_confirmed(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)
        result = service.joint_jog(JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(robot.wireless_joint_position_commands, [("joint_jog.idx21_arm_l_joint1", True)])
        self.assertEqual(result.control_response["manual_joint_backend"], "wireless-joint-position")
        self.assertAlmostEqual(robot.joint_positions["idx21_arm_l_joint1"], math.radians(5.0))

    def test_joint_jog_clips_target_inside_joint_limit(self):
        robot = MockMotionRobotInterface()
        joint_name = "idx21_arm_l_joint1"
        _, upper = JOINT_LIMITS_RAD[joint_name]
        robot.joint_positions[joint_name] = upper - math.radians(1.0)
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)

        result = service.joint_jog(JointJogCommand(joint_name, 5.0, "deg", confirm_motion=True))

        target = result.target_joint_positions[joint_name]
        self.assertLess(target, upper)
        self.assertAlmostEqual(target, upper - 1e-4)
        self.assertTrue(result.control_response["joint_limit_clip"]["clipped"])
        self.assertEqual(result.control_response["joint_limit_clip"]["clip_boundary"], "upper")
        self.assertAlmostEqual(result.control_response["joint_limit_clip"]["target_rad"], target)

    def test_joint_jog_uses_planner_abs_joint_for_arm(self):
        context = _FakeContext()
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.joint_jog(
            JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        request = context.robot.last_motion_plan_request
        self.assertEqual(request["move_type"], "INTERP_JOINT_SPACE")
        action = request["robot_actions"][0]
        self.assertEqual(action["left_arm"]["control_type"], "ABS_JOINT")
        self.assertEqual(action["left_arm"]["action_data"][0], math.radians(5.0))

    def test_joint_jog_legacy_planner_requires_confirmation_before_direct_fallback(self):
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)

        with self.assertRaises(MotionControlError) as raised:
            service.joint_jog(
                JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True, backend="legacy-planner")
            )

        detail = raised.exception.as_dict()
        self.assertEqual(detail["kind"], "unsafe_fallback_confirmation_required")
        self.assertEqual(detail["context"]["operation"], "joint_preset_restore")
        self.assertEqual([attempt["backend"] for attempt in detail["context"]["attempts"]], ["planner", "terminal-motion-plan"])
        self.assertEqual(context.gdk.dds.joint_position_request_count, 0)
        self.assertIsNone(context.robot.last_joint_control_request)

    def test_joint_jog_legacy_planner_falls_back_after_confirmation_when_planner_fails(self):
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        fake_request_module = types.ModuleType("genie_msgs_pb.msg.JointPositionRequst_pb2")
        fake_request_module.JointPositionRequst = _FakeJointPositionRequestPb
        fake_response_module = types.ModuleType("genie_msgs_pb.msg.CommonResponse_pb2")
        fake_response_module.CommonResponse = _FakeCommonResponsePb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionRequst_pb2": fake_request_module,
                "genie_msgs_pb.msg.CommonResponse_pb2": fake_response_module,
            },
        ):
            result = service.joint_jog(
                JointJogCommand(
                    "idx21_arm_l_joint1",
                    5.0,
                    "deg",
                    confirm_motion=True,
                    backend="legacy-planner",
                    allow_unsafe_fallback=True,
                )
            )

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.call_order, ["motion_plan_request", "motion_plan_request"])
        self.assertEqual(result.control_response["manual_joint_backend"], "legacy-planner")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "joint-position-service")
        self.assertEqual(result.control_response["requested_preset_restore_backend"], "auto")
        self.assertEqual(result.control_response["fallback_attempts"][0]["backend"], "planner")
        self.assertEqual(result.control_response["fallback_attempts"][1]["backend"], "terminal-motion-plan")
        self.assertTrue(result.control_response["unsafe_fallback_confirmed"])
        self.assertTrue(result.control_response["post_execute_verification"]["ok"])

    def test_joint_jog_head_uses_head_control_in_planner_backend(self):
        context = _FakeContext()
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.joint_jog(
            JointJogCommand("idx11_head_joint1", 5.0, "deg", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.last_motion_plan_request, None)
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], math.radians(5.0))

    def test_joint_jog_head_uses_head_control_in_wireless_backend(self):
        context = _FakeContext()
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
        )

        result = service.joint_jog(
            JointJogCommand("idx11_head_joint1", 5.0, "deg", confirm_motion=True)
        )

        self.assertTrue(result.executed)
        self.assertEqual(context.gdk.dds.joint_position_request_count, 0)
        self.assertEqual(context.robot.last_motion_plan_request, None)
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], math.radians(5.0))
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "head-control")
        self.assertTrue(result.control_response["post_execute_verification"]["ok"])

    def test_body_height_curve_orders_initial_pose_heights(self):
        curve = BodyHeightCurve.from_preset_library(_body_height_anchor_library())
        heights = [anchor.height_m for anchor in curve.anchors]

        self.assertGreater(heights[0], heights[1])
        self.assertGreater(heights[1], heights[2])
        self.assertAlmostEqual(
            body_height_from_joints(_body_height_joint_positions((0.0, 0.0, 0.0))),
            curve.max_height_m,
        )
        self.assertEqual(set(curve.anchors[0].joint_positions), set(BODY_HEIGHT_JOINT_NAMES))

    def test_body_height_jog_clamps_target_at_height_boundary(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=False,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(BodyHeightCommand(50.0, "mm", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertAlmostEqual(result.current_height_m, result.max_height_m)
        self.assertAlmostEqual(result.target_height_m, result.max_height_m)
        self.assertEqual(result.waypoint_count, 0)

    def test_body_height_jog_allows_near_curve_current_height_outside_boundary_to_return(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions.update(
            _body_height_joint_positions(
                (math.radians(-60.5), math.radians(151.0), math.radians(-90.5))
            )
        )
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=False,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(BodyHeightCommand(10.0, "mm", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertGreaterEqual(result.target_height_m, result.min_height_m)
        self.assertLessEqual(result.target_height_m, result.max_height_m)

    def test_body_height_jog_dry_run_only_targets_lower_body_curve_joints(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx04_body_joint4"] = 0.3
        robot.joint_positions["idx05_body_joint5"] = -0.2
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=False,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(BodyHeightCommand(-10.0, "mm", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(set(result.target_joint_positions), set(BODY_HEIGHT_JOINT_NAMES))
        self.assertNotIn("idx04_body_joint4", result.target_joint_positions)
        self.assertNotIn("idx05_body_joint5", result.target_joint_positions)
        self.assertGreater(result.waypoint_count, 0)

    def test_body_height_jog_executes_mock_without_touching_arms_head_or_body_j4_j5(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx04_body_joint4"] = 0.3
        robot.joint_positions["idx05_body_joint5"] = -0.2
        robot.joint_positions["idx11_head_joint1"] = 0.4
        robot.joint_positions["idx21_arm_l_joint1"] = 0.5
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(BodyHeightCommand(-10.0, "mm", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(robot.wireless_joint_position_commands, [("body_height_jog", False)])
        self.assertEqual(result.control_response["manual_joint_backend"], "wireless-joint-position")
        self.assertNotAlmostEqual(robot.joint_positions["idx01_body_joint1"], 0.0)
        self.assertAlmostEqual(robot.joint_positions["idx04_body_joint4"], 0.3)
        self.assertAlmostEqual(robot.joint_positions["idx05_body_joint5"], -0.2)
        self.assertAlmostEqual(robot.joint_positions["idx11_head_joint1"], 0.4)
        self.assertAlmostEqual(robot.joint_positions["idx21_arm_l_joint1"], 0.5)

    def test_body_height_jog_rejects_current_pose_off_height_curve(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx01_body_joint1"] = 0.2
        config = MotionControlConfig(motion=JogMotionConfig(body_height_curve_tolerance_rad=0.01))
        service = MotionControlService(
            robot,
            config,
            motion_enabled=False,
            joint_preset_library=_body_height_anchor_library(),
        )

        with self.assertRaises(ValueError):
            service.body_height_jog(BodyHeightCommand(-10.0, "mm", confirm_motion=False))

    def test_gdk_body_height_forces_planner_and_holds_body_j4_j5(self):
        context = _FakeContext()
        config = MotionControlConfig(
            motion=JogMotionConfig(
                body_height_waypoint_height_step_m=0.1,
                body_height_max_waypoint_joint_delta_rad=10.0,
            )
        )
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            config,
            motion_enabled=True,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(
            BodyHeightCommand(-10.0, "mm", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["body_height_execution"], "planner_joint_position_control")
        self.assertEqual(result.control_response["preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["configured_preset_restore_backend"], "auto")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertTrue(result.control_response["collision_protection"]["env_collision"])
        self.assertTrue(result.control_response["collision_protection"]["self_collision"])
        self.assertFalse(result.control_response["collision_protection"]["direct_fallback"])
        request = context.robot.last_motion_plan_request
        self.assertIsNotNone(request)
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        self.assertEqual(context.robot.end_effector_pose_control_calls, 0)
        self.assertEqual(context.robot.waist_servo_calls, [])
        self.assertEqual(context.robot.waist_joint_calls, [])
        action = request["robot_actions"][0]
        self.assertEqual(set(action), {"waist"})
        self.assertEqual(action["waist"]["control_type"], "ABS_JOINT")
        self.assertEqual(len(action["waist"]["action_data"]), len(WAIST_JOINT_NAMES))
        self.assertEqual(action["waist"]["action_data"][3:], [0.0, 0.0])
        self.assertEqual(result.control_response["held_joint_names"], list(WAIST_JOINT_NAMES[3:]))

    def test_body_height_ignores_global_direct_preset_backend_for_self_collision(self):
        context = _FakeContext()
        config = MotionControlConfig(
            motion=JogMotionConfig(
                preset_restore_backend="joint-control-request",
                body_height_waypoint_height_step_m=0.1,
                body_height_max_waypoint_joint_delta_rad=10.0,
            )
        )
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            config,
            motion_enabled=True,
            joint_preset_library=_body_height_anchor_library(),
        )

        result = service.body_height_jog(
            BodyHeightCommand(-10.0, "mm", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["requested_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["configured_preset_restore_backend"], "joint-control-request")
        self.assertEqual(context.robot.call_order, ["motion_plan_request"])
        self.assertIsNone(context.robot.last_joint_control_request)
        request = context.robot.last_motion_plan_request
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_body_height_jog_api(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(),
            motion_enabled=False,
            joint_preset_library=_body_height_anchor_library(),
        )
        client = TestClient(create_app(service))

        response = client.post(
            "/api/body-height-jog",
            json={"value": -10.0, "unit": "mm", "confirm_motion": True},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["executed"])
        self.assertEqual(set(payload["target_joint_positions"]), set(BODY_HEIGHT_JOINT_NAMES))
        self.assertGreater(payload["waypoint_count"], 0)

    def test_body_shift_planner_keeps_upright_and_minimizes_height_drift(self):
        planner = BodyShiftPlanner()
        current = _body_height_joint_positions((0.0, 0.0, 0.0))

        plan = planner.plan_delta(
            current,
            0.05,
            max_single_step_m=0.10,
            waypoint_x_step_m=0.01,
            max_waypoint_joint_delta_rad=0.05,
            upright_tolerance_rad=0.08,
            max_height_drift_m=0.08,
        )

        self.assertAlmostEqual(plan.target_x_m, plan.current_x_m + 0.05)
        self.assertLess(abs(plan.height_delta_m), 0.005)
        self.assertAlmostEqual(sum(plan.target_joint_positions.values()), 0.0, places=9)
        self.assertGreater(len(plan.waypoints), 0)

    def test_body_shift_allows_zero_height_drift_for_strict_same_height(self):
        planner = BodyShiftPlanner()
        current = _body_height_joint_positions((math.radians(-40.0), math.radians(90.0), math.radians(-50.0)))

        plan = planner.plan_delta(
            current,
            0.005,
            max_single_step_m=0.10,
            waypoint_x_step_m=0.01,
            max_waypoint_joint_delta_rad=0.05,
            upright_tolerance_rad=0.08,
            max_height_drift_m=0.0,
        )

        self.assertAlmostEqual(plan.height_delta_m, 0.0, places=9)
        self.assertEqual(plan.max_height_drift_m, 0.0)

    def test_body_shift_jog_dry_run_only_targets_lower_body_upright_joints(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx04_body_joint4"] = 0.3
        robot.joint_positions["idx05_body_joint5"] = -0.2
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)

        result = service.body_shift_jog(
            BodyShiftCommand(20.0, "mm", confirm_motion=True, max_height_drift_m=0.03)
        )

        self.assertFalse(result.executed)
        self.assertEqual(result.max_height_drift_m, 0.03)
        self.assertEqual(result.control_response["max_height_drift_m"], 0.03)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(set(result.target_joint_positions), set(BODY_HEIGHT_JOINT_NAMES))
        self.assertNotIn("idx04_body_joint4", result.target_joint_positions)
        self.assertNotIn("idx05_body_joint5", result.target_joint_positions)
        self.assertAlmostEqual(sum(result.target_joint_positions.values()), 0.0, places=9)

    def test_body_shift_jog_executes_mock_without_touching_arms_head_or_body_j4_j5(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx04_body_joint4"] = 0.3
        robot.joint_positions["idx05_body_joint5"] = -0.2
        robot.joint_positions["idx11_head_joint1"] = 0.4
        robot.joint_positions["idx21_arm_l_joint1"] = 0.5
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.body_shift_jog(BodyShiftCommand(20.0, "mm", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(robot.wireless_joint_position_commands, [("body_shift_jog", False)])
        self.assertEqual(result.control_response["manual_joint_backend"], "wireless-joint-position")
        self.assertNotAlmostEqual(robot.joint_positions["idx01_body_joint1"], 0.0)
        self.assertAlmostEqual(robot.joint_positions["idx04_body_joint4"], 0.3)
        self.assertAlmostEqual(robot.joint_positions["idx05_body_joint5"], -0.2)
        self.assertAlmostEqual(robot.joint_positions["idx11_head_joint1"], 0.4)
        self.assertAlmostEqual(robot.joint_positions["idx21_arm_l_joint1"], 0.5)
        self.assertTrue(result.control_response["com_check"])

    def test_gdk_body_shift_forces_planner_with_collision_and_com_check(self):
        context = _FakeContext()
        config = MotionControlConfig(
            motion=JogMotionConfig(
                body_shift_waypoint_x_step_m=0.1,
                body_shift_max_waypoint_joint_delta_rad=10.0,
            )
        )
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            config,
            motion_enabled=True,
        )

        result = service.body_shift_jog(
            BodyShiftCommand(20.0, "mm", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["body_shift_execution"], "planner_joint_position_control_with_com_check")
        self.assertEqual(result.control_response["preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["configured_preset_restore_backend"], "auto")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertTrue(result.control_response["collision_protection"]["env_collision"])
        self.assertTrue(result.control_response["collision_protection"]["self_collision"])
        self.assertTrue(result.control_response["collision_protection"]["com_check"])
        request = context.robot.last_motion_plan_request
        self.assertIsNotNone(request)
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        self.assertTrue(request["enable_com_check"])
        self.assertEqual(context.robot.end_effector_pose_control_calls, 0)
        self.assertEqual(context.robot.waist_servo_calls, [])
        self.assertEqual(context.robot.waist_joint_calls, [])
        action = request["robot_actions"][0]
        self.assertEqual(set(action), {"waist"})
        self.assertEqual(action["waist"]["control_type"], "ABS_JOINT")
        self.assertEqual(len(action["waist"]["action_data"]), len(WAIST_JOINT_NAMES))
        self.assertEqual(action["waist"]["action_data"][3:], [0.0, 0.0])

    def test_body_shift_ignores_global_direct_preset_backend_for_safety(self):
        context = _FakeContext()
        config = MotionControlConfig(
            motion=JogMotionConfig(
                preset_restore_backend="joint-control-request",
                body_shift_waypoint_x_step_m=0.1,
                body_shift_max_waypoint_joint_delta_rad=10.0,
            )
        )
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            config,
            motion_enabled=True,
        )

        result = service.body_shift_jog(
            BodyShiftCommand(20.0, "mm", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["requested_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["configured_preset_restore_backend"], "joint-control-request")
        self.assertEqual(context.robot.call_order, ["motion_plan_request"])
        self.assertIsNone(context.robot.last_joint_control_request)
        request = context.robot.last_motion_plan_request
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        self.assertTrue(request["enable_com_check"])

    def test_waist_turn_jog_dry_run_targets_only_waist_turn_and_restores_arms(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx01_body_joint1"] = -0.1
        robot.joint_positions["idx02_body_joint2"] = 0.2
        robot.joint_positions["idx03_body_joint3"] = -0.3
        robot.joint_positions["idx04_body_joint4"] = 0.1
        robot.joint_positions["idx05_body_joint5"] = -0.2
        robot.joint_positions["idx21_arm_l_joint1"] = 0.5
        robot.joint_positions["idx61_arm_r_joint1"] = -0.4
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)

        result = service.waist_turn_jog(WaistTurnCommand(30.0, "deg", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(set(result.target_joint_positions), set(WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES))
        self.assertAlmostEqual(result.target_joint_positions["idx05_body_joint5"], -0.2 + math.radians(30.0))
        for name in WAIST_JOINT_NAMES[:4]:
            self.assertAlmostEqual(result.target_joint_positions[name], robot.joint_positions[name])
        self.assertAlmostEqual(result.target_joint_positions["idx21_arm_l_joint1"], 0.5)
        self.assertAlmostEqual(result.target_joint_positions["idx61_arm_r_joint1"], -0.4)
        self.assertNotIn("idx11_head_joint1", result.target_joint_positions)

    def test_waist_turn_jog_executes_mock_without_changing_head_or_arm_final_positions(self):
        robot = MockMotionRobotInterface()
        robot.joint_positions["idx05_body_joint5"] = 0.1
        robot.joint_positions["idx11_head_joint1"] = 0.4
        robot.joint_positions["idx21_arm_l_joint1"] = 0.5
        robot.joint_positions["idx61_arm_r_joint1"] = -0.4
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)

        result = service.waist_turn_jog(WaistTurnCommand(-15.0, "deg", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])
        self.assertEqual(robot.wireless_joint_position_commands, [("waist_turn_jog", False)])
        self.assertEqual(result.control_response["manual_joint_backend"], "wireless-joint-position")
        self.assertAlmostEqual(robot.joint_positions["idx05_body_joint5"], 0.1 - math.radians(15.0))
        self.assertAlmostEqual(robot.joint_positions["idx11_head_joint1"], 0.4)
        self.assertAlmostEqual(robot.joint_positions["idx21_arm_l_joint1"], 0.5)
        self.assertAlmostEqual(robot.joint_positions["idx61_arm_r_joint1"], -0.4)
        self.assertTrue(result.control_response["com_check"])
        self.assertEqual(result.control_response["restored_arm_joint_names"], [])
        self.assertEqual(
            set(result.control_response["not_commanded_arm_joint_names"]),
            set(LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES),
        )

    def test_waist_turn_jog_rejects_single_rotation_above_90deg(self):
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig())

        with self.assertRaises(ValueError):
            service.waist_turn_jog(WaistTurnCommand(91.0, "deg", confirm_motion=False))

    def test_waist_turn_jog_clips_target_inside_joint_limit(self):
        robot = MockMotionRobotInterface()
        _, upper = JOINT_LIMITS_RAD["idx05_body_joint5"]
        robot.joint_positions["idx05_body_joint5"] = upper - math.radians(1.0)
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)

        result = service.waist_turn_jog(
            WaistTurnCommand(30.0, "deg", confirm_motion=True, backend="legacy-planner")
        )

        target = result.target_joint_positions["idx05_body_joint5"]
        self.assertLess(target, upper)
        self.assertAlmostEqual(target, upper - 1e-4)
        self.assertTrue(result.control_response["joint_limit_clip"]["clipped"])
        self.assertEqual(result.control_response["joint_limit_clip"]["clip_boundary"], "upper")
        self.assertAlmostEqual(result.target_angle_rad, target)

    def test_gdk_waist_turn_forces_planner_with_collision_com_and_arm_restore_targets(self):
        context = _FakeContext()
        config = MotionControlConfig(motion=JogMotionConfig(preset_restore_backend="joint-control-request"))
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            config,
            motion_enabled=True,
        )

        result = service.waist_turn_jog(
            WaistTurnCommand(30.0, "deg", confirm_motion=True, backend="legacy-planner")
        )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["waist_turn_execution"], "planner_joint_position_control_with_arm_restore")
        self.assertEqual(result.control_response["requested_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["configured_preset_restore_backend"], "joint-control-request")
        self.assertTrue(result.control_response["collision_protection"]["env_collision"])
        self.assertTrue(result.control_response["collision_protection"]["self_collision"])
        self.assertTrue(result.control_response["collision_protection"]["com_check"])
        self.assertEqual(context.robot.end_effector_pose_control_calls, 0)
        self.assertEqual(context.robot.call_order, ["motion_plan_request"])
        self.assertIsNone(context.robot.last_joint_control_request)
        request = context.robot.last_motion_plan_request
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        self.assertTrue(request["enable_com_check"])
        action = request["robot_actions"][0]
        self.assertEqual(set(action), {"waist", "left_arm", "right_arm"})
        self.assertEqual(action["waist"]["control_type"], "ABS_JOINT")
        self.assertEqual(action["left_arm"]["control_type"], "ABS_JOINT")
        self.assertEqual(action["right_arm"]["control_type"], "ABS_JOINT")
        self.assertEqual(len(action["waist"]["action_data"]), len(WAIST_JOINT_NAMES))
        self.assertEqual(len(action["left_arm"]["action_data"]), len(LEFT_ARM_JOINT_NAMES))
        self.assertEqual(len(action["right_arm"]["action_data"]), len(RIGHT_ARM_JOINT_NAMES))
        self.assertAlmostEqual(action["waist"]["action_data"][4], math.radians(30.0))
        self.assertEqual(action["left_arm"]["action_data"], [0.0] * len(LEFT_ARM_JOINT_NAMES))
        self.assertEqual(action["right_arm"]["action_data"], [0.0] * len(RIGHT_ARM_JOINT_NAMES))

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_body_shift_jog_api(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(),
            motion_enabled=False,
        )
        client = TestClient(create_app(service))

        response = client.post(
            "/api/body-shift-jog",
            json={"value": 20.0, "unit": "mm", "confirm_motion": True},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["executed"])
        self.assertEqual(set(payload["target_joint_positions"]), set(BODY_HEIGHT_JOINT_NAMES))
        self.assertGreater(payload["waypoint_count"], 0)

    def test_build_chassis_relative_target_maps_ackermann_and_crab_axes(self):
        ack_forward = build_chassis_relative_target(ChassisJogCommand("ackermann", "x", 0.05, "m"))
        ack_left = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 0.1, "rad"))
        ack_left_deg = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 45.0, "deg"))
        crab_left = build_chassis_relative_target(ChassisJogCommand("crab", "y", 0.05, "m"))

        self.assertEqual(ack_forward["position"]["x"], 0.05)
        self.assertEqual(ack_forward["position"]["y"], 0.0)
        self.assertAlmostEqual(ack_left["orientation_xyzw"]["z"], math.sin(0.05))
        self.assertAlmostEqual(ack_left["orientation_xyzw"]["w"], math.cos(0.05))
        self.assertAlmostEqual(ack_left_deg["orientation_xyzw"]["z"], math.sin(math.pi / 8))
        self.assertAlmostEqual(ack_left_deg["orientation_xyzw"]["w"], math.cos(math.pi / 8))
        self.assertEqual(crab_left["position"]["y"], 0.05)
        with self.assertRaises(ValueError):
            build_chassis_relative_target(ChassisJogCommand("ackermann", "y", 0.05, "m"))
        with self.assertRaises(ValueError):
            build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 0.1, "m"))
        with self.assertRaises(ValueError):
            build_chassis_relative_target(ChassisJogCommand("crab", "x", 1.1, "m"))
        with self.assertRaises(ValueError):
            build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 46.0, "deg"))

    def test_chassis_jog_dry_run_does_not_execute_motion(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=False)
        result = service.chassis_jog(ChassisJogCommand("ackermann", "x", 0.05, "m", confirm_motion=True))

        self.assertFalse(result.executed)
        self.assertEqual(robot.chassis_relative_commands, [])
        self.assertEqual(result.relative_target["position"]["x"], 0.05)

    def test_chassis_jog_executes_mock_when_enabled_and_confirmed(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig(), motion_enabled=True)
        result = service.chassis_jog(ChassisJogCommand("crab", "y", 0.05, "m", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(len(robot.chassis_relative_commands), 1)
        self.assertEqual(robot.chassis_relative_commands[0]["position"]["y"], 0.05)

    def test_relative_move_dds_message_sets_base_link_frame(self):
        target = build_chassis_relative_target(ChassisJogCommand("crab", "x", 0.2, "m"))
        message = build_relative_move_dds_message(target, header_id=6)

        self.assertIn("header: {id: 6}", message)
        self.assertIn('header: { frame_id: "base_link" }', message)
        self.assertIn("position: {x: 0.2, y: 0, z: 0}", message)
        self.assertIn("orientation: {x: 0, y: 0, z: 0, w: 1}", message)

    def test_chassis_twist_pulse_maps_yaw_to_angular_velocity_duration(self):
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", 0.1, "rad"))
        pulse = build_chassis_twist_pulse(
            target,
            MotionControlConfig().motion,
        )

        self.assertEqual(pulse["twist"]["linear"]["x"], 0.0)
        self.assertEqual(pulse["twist"]["linear"]["y"], 0.0)
        self.assertEqual(pulse["twist"]["angular"]["z"], 0.2)
        self.assertAlmostEqual(pulse["duration_s"], 0.5)

    def test_chassis_twist_pulse_maps_crab_lateral_to_linear_y(self):
        target = build_chassis_relative_target(ChassisJogCommand("crab", "y", -0.05, "m"))
        pulse = build_chassis_twist_pulse(target, MotionControlConfig().motion)

        self.assertEqual(pulse["twist"]["linear"]["x"], 0.0)
        self.assertEqual(pulse["twist"]["linear"]["y"], -0.1)
        self.assertEqual(pulse["twist"]["angular"]["z"], 0.0)
        self.assertAlmostEqual(pulse["duration_s"], 0.5)

    def test_gdk_chassis_auto_uses_relative_move_first(self):
        context = _FakeContext()
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        motion = JogMotionConfig()
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", math.radians(5), "rad"))

        response = interface.move_chassis_relative(target, motion)

        self.assertEqual(response["method"], "Pnc.relative_move")
        self.assertEqual(response["actual_chassis_backend"], "relative-move-gdk")
        self.assertEqual(response["requested_chassis_backend"], "auto")
        self.assertEqual(response["auto_backend_order"], ["relative-move-gdk", "relative-move-dds", "twist-pulse"])
        self.assertEqual(context.pnc.relative_move_count, 1)
        self.assertEqual(context.pnc.requested_control_modes, [])
        self.assertEqual(context.pnc.twist_commands, [])

    def test_gdk_chassis_auto_falls_back_to_twist_pulse_when_relative_move_fails(self):
        context = _FakeContext(pnc=_FakeFailingRelativeMovePnc())
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        motion = JogMotionConfig(
            chassis_angular_speed_radps=10.0,
            chassis_twist_rate_hz=1000.0,
            chassis_stop_repeat=2,
        )
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", math.radians(5), "rad"))

        with mock.patch(
            "g2_motion_control_ui.controller._publish_relative_move_request",
            side_effect=RuntimeError("dds relative_move failed"),
        ):
            response = interface.move_chassis_relative(target, motion)

        self.assertEqual(response["method"], "Pnc.move_chassis_twist_pulse")
        self.assertEqual(response["actual_chassis_backend"], "twist-pulse")
        self.assertEqual(response["requested_chassis_backend"], "auto")
        self.assertEqual([attempt["backend"] for attempt in response["fallback_attempts"]], ["relative-move-gdk", "relative-move-dds"])
        self.assertEqual(context.pnc.requested_control_modes, [0])
        self.assertGreater(response["sent_count"], 0)
        self.assertGreaterEqual(response["stop_count"], motion.chassis_stop_repeat)
        self.assertTrue(context.pnc.cancelled_task_ids)
        self.assertEqual(context.pnc.twist_commands[-1]["angular"]["z"], 0.0)

    def test_gdk_chassis_auto_uses_gdk_relative_on_legacy_pnc(self):
        context = _FakeContext(pnc=_FakeLegacyPnc())
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "x", 0.05, "m"))

        response = interface.move_chassis_relative(target, MotionControlConfig().motion)

        self.assertEqual(response["actual_chassis_backend"], "relative-move-gdk")
        self.assertEqual(response["requested_chassis_backend"], "auto")
        self.assertNotIn("fallback_attempts", response)
        self.assertEqual(context.pnc.relative_move_count, 1)

    def test_gdk_chassis_explicit_dds_uses_dds_request_with_task_state(self):
        context = _FakeContext()
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        motion = JogMotionConfig(chassis_backend="relative-move-dds")
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "x", 0.05, "m"))

        with mock.patch(
            "g2_motion_control_ui.controller._publish_relative_move_request",
            return_value={"returncode": 0, "frame": "base_link"},
        ) as published:
            response = interface.move_chassis_relative(target, motion)

        published.assert_called_once_with(target)
        self.assertEqual(response["method"], "dds_pub RelativeMoveRequest")
        self.assertEqual(response["actual_chassis_backend"], "relative-move-dds")
        self.assertEqual(response["frame"], "base_link")
        self.assertEqual(response["dds_response"]["returncode"], 0)
        self.assertEqual(response["task_state_before"]["state"], 0)
        self.assertEqual(response["task_state_after"]["state"], 0)

    def test_explicit_twist_backend_does_not_fallback_when_unavailable(self):
        context = _FakeContext(pnc=_FakeLegacyPnc())
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        motion = JogMotionConfig(chassis_backend="twist-pulse")
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "x", 0.05, "m"))

        with self.assertRaises(ChassisBackendUnavailable):
            interface.move_chassis_relative(target, motion)

    def test_explicit_twist_backend_uses_wheel_align_delay(self):
        context = _FakeContext()
        interface = GDKDeltaEndEffectorPlannerRobotInterface(context)
        motion = JogMotionConfig(
            chassis_backend="twist-pulse",
            chassis_angular_speed_radps=10.0,
            chassis_twist_rate_hz=1000.0,
            chassis_stop_repeat=2,
            chassis_wheel_align_delay_s=0.002,
        )
        target = build_chassis_relative_target(ChassisJogCommand("ackermann", "yaw", math.radians(5), "rad"))

        response = interface.move_chassis_relative(target, motion)

        self.assertEqual(response["actual_chassis_backend"], "twist-pulse")
        self.assertEqual(response["wheel_align_delay_s"], 0.002)
        self.assertGreater(response["align_sent_count"], 0)
        self.assertGreater(response["sent_count"], 0)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_rejects_unknown_video_feed(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        client = TestClient(create_app(MotionControlService(MockMotionRobotInterface(), MotionControlConfig())))
        response = client.get("/video/not-a-feed")
        self.assertEqual(response.status_code, 404)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_auth_token_protects_api_and_video_routes(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(auth_token="secret-token"))
        client = TestClient(create_app(service))

        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/auth/status").json(), {"auth_required": True, "authenticated": False})
        self.assertEqual(client.get("/api/status").status_code, 401)
        self.assertEqual(client.get("/video/not-a-feed").status_code, 401)
        self.assertEqual(client.get("/api/status", headers={"x-auth-token": "secret-token"}).status_code, 200)
        self.assertEqual(client.get("/api/status", headers={"authorization": "Bearer secret-token"}).status_code, 200)
        self.assertEqual(client.post("/api/auth/login", json={"token": "wrong"}).status_code, 401)

        login = client.post("/api/auth/login", json={"token": "secret-token"})

        self.assertEqual(login.status_code, 200)
        self.assertIn("robot_motion_console_auth", login.headers.get("set-cookie", ""))
        self.assertEqual(client.get("/api/status").status_code, 200)
        self.assertEqual(client.get("/api/auth/status").json(), {"auth_required": True, "authenticated": True})
        self.assertEqual(client.get("/video/not-a-feed").status_code, 404)

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_gripper_http_contract_supports_authenticated_automation(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(auth_token="test-token"),
            motion_enabled=True,
        )
        client = TestClient(create_app(service))

        status_url = "/api/status?sections=base,gripper"
        self.assertEqual(client.get(status_url).status_code, 401)
        status_response = client.get(status_url, headers={"x-auth-token": "test-token"})
        self.assertEqual(status_response.status_code, 200)
        status = status_response.json()
        self.assertTrue(status["motion_enabled"])
        capability = status["gripper_control"]["completion_confirmation"]
        self.assertEqual(capability["schema_version"], 1)
        self.assertIn("target", capability["modes"])
        self.assertIn("target_or_stable", capability["modes"])

        command_response = client.post(
            "/api/gripper",
            headers={"x-auth-token": "test-token"},
            json={
                "arm": "left",
                "opening_percent": 65,
                "confirm_motion": True,
                "wait_for_completion": True,
                "completion_mode": "target_or_stable",
                "completion_timeout_s": 2,
            },
        )
        self.assertEqual(command_response.status_code, 200)
        result = command_response.json()
        self.assertTrue(result["executed"])
        self.assertEqual(result["opening_percent"], 65.0)
        self.assertTrue(result["completion"]["confirmed"])
        self.assertEqual(result["completion"]["status"], "succeeded")
        self.assertEqual(result["completion"]["reason"], "target_reached")

    def test_status_sections_only_fetch_requested_robot_data(self):
        robot = MockMotionRobotInterface()
        service = MotionControlService(robot, MotionControlConfig())

        full_status = service.status()
        self.assertIn("current_pose", full_status)
        self.assertIn("current_joint_positions", full_status)
        self.assertIn("current_gripper_positions", full_status)
        self.assertIn("physical_estop_status", full_status)
        self.assertIn("diagnostics", full_status)

        robot.current_pose_calls = 0
        robot.current_joint_positions_calls.clear()
        robot.battery_status_calls = 0
        robot.physical_estop_status_calls = 0
        robot.diagnostics_calls = 0

        base_battery = service.status(sections="base,battery")

        self.assertIn("robot_sn", base_battery)
        self.assertIn("battery_status", base_battery)
        self.assertNotIn("physical_estop_status", base_battery)
        self.assertNotIn("current_pose", base_battery)
        self.assertNotIn("current_joint_positions", base_battery)
        self.assertNotIn("current_gripper_positions", base_battery)
        self.assertNotIn("diagnostics", base_battery)
        self.assertEqual(robot.current_pose_calls, 0)
        self.assertEqual(robot.current_joint_positions_calls, [])
        self.assertEqual(robot.battery_status_calls, 1)
        self.assertEqual(robot.physical_estop_status_calls, 0)
        self.assertEqual(robot.diagnostics_calls, 0)

        robot.current_pose_calls = 0
        robot.current_joint_positions_calls.clear()
        robot.battery_status_calls = 0
        robot.physical_estop_status_calls = 0
        robot.diagnostics_calls = 0

        eef_gripper = service.status(sections="eef_pose,gripper")

        self.assertIn("current_pose", eef_gripper)
        self.assertIn("current_gripper_positions", eef_gripper)
        self.assertNotIn("battery_status", eef_gripper)
        self.assertNotIn("physical_estop_status", eef_gripper)
        self.assertNotIn("diagnostics", eef_gripper)
        self.assertEqual(robot.current_pose_calls, 1)
        self.assertEqual(len(robot.current_joint_positions_calls), 1)
        self.assertEqual(robot.battery_status_calls, 0)
        self.assertEqual(robot.physical_estop_status_calls, 0)
        self.assertEqual(robot.diagnostics_calls, 0)

        robot.current_pose_calls = 0
        robot.current_joint_positions_calls.clear()
        robot.battery_status_calls = 0
        robot.physical_estop_status_calls = 0
        robot.diagnostics_calls = 0

        gripper_status_preflight = service.status(sections="base,gripper")

        self.assertIn("motion_enabled", gripper_status_preflight)
        self.assertIn("gripper_control", gripper_status_preflight)
        self.assertIn("current_gripper_positions", gripper_status_preflight)
        self.assertNotIn("diagnostics", gripper_status_preflight)
        self.assertEqual(robot.current_pose_calls, 0)
        self.assertEqual(len(robot.current_joint_positions_calls), 1)
        self.assertEqual(robot.battery_status_calls, 0)
        self.assertEqual(robot.physical_estop_status_calls, 0)
        self.assertEqual(robot.diagnostics_calls, 0)

        physical_estop_status = service.status(sections="physical_estop")

        self.assertEqual(physical_estop_status["physical_estop_status"]["state"], "ok")
        self.assertEqual(robot.physical_estop_status_calls, 1)

        robot.current_joint_positions_calls.clear()
        joint_status = service.status(sections="joints,body_height,body_shift,waist_turn")

        self.assertIn("current_joint_positions", joint_status)
        self.assertIn("body_height", joint_status)
        self.assertIn("body_shift", joint_status)
        self.assertIn("waist_turn", joint_status)
        self.assertEqual(len(robot.current_joint_positions_calls), 1)

        robot.diagnostics_calls = 0
        diagnostics_status = service.status(sections="diagnostics")

        self.assertIn("diagnostics", diagnostics_status)
        self.assertEqual(robot.diagnostics_calls, 0)

        service._diagnostics_status_cache_expires_at = 0.0
        diagnostics_status = service.status(sections="diagnostics")

        self.assertIn("diagnostics", diagnostics_status)
        self.assertEqual(robot.diagnostics_calls, 1)

    def test_diagnostics_status_cache_coalesces_concurrent_requests(self):
        class BlockingDiagnosticsRobot(MockMotionRobotInterface):
            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()
                self.count_lock = threading.Lock()

            def diagnostics(self) -> dict:
                with self.count_lock:
                    self.diagnostics_calls += 1
                self.started.set()
                self.release.wait(timeout=2.0)
                return build_robot_diagnostics(
                    whole_body_status=self.whole_body_status,
                    upper_body_joint_states={"states": []},
                    chassis_power_state=self.chassis_power_state,
                    chassis_joint_state={"states": []},
                    pnc_task_state=self.pnc_task_state,
                    physical_estop_status=build_physical_estop_status(
                        chest_power_state=self.chest_power_state,
                        power_mode_state=self.power_mode_state,
                    ),
                )

        robot = BlockingDiagnosticsRobot()
        service = MotionControlService(robot, MotionControlConfig())

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(lambda: service.status(sections="diagnostics"))
            self.assertTrue(robot.started.wait(timeout=1.0))
            second = executor.submit(lambda: service.status(sections="diagnostics"))
            time.sleep(0.05)
            robot.release.set()

            self.assertIn("diagnostics", first.result(timeout=1.0))
            self.assertIn("diagnostics", second.result(timeout=1.0))

        self.assertEqual(robot.diagnostics_calls, 1)

    def test_emergency_restart_uses_root_restart_without_motion_unlock(self):
        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(emergency_restart_service="robot-runtime.service"),
            motion_enabled=False,
        )
        completed = types.SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
        with mock.patch("g2_motion_control_ui.controller.os.geteuid", return_value=1000), mock.patch(
            "g2_motion_control_ui.controller.subprocess.run", return_value=completed
        ) as run:
            result = service.emergency_restart_system_service()

        self.assertTrue(result["executed"])
        self.assertEqual(result["service"], "robot-runtime.service")
        self.assertEqual(result["privilege"], "sudo-noninteractive")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["sudo", "-n", "systemctl", "restart", "robot-runtime.service"])
        self.assertEqual(run.call_args.kwargs["timeout"], 10.0)

    def test_emergency_restart_defaults_to_genie_app_service(self):
        service = MotionControlService(MockMotionRobotInterface(), MotionControlConfig(), motion_enabled=False)
        completed = types.SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
        with mock.patch("g2_motion_control_ui.controller.os.geteuid", return_value=0), mock.patch(
            "g2_motion_control_ui.controller.subprocess.run", return_value=completed
        ) as run:
            result = service.emergency_restart_system_service()

        self.assertEqual(result["service"], "genie_app.service")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["systemctl", "restart", "genie_app.service"])

    def test_emergency_restart_reports_restricted_passwordless_sudo_requirement(self):
        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(emergency_restart_service="robot-runtime.service"),
            motion_enabled=False,
        )
        completed = types.SimpleNamespace(returncode=1, stdout="", stderr="sudo: a password is required")
        with mock.patch("g2_motion_control_ui.controller.os.geteuid", return_value=1000), mock.patch(
            "g2_motion_control_ui.controller.subprocess.run", return_value=completed
        ):
            with self.assertRaises(MotionControlError) as raised:
                service.emergency_restart_system_service()

        detail = raised.exception.as_dict()
        self.assertEqual(detail["kind"], "emergency_restart_permission_denied")
        self.assertIn("NOPASSWD", detail["context"]["hint"])
        self.assertIn("systemctl restart robot-runtime.service", detail["context"]["hint"])
        self.assertEqual(
            detail["context"]["command"],
            ["sudo", "-n", "systemctl", "restart", "robot-runtime.service"],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("httpx") is not None,
        "fastapi/httpx not installed",
    )
    def test_emergency_stop_api_is_auth_protected_but_not_motion_locked(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        service = MotionControlService(
            MockMotionRobotInterface(),
            MotionControlConfig(auth_token="secret-token", emergency_restart_service="robot-runtime.service"),
            motion_enabled=False,
        )
        client = TestClient(create_app(service))
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch("g2_motion_control_ui.controller.os.geteuid", return_value=0), mock.patch(
            "g2_motion_control_ui.controller.subprocess.run", return_value=completed
        ) as run:
            self.assertEqual(client.post("/api/emergency-stop").status_code, 401)
            response = client.post("/api/emergency-stop", headers={"x-auth-token": "secret-token"})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["executed"])
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["systemctl", "restart", "robot-runtime.service"])

    def test_auth_token_loads_from_argument_file_or_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            token_path = Path(tmp) / "auth-token"
            token_path.write_text("file-token\n", encoding="utf-8")
            self.assertEqual(_load_auth_token(None, str(token_path)), "file-token")

        with mock.patch.dict("g2_motion_control_ui.cli.os.environ", {AUTH_TOKEN_ENV: "env-token"}, clear=False):
            self.assertEqual(_load_auth_token(None, None), "env-token")
        self.assertEqual(_load_auth_token(" argument-token ", None), "argument-token")

    def test_auth_token_file_fails_loud_when_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaisesRegex(ValueError, "failed to read auth token file"):
                _load_auth_token(None, str(missing))

            empty = Path(tmp) / "empty"
            empty.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "auth token file is empty"):
                _load_auth_token(None, str(empty))

    def test_service_installer_dry_run_provisions_online_emergency_without_credentials(self):
        repo_root = Path(__file__).parents[1]
        installer = repo_root / "tools/install_g2_motion_control_ui_service.sh"
        service_user = "nobody" if os.geteuid() == 0 else subprocess.check_output(["id", "-un"], text=True).strip()
        systemctl_path = Path(shutil.which("systemctl") or "/usr/bin/systemctl").resolve()
        completed = subprocess.run(
            [
                "bash",
                str(installer),
                "--dry-run",
                "--uv-bin",
                "/bin/true",
                "--user",
                service_user,
            ],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, AUTH_TOKEN_ENV: "installer-token-canary"},
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        unit = completed.stdout
        self.assertIn(f"WorkingDirectory={repo_root}", unit)
        self.assertIn("source '/home/agi/app/env.sh'", unit)
        self.assertIn("--host '127.0.0.1'", unit)
        self.assertIn("--enable-motion --host '127.0.0.1'", unit)
        self.assertIn("--auth-token-file '/var/lib/robot-motion-console/robot-motion-console/auth-token'", unit)
        self.assertIn("--emergency-restart-service 'genie_app.service'", unit)
        self.assertIn("# sudoers file: /etc/sudoers.d/robot-motion-console-robot-motion-console", unit)
        self.assertIn(
            f"{service_user} ALL=(root) NOPASSWD: {systemctl_path} restart genie_app.service",
            unit,
        )
        self.assertNotIn("--auth-token ", unit)
        self.assertNotIn("installer-token-canary", unit)
        self.assertNotIn("password", unit)
        self.assertIn("KillMode=control-group", unit)
        self.assertIn("KillSignal=SIGKILL", unit)

    def test_service_installer_restricts_online_emergency_permission_to_selected_service(self):
        repo_root = Path(__file__).parents[1]
        installer = repo_root / "tools/install_g2_motion_control_ui_service.sh"
        service_user = "nobody" if os.geteuid() == 0 else subprocess.check_output(["id", "-un"], text=True).strip()
        systemctl_path = Path(shutil.which("systemctl") or "/usr/bin/systemctl").resolve()
        completed = subprocess.run(
            [
                "bash",
                str(installer),
                "--dry-run",
                "--uv-bin",
                "/bin/true",
                "--user",
                service_user,
                "--emergency-restart-service",
                "robot-runtime.service",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--emergency-restart-service 'robot-runtime.service'", completed.stdout)
        self.assertIn(
            f"{service_user} ALL=(root) NOPASSWD: {systemctl_path} restart robot-runtime.service",
            completed.stdout,
        )
        self.assertNotIn(f"{systemctl_path} restart\n", completed.stdout)

    def test_service_installer_rejects_unsafe_emergency_service_name(self):
        repo_root = Path(__file__).parents[1]
        installer = repo_root / "tools/install_g2_motion_control_ui_service.sh"
        completed = subprocess.run(
            [
                "bash",
                str(installer),
                "--dry-run",
                "--uv-bin",
                "/bin/true",
                "--emergency-restart-service",
                "--no-preserve-root.service",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("invalid emergency restart service name", completed.stderr)

    def test_service_installer_fails_before_install_when_sdk_environment_is_missing(self):
        repo_root = Path(__file__).parents[1]
        installer = repo_root / "tools/install_g2_motion_control_ui_service.sh"
        missing_sdk_env = repo_root / "missing-robot-sdk-env.sh"
        completed = subprocess.run(
            [
                "bash",
                str(installer),
                "--uv-bin",
                "/bin/true",
                "--sdk-env",
                str(missing_sdk_env),
            ],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, AUTH_TOKEN_ENV: "test-token"},
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(f"SDK environment script does not exist: {missing_sdk_env}", completed.stderr)
        self.assertNotIn("requesting sudo authentication", completed.stderr)

    def test_service_installer_can_explicitly_disable_motion(self):
        repo_root = Path(__file__).parents[1]
        installer = repo_root / "tools/install_g2_motion_control_ui_service.sh"
        completed = subprocess.run(
            [
                "bash",
                str(installer),
                "--dry-run",
                "--repo-dir",
                str(repo_root),
                "--uv-bin",
                "/bin/true",
                "--disable-motion",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("--enable-motion", completed.stdout)
        self.assertIn("--host '127.0.0.1'", completed.stdout)

    def test_page_contains_compact_layout_video_grid_and_preset_labels(self):
        html = (Path(__file__).parents[1] / "src/g2_motion_control_ui/server.py").read_text()
        self.assertIn("<title>智元精灵 G2 运动控制台</title>", html)
        self.assertIn('id="consoleTitle">智元精灵 G2 运动控制台</h1>', html)
        self.assertIn('id="authOverlay"', html)
        self.assertIn('"/api/auth/login"', html)
        self.assertIn('"/api/auth/status"', html)
        self.assertIn('<input id="unlock" type="checkbox" onchange="handleUnlockChange()" />', html)
        self.assertIn('grid-template-columns: minmax(360px, 3fr) minmax(0, 7fr)', html)
        self.assertIn('grid-template-columns: repeat(6, minmax(0, 1fr))', html)
        self.assertIn('grid-template-columns: repeat(3, minmax(0, 1fr))', html)
        self.assertNotIn("右侧面板", html)
        self.assertIn("Roll + / -", html)
        self.assertIn("Pitch + / -", html)
        self.assertIn("Yaw + / -", html)
        self.assertNotIn("调整显示 Roll", html)
        self.assertNotIn("调整显示 Pitch", html)
        self.assertNotIn("调整显示 Yaw", html)
        self.assertNotIn("绕 base X 轴", html)
        self.assertNotIn('data-feed-src="/video/head" src="/video/head"', html)
        self.assertNotIn('data-feed-src="/video/left" src="/video/left"', html)
        self.assertNotIn('data-feed-src="/video/right" src="/video/right"', html)
        self.assertIn("let videoFeedEnabled = {head: false, left: false, right: false}", html)
        self.assertIn('id="headVideoToggle"', html)
        self.assertIn('id="leftVideoToggle"', html)
        self.assertIn('id="rightVideoToggle"', html)
        self.assertIn('id="allVideoToggle"', html)

        self.assertIn("关闭全部预览", html)
        self.assertIn("开启全部预览", html)
        self.assertIn('data-feed-src="/video/head"', html)
        self.assertIn('data-feed-src="/video/left"', html)
        self.assertIn('data-feed-src="/video/right"', html)
        self.assertIn('function toggleVideoFeed(feed)', html)
        self.assertIn('function toggleAllVideoFeeds()', html)
        self.assertIn('function setAllVideoFeedsEnabled(enabled)', html)
        self.assertIn('function updateAllVideoToggleButton()', html)
        self.assertIn("setAllVideoFeedsEnabled(false)", html)
        self.assertIn('img.removeAttribute("src")', html)
        self.assertIn('videoDisabledState', html)
        self.assertIn("视频预览 / 诊断", html)
        self.assertIn("function visibleStatusSections()", html)
        self.assertIn("sections=${encodeURIComponent(sections.join(\",\"))}", html)
        self.assertIn("const STATUS_REFRESH_INTERVAL_MS = 2500", html)
        self.assertIn("const DIAGNOSTICS_REFRESH_INTERVAL_MS = 7500", html)
        self.assertIn("let diagnosticsStatusTimer = null", html)
        self.assertIn("function refreshDiagnosticsStatus()", html)
        self.assertIn('fetch("/api/status?sections=diagnostics")', html)
        self.assertIn("function syncStatusTimers()", html)
        self.assertIn('document.addEventListener("visibilitychange"', html)
        self.assertNotIn('sections.add("diagnostics")', html)
        self.assertIn("setRightPaneView('diagnostics')", html)
        self.assertIn('id="diagnosticsView"', html)
        self.assertIn("function updateDiagnostics(diagnostics)", html)
        self.assertIn("updateDiagnostics(payload.diagnostics)", html)
        self.assertIn("diagnosticIssue", html)
        self.assertIn("含义", html)
        self.assertIn("issue.meaning", html)
        self.assertIn('id="diagnosticPhysicalEstop"', html)
        self.assertIn('id="diagnosticPhysicalEstopStatus"', html)
        self.assertIn("function renderPhysicalEstopDiagnostics(group)", html)
        self.assertIn("renderPhysicalEstopDiagnostics(diagnostics && diagnostics.physical_estop)", html)
        self.assertIn("状态码", html)
        self.assertNotIn("字段", html)
        self.assertIn("说明", html)
        self.assertIn("position_deg", html)
        self.assertIn("joint.joint_group", html)
        self.assertIn("lower_limit_deg", html)
        self.assertIn("upper_limit_deg", html)
        self.assertNotIn("motor_position", html)
        self.assertIn("开始录制", html)
        self.assertIn("停止录制", html)
        self.assertIn('id="videoRecordingStatus"', html)
        self.assertIn("/api/video-recording/start", html)
        self.assertIn("/api/video-recording/stop", html)
        self.assertIn("updateVideoRecordingStatus", html)
        self.assertIn('aspect-ratio: 640 / 400', html)
        self.assertIn('aspect-ratio: 1280 / 1056', html)
        self.assertIn('grid-template-columns: repeat(2, minmax(0, 680px))', html)
        self.assertIn('justify-content: center', html)
        self.assertIn('justify-items: center', html)
        self.assertIn('width: 100%', html)
        self.assertIn('max-width: 680px', html)
        self.assertIn('max-width: 820px', html)
        self.assertIn('width="640" height="400"', html)
        self.assertIn('width="1280" height="1056"', html)
        self.assertIn('class="titleRow"', html)
        self.assertIn("运动控制台", html)
        self.assertIn('id="consoleTitle"', html)
        self.assertIn("function updateConsoleTitle(robotSn)", html)
        self.assertIn("updateConsoleTitle(payload.robot_sn)", html)
        self.assertIn('class="titleIdentity"', html)
        self.assertIn('class="titleActions"', html)
        self.assertIn('id="physicalEstopStatusButton"', html)
        self.assertIn("急停未知", html)
        self.assertNotIn("物理急停", html)
        self.assertIn("physicalEstopButton", html)
        self.assertIn("function updatePhysicalEstopStatus(status)", html)
        self.assertIn('rawState === "fault" ? "ok" : rawState', html)
        self.assertIn("updatePhysicalEstopStatus(payload.physical_estop_status)", html)
        self.assertIn('"physical_estop"', html)
        self.assertIn('class="batteryRow"', html)
        self.assertIn('id="batteryStatus"', html)
        self.assertIn("function updateBatteryStatus(status)", html)
        self.assertIn("function batterySocText(battery)", html)
        self.assertIn("function batteryChargingState(battery)", html)
        self.assertIn("function batteryStatusCharging(status, batteries)", html)
        self.assertIn("function appendBatteryLabel(node, battery, statusCharging)", html)
        self.assertIn('function chargePowerLabel(powerW, prefix = "")', html)
        self.assertIn("function durationLabel(hoursValue)", html)
        self.assertIn("function fullTimeLabel(hoursValue)", html)
        self.assertIn("function runtimeLabel(hoursValue)", html)
        self.assertIn('className = "chargingIcon"', html)
        self.assertIn('icon.textContent = "⚡"', html)
        self.assertIn("chargePowerLabel(status.charge_power_w)", html)
        self.assertIn("fullTimeLabel(status.estimated_full_time_h)", html)
        self.assertIn('chargePowerLabel(status.discharge_power_w, "-")', html)
        self.assertIn("runtimeLabel(status.estimated_runtime_h)", html)
        self.assertIn('details.push(power)', html)
        self.assertIn('details.push(`满电 ${fullTime}`)', html)
        self.assertIn('details.push(`续航 ${runtime}`)', html)
        self.assertIn('node.replaceChildren(document.createTextNode("电池 "))', html)
        self.assertIn('node.append(document.createTextNode("/"))', html)
        self.assertIn('node.append(document.createTextNode(`, ${details.join(", ")}`))', html)
        self.assertIn("updateBatteryStatus(payload.battery_status)", html)
        self.assertIn('id="emergencyStopButton"', html)
        self.assertIn("在线急停", html)
        self.assertIn("dangerActionButton", html)
        self.assertIn('"/api/emergency-stop"', html)
        self.assertIn("function emergencyStop()", html)
        self.assertNotIn("确认执行在线急停", html)
        self.assertIn('id="communicationPauseButton"', html)
        self.assertIn("暂停通信", html)
        self.assertIn("恢复通信", html)
        self.assertIn("let robotCommunicationPaused = false", html)
        self.assertIn("function setRefreshStatusTimerEnabled(enabled)", html)
        self.assertIn("function setDiagnosticsStatusTimerEnabled(enabled)", html)
        self.assertIn("function toggleRobotCommunicationPause()", html)
        self.assertIn("setRefreshStatusTimerEnabled(false)", html)
        self.assertIn("setDiagnosticsStatusTimerEnabled(false)", html)
        self.assertIn("setVideoFeedEnabled(feed, false)", html)
        self.assertIn('fetch("/api/video-recording/stop"', html)
        self.assertIn("if (robotCommunicationPaused) return;", html)
        self.assertNotIn('data-emergency-button="true"', html)
        self.assertIn("备份预设", html)
        self.assertIn("恢复备份", html)
        self.assertIn('id="backupRestoreInput"', html)
        self.assertIn("function backupPresets()", html)
        self.assertIn("function restoreBackupFromFile()", html)
        self.assertIn('"/api/backup"', html)
        self.assertIn('"/api/backup/restore"', html)
        self.assertIn("robot_motion_console_backup_", html)
        self.assertIn("恢复备份会追加备份中的自定义姿态", html)
        self.assertIn('class="unlockInline"', html)
        self.assertIn('id="unlock"', html)
        self.assertIn('onchange="handleUnlockChange()"', html)
        self.assertIn("运动解锁", html)
        self.assertIn("function handleUnlockChange()", html)
        self.assertIn("EEF 运动不带环境避障/自避障", html)
        self.assertIn("笛卡尔线性控制", html)
        self.assertIn("状态显示未启用完整 planner 环境避障/自避障", html)
        self.assertIn("避免手臂和底盘发生自碰撞", html)
        self.assertNotIn("高度控制复用关节位置控制链路", html)
        self.assertNotIn('id="motionState"', html)
        self.assertNotIn("server motion enabled", html)
        self.assertNotIn("UI unlock still required", html)
        self.assertIn("保存当前姿态", html)
        self.assertIn('"/api/joint-presets/save"', html)
        self.assertIn('姿态名称不能为空', html)
        self.assertIn("当前 EEF 位姿", html)
        self.assertIn("base_link · RPY deg", html)
        self.assertIn('id="eefX"', html)
        self.assertIn('id="eefRoll"', html)
        self.assertIn('grid-template-columns: repeat(6, minmax(0, 1fr))', html)
        self.assertIn("updateEefPosition(payload)", html)
        self.assertIn("current_pose.translation", html)
        self.assertIn("current_pose.rotation_xyzw", html)
        self.assertIn("quatToRpyRad", html)
        self.assertIn("signedDegreeLabelFromRad", html)
        self.assertIn("EEF 控制链路", html)
        self.assertIn('id="eefControlBackendSelect"', html)
        self.assertIn("直接末端增量控制", html)
        self.assertIn("规划器末端控制", html)
        self.assertIn("笛卡尔线性控制", html)
        self.assertIn("strict-motion-plan", html)
        self.assertIn("eef-delta", html)
        self.assertIn("planner", html)
        self.assertNotIn("unsafe-ee", html)
        self.assertIn("eef_control_backend: eefControlBackend", html)
        self.assertIn("夹爪开合度", html)
        self.assertIn('id="gripperOpeningInput"', html)
        self.assertIn('onchange="queueGripperOpeningSubmit()"', html)
        self.assertIn("sending_gripper_auto", html)
        self.assertIn("executed_gripper_auto", html)
        self.assertIn("function setErrorResult(payload)", html)
        self.assertIn("function confirmUnsafeFallback(payload)", html)
        self.assertIn('"unsafe_fallback_confirmation_required"', html)
        self.assertIn("allow_unsafe_fallback: Boolean(allowUnsafeFallback)", html)
        self.assertIn("cancelled_unsafe_fallback", html)
        self.assertIn("setErrorResult(payload)", html)
        self.assertNotIn('data-gripper-button="true"', html)
        self.assertNotIn("setGripperOpening(", html)
        self.assertIn('"/api/gripper"', html)
        self.assertIn("current_gripper_positions", html)
        self.assertIn("let gripperOpeningSyncedArm = null", html)
        self.assertIn("function syncGripperOpeningFromStatus(payload)", html)
        self.assertIn("syncGripperOpeningFromStatus(payload)", html)
        self.assertIn("关节位置控制", html)
        self.assertIn("手动控制链路", html)
        self.assertIn('id="manualJointBackendSelect"', html)
        self.assertIn("默认关节控制", html)
        self.assertIn("兼容规划器关节控制", html)
        self.assertIn("wireless-joint-position", html)
        self.assertIn("legacy-planner", html)
        self.assertIn("manual_joint_backend: manualJointBackend", html)
        self.assertIn("backend: manualJointBackend", html)
        self.assertIn('"/api/joint-jog"', html)
        self.assertIn("jointGroups", html)
        self.assertIn("idx21_arm_l_joint1", html)
        self.assertIn("底盘控制", html)
        self.assertIn('"/api/chassis-jog"', html)
        self.assertIn("高度控制", html)
        self.assertIn('"/api/body-height-jog"', html)
        self.assertIn("bodyHeightStepSelect", html)
        self.assertIn("高度步长 mm", html)
        self.assertIn("function bodyHeightJog(value, allowUnsafeFallback = false)", html)
        self.assertIn("updateBodyHeightStatus(payload.body_height)", html)
        self.assertIn("data-body-height-button", html)
        self.assertIn("前后控制", html)
        self.assertIn('"/api/body-shift-jog"', html)
        self.assertIn("bodyShiftStepSelect", html)
        self.assertIn("前后步长 mm", html)
        self.assertIn("最大高度漂移 m", html)
        self.assertIn('id="bodyShiftMaxHeightDriftInput"', html)
        self.assertIn("let selectedBodyShiftMaxHeightDrift = 0.08", html)
        self.assertIn("function readBodyShiftMaxHeightDrift()", html)
        self.assertIn("body_shift_max_height_drift_m: selectedBodyShiftMaxHeightDrift", html)
        self.assertIn("max_height_drift_m: readBodyShiftMaxHeightDrift()", html)
        self.assertIn("function bodyShiftJog(value, allowUnsafeFallback = false)", html)
        self.assertIn("updateBodyShiftStatus(payload.body_shift)", html)
        self.assertIn("data-body-shift-button", html)
        self.assertIn("转动控制", html)
        self.assertIn('"/api/waist-turn-jog"', html)
        self.assertIn("waistTurnStepSelect", html)
        self.assertIn("转动步长 deg", html)
        self.assertIn("function waistTurnJog(value, allowUnsafeFallback = false)", html)
        self.assertIn("updateWaistTurnStatus(payload.waist_turn)", html)
        self.assertIn("data-waist-turn-button", html)
        self.assertIn("默认只向腰部关节下发目标", html)
        self.assertIn("stepGrid", html)
        self.assertIn("stepControl", html)
        self.assertIn("addCustomStep('linear')", html)
        self.assertIn("deleteCurrentStep('linear')", html)
        self.assertIn("addCustomStep('angular')", html)
        self.assertIn("deleteCurrentStep('angular')", html)
        self.assertIn("addCustomStep('bodyHeight')", html)
        self.assertIn("deleteCurrentStep('bodyHeight')", html)
        self.assertIn("addCustomStep('bodyShift')", html)
        self.assertIn("deleteCurrentStep('bodyShift')", html)
        self.assertIn("addCustomStep('waistTurn')", html)
        self.assertIn("deleteCurrentStep('waistTurn')", html)
        self.assertIn("addCustomStep('chassisDistance')", html)
        self.assertIn("deleteCurrentStep('chassisDistance')", html)
        self.assertIn("addCustomStep('chassisYaw')", html)
        self.assertIn("deleteCurrentStep('chassisYaw')", html)
        self.assertIn("function deleteCurrentStep(kind)", html)
        self.assertIn("最多保存 ${maxCount} 个档位", html)
        self.assertIn('grid-template-columns: repeat(auto-fit, minmax(140px, 1fr))', html)
        self.assertIn("presetRow", html)
        self.assertIn('grid-template-columns: minmax(96px, 1fr) auto auto auto auto', html)
        self.assertIn("presetSelectField", html)
        self.assertIn("savePresetButton", html)
        self.assertIn("deletePresetButton", html)
        self.assertIn("/api/joint-presets/${encodeURIComponent(preset.name)}", html)
        self.assertIn("底盘平移步长 m", html)
        self.assertIn("底盘转向步长 deg", html)
        self.assertIn("chassisDistanceStepSelect", html)
        self.assertIn("chassisYawStepSelect", html)
        self.assertIn("轮子预对齐 s", html)
        self.assertIn('id="chassisWheelAlignDelayInput"', html)
        self.assertIn("let selectedChassisWheelAlignDelay = 0", html)
        self.assertIn("function readChassisWheelAlignDelay()", html)
        self.assertIn("chassis_wheel_align_delay_s: selectedChassisWheelAlignDelay", html)
        self.assertIn("let stepConfig = null", html)
        self.assertIn("function applyStepConfig(config)", html)
        self.assertIn("applyStepConfig(payload.step_config)", html)
        self.assertIn("function optionsOrRuntimeDefault(values, name", html)
        self.assertIn('max: stepMax("linear")', html)
        self.assertIn('max: stepMax("angular")', html)
        self.assertIn('max: stepMax("body_height")', html)
        self.assertIn('max: stepMax("body_shift")', html)
        self.assertIn('max: stepMax("waist_turn")', html)
        self.assertIn('max: stepMax("chassis_distance")', html)
        self.assertIn('max: stepMax("chassis_yaw")', html)
        self.assertIn("await refreshStatus();\n  await loadPreferences();", html)
        self.assertNotIn("const maxAngularDeg", html)
        self.assertNotIn("max: 100", html)
        self.assertNotIn("max: 0.5", html)
        self.assertNotIn("max: 45", html)
        self.assertNotIn("最多保存 6 个档位", html)
        self.assertIn("function normalizeChassisYawOptions(values)", html)
        self.assertIn("function integerDegree(value)", html)
        self.assertIn("必须是整数", html)
        self.assertIn("chassisDefs", html)
        self.assertIn("ackermann", html)
        self.assertIn("crab", html)
        self.assertIn('["yaw", "转向", "yaw", "deg", [["左转", 1], ["右转", -1]]]', html)
        self.assertIn('["y", "左右蟹行", "distance", "m", [["左移", 1], ["右移", -1]]]', html)
        self.assertNotIn("底盘 scale", html)
        self.assertNotIn('unit: "scale"', html)
        self.assertNotIn('id="includeHead"', html)
        self.assertNotIn('document.getElementById("includeHead")', html)
        self.assertIn('include_head: true', html)
        self.assertIn('"initial_pose.stand": "完全站立"', html)
        self.assertIn('"initial_pose.kneel": "完全蹲下"', html)
        self.assertIn('"initial_pose.standard": "标准姿态"', html)
        self.assertNotIn("dangerousPresetNames", html)
        self.assertIn("function jointPresetRestoreWarning(preset)", html)
        self.assertIn("恢复上半身预设", html)
        self.assertIn("内部名称", html)
        self.assertIn("该操作会恢复上半身预设姿态，并包含头部目标。", html)
        self.assertIn("恢复过程中可能产生躯干、双臂和头部运动。", html)
        self.assertIn("window.confirm(jointPresetRestoreWarning(preset))", html)
        self.assertIn('return lines.join("\\\\n");', html)
        self.assertIn("cancelled_joint_preset_restore", html)
        self.assertIn("preset_display_name", html)
        self.assertNotIn("该姿态来自", html)

    def test_public_descriptions_identify_agibot_genie_g2(self):
        repo_root = Path(__file__).parents[1]
        for path in (
            "README.md",
            "docs/MOTION_CONTROL_UI.md",
            "src/g2_motion_control_ui/README.md",
        ):
            description = (repo_root / path).read_text(encoding="utf-8")
            self.assertIn("智元精灵 G2", description, path)

        metadata = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        installer = (repo_root / "tools/install_g2_motion_control_ui_service.sh").read_text(encoding="utf-8")
        self.assertIn("AgiBot Genie G2", metadata)
        self.assertIn("AgiBot Genie G2", installer)

    def test_public_entrypoint_uses_motion_control_name(self):
        pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
        cli = (Path(__file__).parents[1] / "src/g2_motion_control_ui/cli.py").read_text()
        self.assertIn('g2-motion-control-ui = "g2_motion_control_ui.cli:main"', pyproject)
        self.assertIn('"eef-delta"', cli)
        self.assertIn('"planner"', cli)
        self.assertNotIn('"unsafe-ee"', cli)
        self.assertIn('"strict-motion-plan"', cli)
        self.assertIn('default="eef-delta"', cli)
        self.assertIn("--chassis-backend", cli)
        self.assertIn('"twist-pulse"', cli)
        self.assertIn('"relative-move-gdk"', cli)
        self.assertIn('"relative-move-dds"', cli)
        self.assertIn("--chassis-linear-speed-mps", cli)
        self.assertIn("--chassis-angular-speed-radps", cli)
        self.assertIn("--chassis-wheel-align-delay-s", cli)
        self.assertIn("--max-single-rotation-deg", cli)
        self.assertIn("--max-chassis-yaw-deg", cli)
        self.assertIn("--linear-presets-mm", cli)
        self.assertIn("--angular-presets-deg", cli)
        self.assertIn("--body-height-presets-mm", cli)
        self.assertIn("--body-shift-presets-mm", cli)
        self.assertIn("--waist-turn-max-single-rotation-deg", cli)
        self.assertIn("--waist-turn-presets-deg", cli)
        self.assertIn("--chassis-distance-presets-m", cli)
        self.assertIn("--chassis-yaw-presets-deg", cli)
        self.assertNotIn("--max-single-rotation-rad", cli)
        self.assertNotIn("--max-chassis-yaw-rad", cli)
        self.assertIn("--body-height-max-single-step-m", cli)
        self.assertIn("--body-height-waypoint-height-step-m", cli)
        self.assertIn("--body-height-max-waypoint-joint-delta-rad", cli)
        self.assertNotIn("--body-height-backend", cli)
        self.assertIn("--manual-joint-velocity-radps", cli)
        self.assertIn("--manual-joint-lifetime-margin-s", cli)
        self.assertIn("--manual-joint-min-lifetime-s", cli)
        self.assertIn("--gripper-backend", cli)
        self.assertIn('"move-end-effector-joint"', cli)
        self.assertIn('"joint-servo"', cli)
        self.assertIn('"dds-ee-command"', cli)
        self.assertIn('"dds-joint-servo"', cli)
        self.assertIn('"move-ee-pos"', cli)
        self.assertIn("--gripper-dds-command-duration-s", cli)
        self.assertIn("--battery-capacity-wh", cli)
        self.assertIn("--recording-dir", cli)
        self.assertIn("--recording-fps", cli)
        self.assertIn("--auth-token", cli)
        self.assertIn("--auth-token-file", cli)
        self.assertIn("--robot-identity-path", cli)
        self.assertIn("robot_identity_path=args.robot_identity_path", cli)
        self.assertIn('"strict-motion-plan"', cli)
        self.assertIn("--strict-motion-plan-speed-scale", cli)
        self.assertIn("--strict-motion-plan-response-timeout-s", cli)
        self.assertIn("--strict-motion-plan-position-tolerance-mm", cli)
        self.assertIn("--strict-motion-plan-rotation-tolerance-deg", cli)

    def test_planner_backend_forces_collision_checks(self):
        context = _FakeContext()
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.jog(JogCommand("left", "dz", 1.0, "mm", confirm_motion=True))
        self.assertTrue(result.executed)
        self.assertEqual(result.control_backend, "planner")
        request = context.robot.last_motion_plan_request
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        self.assertFalse(request["enable_com_check"])
        self.assertEqual(request["move_type"], "INTERP_CARTESIAN_SPACE")
        self.assertEqual(request["trajectory_reference_time"], 0.5)
        self.assertNotIn("speed", request)
        self.assertNotIn("acceleration_limit", request)
        self.assertIn("left_arm", request["robot_actions"][0])
        self.assertEqual(request["robot_actions"][0]["left_arm"]["control_type"], "ABS_POSE")

    def test_planner_backend_falls_back_to_speed_signature(self):
        context = _FakeContext(_FakeSpeedPlannerRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        result = service.jog(JogCommand("left", "dz", 1.0, "mm", confirm_motion=True))
        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["signature"], "speed_acceleration_limit")
        request = context.robot.last_motion_plan_request
        self.assertEqual(request["speed"], 0.5)
        self.assertEqual(request["acceleration_limit"], 1.0)
        self.assertNotIn("trajectory_reference_time", request)

    def test_eef_delta_backend_direct_controls_eef_without_planner(self):
        context = _FakeContext()
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
        )

        result = service.jog(JogCommand("left", "dz", 1.0, "mm", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_backend, "eef-delta")
        self.assertEqual(context.robot.last_motion_plan_request, None)
        self.assertGreater(context.robot.end_effector_pose_control_calls, 0)
        self.assertEqual(result.control_response["method"], "end_effector_pose_control")
        self.assertFalse(result.control_response["env_collision"])
        self.assertFalse(result.control_response["self_collision"])
        self.assertEqual(result.control_response["mode"], "base_frame_delta_eef")

    def test_strict_motion_plan_backend_sends_cartesian_linear_motion_control_request(self):
        context = _FakeContext()
        strict_backend = GDKStrictMotionPlanRobotInterface(context)
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            eef_backends={
                "eef-delta": GDKDeltaEndEffectorPlannerRobotInterface(context),
                "planner": GDKMotionPlanRobotInterface(context),
                "strict-motion-plan": strict_backend,
            },
            default_eef_control_backend="strict-motion-plan",
        )

        with _patch_motion_control_pb_modules():
            result = service.jog(JogCommand("left", "dx", 1.0, "mm", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_backend, "strict-motion-plan")
        self.assertEqual(result.control_response["method"], "dds MotionControl control_type=7")
        published = context.gdk.dds.last_publish
        self.assertEqual(published["topic"], "/MotionControlService/MotionControl/request")
        request = published["message"]
        self.assertEqual(request.header.frame_id, "base_link")
        self.assertEqual(request.speed_scale, 0.5)
        self.assertEqual(len(request.retarget_groups), 1)
        group = request.retarget_groups[0]
        self.assertEqual(group.group_id, 2)
        self.assertEqual(group.control_type, 7)
        self.assertEqual(group.frame_id, "base_link")
        self.assertEqual(group.target_frame_names, ["arm_l_end_link"])
        pose = group.target_frame_poses[0]
        self.assertAlmostEqual(pose.position.x, 0.001)
        self.assertAlmostEqual(pose.position.y, 0.0)
        self.assertAlmostEqual(pose.position.z, 0.0)
        self.assertAlmostEqual(pose.orientation.x, 0.0)
        self.assertAlmostEqual(pose.orientation.y, 0.0)
        self.assertAlmostEqual(pose.orientation.z, 0.0)
        self.assertAlmostEqual(pose.orientation.w, 1.0)
        verification = result.control_response["post_execute_verification"]
        self.assertTrue(verification["ok"])
        self.assertIn("y", verification["locked_translation_axis_drift_m"])
        self.assertIn("roll", verification["locked_rpy_axis_drift_rad"])

    def test_strict_motion_plan_backend_rejects_locked_axis_drift(self):
        context = _FakeContext()

        class SequencePoseStrictBackend(GDKStrictMotionPlanRobotInterface):
            def __init__(self, fake_context):
                super().__init__(fake_context)
                self._poses = [
                    Transform3D.identity(),
                    Transform3D.identity(),
                    Transform3D.from_quat([0.001, 0.003, 0.0], [0.0, 0.0, 0.0, 1.0]),
                ]
                self._pose_index = 0

            def current_pose(self, arm):
                del arm
                pose = self._poses[min(self._pose_index, len(self._poses) - 1)]
                self._pose_index += 1
                return pose

        strict_backend = SequencePoseStrictBackend(context)
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            eef_backends={
                "eef-delta": GDKDeltaEndEffectorPlannerRobotInterface(context),
                "planner": GDKMotionPlanRobotInterface(context),
                "strict-motion-plan": strict_backend,
            },
            default_eef_control_backend="strict-motion-plan",
        )

        with _patch_motion_control_pb_modules(), self.assertRaises(MotionControlError) as raised:
            service.jog(JogCommand("left", "dx", 1.0, "mm", confirm_motion=True))

        payload = raised.exception.as_dict()
        self.assertEqual(payload["kind"], "strict_motion_plan_drift_exceeded")
        exceeded = payload["context"]["verification"]["exceeded"]
        self.assertEqual(exceeded[0]["component"], "y")
        self.assertGreater(exceeded[0]["drift_m"], 0.001)

    def test_eef_delta_backend_joint_jog_defaults_to_wireless_terminal_motion_plan(self):
        context = _FakeContext()
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
        )
        fake_request_module = types.ModuleType("genie_msgs_pb.msg.JointPositionRequst_pb2")
        fake_request_module.JointPositionRequst = _FakeJointPositionRequestPb
        fake_response_module = types.ModuleType("genie_msgs_pb.msg.CommonResponse_pb2")
        fake_response_module.CommonResponse = _FakeCommonResponsePb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionRequst_pb2": fake_request_module,
                "genie_msgs_pb.msg.CommonResponse_pb2": fake_response_module,
            },
        ):
            result = service.joint_jog(JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(result.control_backend, "eef-delta")
        self.assertEqual(context.robot.end_effector_pose_control_calls, 0)
        self.assertIsNotNone(context.robot.last_motion_plan_request)
        self.assertEqual(context.robot.last_motion_plan_request["move_type"], "PLAN_JOINT_SPACE")
        self.assertTrue(context.robot.last_motion_plan_request["enable_env_collision"])
        self.assertTrue(context.robot.last_motion_plan_request["enable_self_collision"])
        self.assertTrue(context.robot.last_motion_plan_request["enable_com_check"])
        self.assertEqual(result.control_response["manual_joint_backend"], "wireless-joint-position")
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "terminal-motion-plan")
        self.assertTrue(result.control_response["collision_protection"]["env_collision"])
        self.assertTrue(result.control_response["post_execute_verification"]["ok"])

    def test_wireless_joint_position_requires_confirmation_before_direct_fallback(self):
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
        )

        with self.assertRaises(MotionControlError) as raised:
            service.joint_jog(JointJogCommand("idx21_arm_l_joint1", 5.0, "deg", confirm_motion=True))

        payload = raised.exception.as_dict()
        self.assertEqual(payload["kind"], "unsafe_fallback_confirmation_required")
        context_payload = payload["context"]
        self.assertEqual(context_payload["operation"], "joint_jog")
        self.assertEqual(context_payload["primary_backend"], "terminal-motion-plan")
        self.assertEqual(context_payload["fallback_backends"], ["joint-position-service", "joint-control-request"])
        self.assertEqual(context_payload["attempts"][0]["backend"], "terminal-motion-plan")
        self.assertEqual(context.gdk.dds.joint_position_request_count, 0)
        self.assertIsNone(context.robot.last_joint_control_request)

    def test_wireless_joint_position_allows_direct_fallback_after_confirmation(self):
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
        )

        with _patch_joint_position_pb_modules():
            result = service.joint_jog(
                JointJogCommand(
                    "idx21_arm_l_joint1",
                    5.0,
                    "deg",
                    confirm_motion=True,
                    allow_unsafe_fallback=True,
                )
            )

        self.assertTrue(result.executed)
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "joint-position-service")
        self.assertTrue(result.control_response["unsafe_fallback_confirmed"])
        self.assertEqual(result.control_response["fallback_attempts"][0]["backend"], "terminal-motion-plan")
        self.assertEqual(context.gdk.dds.joint_position_request_count, 1)

    def test_wireless_joint_position_stops_when_primary_backend_feedback_does_not_move(self):
        context = _FakeContext()
        context.robot.apply_motion_plan_request = False
        context.gdk.dds.apply_joint_position_to_robot = False
        context.robot.apply_joint_control_request = False
        service = MotionControlService(
            GDKDeltaEndEffectorPlannerRobotInterface(context),
            MotionControlConfig(
                motion=JogMotionConfig(
                    manual_joint_velocity_radps=10.0,
                    manual_joint_min_lifetime_s=0.1,
                    manual_joint_lifetime_margin_s=0.0,
                )
            ),
            motion_enabled=True,
        )
        fake_request_module = types.ModuleType("genie_msgs_pb.msg.JointPositionRequst_pb2")
        fake_request_module.JointPositionRequst = _FakeJointPositionRequestPb
        fake_response_module = types.ModuleType("genie_msgs_pb.msg.CommonResponse_pb2")
        fake_response_module.CommonResponse = _FakeCommonResponsePb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionRequst_pb2": fake_request_module,
                "genie_msgs_pb.msg.CommonResponse_pb2": fake_response_module,
            },
        ):
            with self.assertRaises(MotionControlError) as raised:
                service.joint_jog(JointJogCommand("idx21_arm_l_joint1", 0.2, "deg", confirm_motion=True))

        payload = raised.exception.as_dict()
        self.assertEqual(payload["kind"], "manual_joint_target_not_reached")
        self.assertEqual(payload["context"]["backend"], "terminal-motion-plan")
        self.assertEqual(payload["context"]["previous_attempts"], [])
        self.assertEqual(
            payload["context"]["backend_order"],
            ["terminal-motion-plan", "joint-position-service", "joint-control-request"],
        )
        self.assertEqual(context.gdk.dds.joint_position_request_count, 0)
        self.assertIsNone(context.robot.last_joint_control_request)
        verification = payload["context"]["verification"]
        self.assertFalse(verification["ok"])
        self.assertLess(verification["joint_tolerances_deg"]["idx21_arm_l_joint1"], 0.2)

    def test_planner_failure_includes_diagnostics(self):
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)

        with self.assertRaises(MotionPlanError) as raised:
            service.jog(JogCommand("left", "dz", 1.0, "mm", confirm_motion=True))

        payload = raised.exception.as_dict()
        self.assertEqual(payload["kind"], "motion_plan_request_failed")
        self.assertEqual(payload["error"], "MotionPlanRequest failed")
        self.assertEqual(payload["context"]["operation"], "eef_jog")
        self.assertEqual(payload["context"]["underlying_error"], "MotionPlanRequest failed")
        self.assertEqual(payload["context"]["arm"]["ee_frame"], "arm_l_end_link")
        self.assertIn("target_pose", payload["context"])
        self.assertIn("delta", payload["context"])
        self.assertIn("whole_body_status", payload["context"]["status_snapshot"])
        self.assertIn("joint_states", payload["context"]["status_snapshot"])

    @unittest.skipUnless(importlib.util.find_spec("fastapi") is not None, "fastapi not installed")
    def test_server_preserves_structured_motion_plan_error(self):
        from fastapi.testclient import TestClient
        from g2_motion_control_ui.server import create_app

        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(GDKMotionPlanRobotInterface(context), MotionControlConfig(), motion_enabled=True)
        client = TestClient(create_app(service))

        response = client.post(
            "/api/jog",
            json={
                "arm": "left",
                "axis": "dz",
                "value": 1.0,
                "unit": "mm",
                "confirm_motion": True,
            },
        )

        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertEqual(detail["kind"], "motion_plan_request_failed")
        self.assertEqual(detail["context"]["operation"], "eef_jog")
        self.assertEqual(detail["context"]["status_snapshot"]["whole_body_status"]["left_arm_error"], 0)

    def test_video_frame_to_jpeg_handles_rgb_numpy_frame(self):
        frame = ImageFrame(np.full((2, 3, 3), [255, 0, 0], dtype=np.uint8), 3, 2, "rgb8", 0)
        jpeg = frame_to_jpeg(frame)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        decoded = _decode_jpeg(jpeg)
        self.assertEqual(decoded.shape[:2], (2, 3))

    def test_video_frame_to_jpeg_handles_gdk_style_jpeg_encoding(self):
        image = Image.fromarray(np.full((3, 2, 3), [0, 255, 0], dtype=np.uint8), mode="RGB")
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG")
        frame = ImageFrame(encoded.getvalue(), 2, 3, _FakeEncoding("kJpeg"), 0)
        jpeg = frame_to_jpeg(frame)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        decoded = _decode_jpeg(jpeg)
        self.assertEqual(decoded.shape[:2], (3, 2))

    def test_joint_preset_library_loads_initial_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "initial_pose.json"
            path.write_text(
                """
{
  "head": {"head_default": [0, 0, 0]},
  "waist": {"waist_default": [0, 0.1, 0, 0, 0]},
  "left_arm": {"left_arm_default": [0, 0, 0, -1, 0, 0, 0]},
  "right_arm": {"right_arm_default": [0, 0, 0, -1, 0, 0, 0]}
}
""".strip()
            )
            library = JointPresetLibrary([path])
            presets = library.list_presets()
            self.assertEqual([preset.name for preset in presets], ["initial_pose.default"])
            self.assertEqual(presets[0].joint_positions["idx02_body_joint2"], 0.1)

    def test_joint_preset_dry_run_does_not_execute(self):
        robot = MockMotionRobotInterface()
        preset = _upper_body_preset("test.zero")
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=False,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        result = service.restore_joint_preset(JointPresetRestoreCommand("test.zero", confirm_motion=True))
        self.assertFalse(result.executed)
        self.assertEqual(robot.joint_preset_commands, [])

    def test_joint_preset_executes_mock_when_enabled_and_confirmed(self):
        robot = MockMotionRobotInterface()
        preset = _upper_body_preset("test.pose", left_j1=0.2)
        service = MotionControlService(
            robot,
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        result = service.restore_joint_preset(JointPresetRestoreCommand("test.pose", confirm_motion=True, include_head=False))
        self.assertTrue(result.executed)
        self.assertEqual(robot.joint_preset_commands, [("test.pose", False)])
        self.assertEqual(robot.joint_positions["idx21_arm_l_joint1"], 0.2)

    def test_planner_joint_preset_uses_abs_joint_and_collision_checks(self):
        preset = _upper_body_preset("test.planner", left_j1=0.1, right_j1=-0.1)
        context = _FakeContext()
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(motion=JogMotionConfig(preset_restore_backend="planner")),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        result = service.restore_joint_preset(JointPresetRestoreCommand("test.planner", confirm_motion=True, include_head=False))
        self.assertTrue(result.executed)
        request = context.robot.last_motion_plan_request
        self.assertEqual(request["move_type"], "INTERP_JOINT_SPACE")
        self.assertTrue(request["enable_env_collision"])
        self.assertTrue(request["enable_self_collision"])
        action = request["robot_actions"][0]
        self.assertEqual(action["left_arm"]["control_type"], "ABS_JOINT")
        self.assertEqual(action["right_arm"]["control_type"], "ABS_JOINT")
        self.assertEqual(action["waist"]["control_type"], "ABS_JOINT")

    def test_planner_joint_preset_moves_head_before_planner(self):
        preset = _upper_body_preset("test.head_first", left_j1=0.1, head_j1=0.2)
        context = _FakeContext()
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(motion=JogMotionConfig(preset_restore_backend="planner")),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        result = service.restore_joint_preset(JointPresetRestoreCommand("test.head_first", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.call_order, ["move_head_joint", "motion_plan_request", "move_head_joint"])
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], 0.2)
        self.assertEqual(result.control_response["head_method"], "move_head_joint")
        self.assertEqual(result.control_response["head_result"], 0)
        self.assertIsNotNone(result.control_response["head_response_before_planner"])
        self.assertIsNotNone(result.control_response["head_response_after_planner"])

    def test_planner_joint_preset_falls_back_to_dds_head_control(self):
        preset = _upper_body_preset("test.head_dds_fallback", left_j1=0.1, head_j1=0.2)
        context = _FakeContext(_FakeFailingHeadGdkRobot())
        config = MotionControlConfig(
            motion=JogMotionConfig(
                head_control_period_s=0.005,
                head_dds_command_duration_s=0.005,
                joint_preset_head_velocity=100.0,
                preset_restore_backend="planner",
            )
        )
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            config,
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        fake_pb_module = types.ModuleType("genie_msgs_pb.msg.JointPositionServo_pb2")
        fake_pb_module.JointPositionServo = _FakeJointPositionServoPb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionServo_pb2": fake_pb_module,
            },
        ):
            result = service.restore_joint_preset(JointPresetRestoreCommand("test.head_dds_fallback", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.call_order, ["move_head_joint", "motion_plan_request"])
        self.assertEqual(result.control_response["head_response"]["actual_head_backend"], "dds-joint-servo")
        self.assertIn("fallback_attempts", result.control_response["head_response_before_planner"])
        self.assertEqual(result.control_response["head_response_after_planner"]["actual_head_backend"], "dds-joint-servo")
        published = context.gdk.dds.last_publish
        self.assertEqual(published["topic"], "/gdk/joint_control")
        self.assertEqual(published["message"].joint_names, list(HEAD_JOINT_NAMES))
        self.assertEqual(published["message"].joint_positions[0], 0.2)

    def test_head_dds_duration_scales_with_target_delta(self):
        preset = JointPreset(
            name="test.head_large_delta",
            label="test.head_large_delta",
            source_path="test",
            joint_positions=dict(zip(HEAD_JOINT_NAMES, [0.5, 0.0, 0.0])),
        )
        context = _FakeContext(_FakeFailingHeadGdkRobot())
        config = MotionControlConfig(
            motion=JogMotionConfig(
                head_control_period_s=0.005,
                head_dds_command_duration_s=0.005,
                joint_preset_head_velocity=10.0,
                preset_restore_backend="planner",
            )
        )
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            config,
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        fake_pb_module = types.ModuleType("genie_msgs_pb.msg.JointPositionServo_pb2")
        fake_pb_module.JointPositionServo = _FakeJointPositionServoPb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionServo_pb2": fake_pb_module,
            },
        ):
            result = service.restore_joint_preset(JointPresetRestoreCommand("test.head_large_delta", confirm_motion=True))

        head_response = result.control_response["head_response"]
        self.assertEqual(head_response["actual_head_backend"], "dds-joint-servo")
        self.assertAlmostEqual(head_response["max_delta_rad"], 0.5)
        self.assertGreater(head_response["duration_s"], head_response["base_duration_s"])
        head_publishes = [item for item in context.gdk.dds.publish_history if item["topic"] == "/gdk/joint_control"]
        self.assertGreaterEqual(len(head_publishes), 2)
        self.assertAlmostEqual(head_publishes[0]["message"].joint_positions[0], 0.0, places=2)
        self.assertAlmostEqual(head_publishes[-1]["message"].joint_positions[0], 0.5, places=6)
        self.assertTrue(head_response["ramped"])

    def test_auto_joint_preset_moves_head_before_successful_planner(self):
        preset = _upper_body_preset("test.auto_head_before_planner", left_j1=0.1, head_j1=0.2)
        context = _FakeContext()
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        result = service.restore_joint_preset(JointPresetRestoreCommand("test.auto_head_before_planner", confirm_motion=True))

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.call_order, ["move_head_joint", "motion_plan_request", "move_head_joint"])
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], 0.2)
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "planner")
        self.assertEqual(result.control_response["head_method"], "move_head_joint")

    def test_planner_joint_preset_attempts_head_when_planner_fails(self):
        preset = _upper_body_preset("test.head_then_fail", left_j1=0.1, head_j1=0.2)
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(motion=JogMotionConfig(preset_restore_backend="planner")),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        with self.assertRaises(MotionPlanError):
            service.restore_joint_preset(JointPresetRestoreCommand("test.head_then_fail", confirm_motion=True))

        self.assertEqual(context.robot.call_order, ["move_head_joint", "motion_plan_request"])
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], 0.2)

    def test_auto_joint_preset_falls_back_to_joint_position_service_when_planner_fails(self):
        preset = _upper_body_preset("test.auto_joint_position", left_j1=0.1, right_j1=-0.1, head_j1=0.2)
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )
        fake_request_module = types.ModuleType("genie_msgs_pb.msg.JointPositionRequst_pb2")
        fake_request_module.JointPositionRequst = _FakeJointPositionRequestPb
        fake_response_module = types.ModuleType("genie_msgs_pb.msg.CommonResponse_pb2")
        fake_response_module.CommonResponse = _FakeCommonResponsePb

        with mock.patch.dict(
            sys.modules,
            {
                "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
                "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
                "genie_msgs_pb.msg.JointPositionRequst_pb2": fake_request_module,
                "genie_msgs_pb.msg.CommonResponse_pb2": fake_response_module,
            },
        ):
            result = service.restore_joint_preset(
                JointPresetRestoreCommand(
                    "test.auto_joint_position",
                    confirm_motion=True,
                    allow_unsafe_fallback=True,
                )
            )

        self.assertTrue(result.executed)
        self.assertEqual(
            context.robot.call_order,
            ["move_head_joint", "motion_plan_request", "motion_plan_request", "move_head_joint"],
        )
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], 0.2)
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "joint-position-service")
        self.assertEqual(result.control_response["requested_preset_restore_backend"], "auto")
        self.assertEqual(result.control_response["head_method"], "move_head_joint")
        self.assertEqual(result.control_response["fallback_attempts"][0]["backend"], "planner")
        self.assertEqual(result.control_response["fallback_attempts"][1]["backend"], "terminal-motion-plan")
        published = context.gdk.dds.last_publish
        self.assertEqual(published["topic"], "/MotionControlService/JointPosition/request")
        message = published["message"]
        self.assertEqual(message.joint_names, list(WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES))
        self.assertNotIn("idx11_head_joint1", message.joint_names)
        self.assertEqual(context.gdk.dds.joint_position_request_count, 1)

    def test_auto_joint_preset_requires_confirmation_before_direct_fallback(self):
        preset = _upper_body_preset("test.auto_needs_confirm", left_j1=0.1, right_j1=-0.1, head_j1=0.2)
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        with self.assertRaises(MotionControlError) as raised:
            service.restore_joint_preset(JointPresetRestoreCommand("test.auto_needs_confirm", confirm_motion=True))

        detail = raised.exception.as_dict()
        self.assertEqual(detail["kind"], "unsafe_fallback_confirmation_required")
        context_payload = detail["context"]
        self.assertEqual(context_payload["operation"], "joint_preset_restore")
        self.assertEqual(context_payload["primary_backend"], "planner -> terminal-motion-plan")
        self.assertEqual(context_payload["fallback_backends"], ["joint-position-service", "joint-control-request"])
        self.assertEqual([attempt["backend"] for attempt in context_payload["attempts"]], ["planner", "terminal-motion-plan"])
        self.assertEqual(context.robot.call_order, ["move_head_joint", "motion_plan_request", "motion_plan_request"])
        self.assertIsNone(context.robot.last_joint_control_request)
        self.assertEqual(context.gdk.dds.joint_position_request_count, 0)

    def test_auto_joint_preset_falls_back_to_gdk_joint_control_when_dds_service_unavailable(self):
        preset = _upper_body_preset("test.auto_gdk_fallback", left_j1=0.1, right_j1=-0.1, head_j1=0.2)
        context = _FakeContext(_FakeFailingPlannerRobot())
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        with mock.patch.dict(sys.modules, {"genie_msgs_pb.msg.JointPositionRequst_pb2": None}):
            result = service.restore_joint_preset(
                JointPresetRestoreCommand(
                    "test.auto_gdk_fallback",
                    confirm_motion=True,
                    allow_unsafe_fallback=True,
                )
            )

        self.assertTrue(result.executed)
        self.assertEqual(
            context.robot.call_order,
            ["move_head_joint", "motion_plan_request", "motion_plan_request", "joint_control_request", "move_head_joint"],
        )
        self.assertEqual(result.control_response["actual_preset_restore_backend"], "joint-control-request")
        self.assertIn("JointPositionRequst protobuf is not available", result.control_response["fallback_attempts"][2]["error"])
        self.assertEqual(context.robot.last_joint_control_request["joint_names"], list(WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES))
        self.assertEqual(context.robot.last_head_joint_request["positions"][0], 0.2)

    def test_planner_joint_preset_skips_head_when_excluded(self):
        preset = _upper_body_preset("test.no_head", left_j1=0.1, head_j1=0.2)
        context = _FakeContext()
        service = MotionControlService(
            GDKMotionPlanRobotInterface(context),
            MotionControlConfig(),
            motion_enabled=True,
            joint_preset_library=_StaticJointPresetLibrary([preset]),
        )

        result = service.restore_joint_preset(
            JointPresetRestoreCommand("test.no_head", confirm_motion=True, include_head=False)
        )

        self.assertTrue(result.executed)
        self.assertEqual(context.robot.call_order, ["motion_plan_request"])
        self.assertIsNone(context.robot.last_head_joint_request)


class _FakeContext:
    def __init__(self, robot=None, pnc=None):
        self.robot = robot if robot is not None else _FakePlannerRobot()
        self.gdk = _FakeGdk()
        self.gdk.dds = _FakeDds(self.robot)
        self.pnc = pnc if pnc is not None else _FakePnc()


class _FakeGdk:
    JointControlReq = None
    JointStates = None
    JointState = None
    JointServoControlReq = None
    EndEffectorPose = None
    EndEffectorControlGroup = None
    Vector3 = None
    Twist = None
    NaviReq = None
    dds = None


class _FakeStamp:
    def __init__(self):
        self.sec = 0
        self.nanosec = 0


class _FakeHeader:
    def __init__(self):
        self.stamp = _FakeStamp()


class _FakeJointPositionServoPb:
    def __init__(self):
        self.header = _FakeHeader()
        self.control_period = 0.0
        self.joint_names = []
        self.joint_positions = []
        self.joint_velocities = []


class _FakeJointPositionRequestPb:
    def __init__(self):
        self.header = _FakeHeader()
        self.lifetime = 0.0
        self.joint_names = []
        self.joint_positions = []
        self.joint_velocities = []
        self.uuid = ""
        self.detail = ""


class _FakeCommonResponsePb:
    def __init__(self):
        self.header = _FakeHeader()
        self.result = 0
        self.uuid = ""
        self.reason = ""


class _FakePointPb:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0


class _FakeQuaternionPb:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.w = 1.0


class _FakePosePb:
    def __init__(self):
        self.position = _FakePointPb()
        self.orientation = _FakeQuaternionPb()


class _FakeRetargetInfoPb:
    GROUP_LEFT_ARM = 2
    GROUP_RIGHT_ARM = 3

    def __init__(self):
        self.group_id = 0
        self.control_type = 0
        self.frame_id = ""
        self.target_frame_names = []
        self.target_frame_poses = []


class _FakeMotionControlRequestPb:
    def __init__(self):
        self.header = _FakeHeader()
        self.retarget_groups = []
        self.speed_scale = 0.0
        self.obj_infos = []
        self.uuid = ""


class _FakeMotionControlResponsePb:
    def __init__(self):
        self.error_code = 0
        self.error_msg = ""
        self.uuid = ""


def _patch_motion_control_pb_modules():
    fake_mc_module = types.ModuleType("mc_msgs_pb.mc_service_pb2")
    fake_mc_module.MotionControlRequest = _FakeMotionControlRequestPb
    fake_mc_module.MotionControlResponse = _FakeMotionControlResponsePb
    fake_retarget_module = types.ModuleType("genie_msgs_pb.msg.RetargetInfo_pb2")
    fake_retarget_module.RetargetInfo = _FakeRetargetInfoPb
    fake_pose_module = types.ModuleType("geometry_msgs_pb.msg.Pose_pb2")
    fake_pose_module.Pose = _FakePosePb
    return mock.patch.dict(
        sys.modules,
        {
            "mc_msgs_pb": types.ModuleType("mc_msgs_pb"),
            "mc_msgs_pb.mc_service_pb2": fake_mc_module,
            "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
            "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
            "genie_msgs_pb.msg.RetargetInfo_pb2": fake_retarget_module,
            "geometry_msgs_pb": types.ModuleType("geometry_msgs_pb"),
            "geometry_msgs_pb.msg": types.ModuleType("geometry_msgs_pb.msg"),
            "geometry_msgs_pb.msg.Pose_pb2": fake_pose_module,
        },
    )


def _patch_joint_position_pb_modules():
    fake_request_module = types.ModuleType("genie_msgs_pb.msg.JointPositionRequst_pb2")
    fake_request_module.JointPositionRequst = _FakeJointPositionRequestPb
    fake_response_module = types.ModuleType("genie_msgs_pb.msg.CommonResponse_pb2")
    fake_response_module.CommonResponse = _FakeCommonResponsePb
    return mock.patch.dict(
        sys.modules,
        {
            "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
            "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
            "genie_msgs_pb.msg.JointPositionRequst_pb2": fake_request_module,
            "genie_msgs_pb.msg.CommonResponse_pb2": fake_response_module,
        },
    )


class _FakeJointStatePb:
    def __init__(self):
        self.header = _FakeHeader()
        self.name = []
        self.position = []
        self.velocity = []
        self.effort = []


class _FakeDdsQos:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _FakeDdsPublisher:
    def __init__(self, owner, topic):
        self.owner = owner
        self.topic = topic

    def publish(self, message):
        self.owner.last_publish = {"topic": self.topic, "message": message}
        self.owner.publish_history.append({"topic": self.topic, "message": message})
        if self.topic == "/MotionControlService/JointPosition/request":
            self.owner.joint_position_request_count += 1
            if not self.owner.auto_respond_joint_position:
                return
            subscriber = self.owner.subscribers.get("/MotionControlService/JointPosition/response")
            if subscriber is None:
                return
            response_type, callback = subscriber
            response = response_type()
            response.uuid = message.uuid
            response.result = self.owner.joint_position_response_result
            response.reason = self.owner.joint_position_response_reason
            if response.result == 0 and self.owner.apply_joint_position_to_robot and self.owner.robot is not None:
                for name, position in zip(message.joint_names, message.joint_positions):
                    self.owner.robot.joint_positions[str(name)] = float(position)
            callback(response, None)
        if self.topic == "/MotionControlService/MotionControl/request":
            self.owner.motion_control_request_count += 1
            if not self.owner.auto_respond_motion_control:
                return
            subscriber = self.owner.subscribers.get("/MotionControlService/MotionControl/response")
            if subscriber is None:
                return
            response_type, callback = subscriber
            response = response_type()
            response.uuid = message.uuid
            response.error_code = self.owner.motion_control_response_error_code
            response.error_msg = self.owner.motion_control_response_error_msg
            callback(response, None)


class _FakeDdsNode:
    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

    def create_publisher(self, topic, message_type, qos):
        self.owner.last_publisher = {"topic": topic, "message_type": message_type, "qos": qos}
        return _FakeDdsPublisher(self.owner, topic)

    def create_subscriber(self, topic, message_type, qos, callback):
        self.owner.last_subscriber = {"topic": topic, "message_type": message_type, "qos": qos}
        self.owner.subscribers[topic] = (message_type, callback)
        return types.SimpleNamespace(topic=topic, message_type=message_type)


class _FakeDds:
    GDKQoS = _FakeDdsQos
    GDKQoSHistory = types.SimpleNamespace(KEEP_LAST="keep-last")
    GDKQoSReliability = types.SimpleNamespace(RELIABLE="reliable")
    GDKQoSDurability = types.SimpleNamespace(VOLATILE="volatile")

    def __init__(self, robot=None):
        self.robot = robot
        self.last_publisher = None
        self.last_publish = None
        self.publish_history = []
        self.last_subscriber = None
        self.subscribers = {}
        self.auto_respond_joint_position = True
        self.apply_joint_position_to_robot = True
        self.joint_position_response_result = 0
        self.joint_position_response_reason = ""
        self.joint_position_request_count = 0
        self.auto_respond_motion_control = True
        self.motion_control_response_error_code = 0
        self.motion_control_response_error_msg = ""
        self.motion_control_request_count = 0

    def Node(self, name):
        return _FakeDdsNode(self, name)


class _FakeNaviReq:
    def __init__(self):
        self.target = _FakeMutablePose()
        self.timestamp_ns = 0


class _FakeTwist:
    def __init__(self):
        self.linear = _FakeVec3(0.0, 0.0, 0.0)
        self.angular = _FakeVec3(0.0, 0.0, 0.0)


class _FakeJointStates:
    def __init__(self):
        self.group = ""
        self.target_type = ""
        self.states = []
        self.nums = 0


class _FakeJointState:
    def __init__(self):
        self.name = ""
        self.position = 0.0


class _FakeJointServoControlReq:
    def __init__(self):
        self.control_period = 0.0
        self.joint_names = []
        self.joint_positions = []
        self.joint_velocities = []


class _FakeJointControlReq:
    def __init__(self):
        self.life_time = 0.0
        self.joint_names = []
        self.joint_positions = []
        self.joint_velocities = []
        self.detail = ""


class _FakeEndEffectorControlGroup:
    kLeftArm = 4
    kRightArm = 8


class _FakeMutablePose:
    def __init__(self):
        self.position = _FakeVec3(0.0, 0.0, 0.0)
        self.orientation = _FakeQuat(0.0, 0.0, 0.0, 1.0)


class _FakeEndEffectorPose:
    def __init__(self):
        self.life_time = 0.0
        self.group = 0
        self.left_end_effector_pose = _FakeMutablePose()
        self.right_end_effector_pose = _FakeMutablePose()


_FakeGdk.JointStates = _FakeJointStates
_FakeGdk.JointState = _FakeJointState
_FakeGdk.JointServoControlReq = _FakeJointServoControlReq
_FakeGdk.JointControlReq = _FakeJointControlReq
_FakeGdk.EndEffectorPose = _FakeEndEffectorPose
_FakeGdk.EndEffectorControlGroup = _FakeEndEffectorControlGroup
_FakeGdk.dds = _FakeDds()


class _FakeEncoding:
    def __init__(self, name):
        self.name = name
        self.value = name

    def __str__(self):
        return self.name


class _FakePlannerRobot:
    def __init__(self):
        self.pose = _FakePose(Transform3D.identity())
        self.last_motion_plan_request = None
        self.last_head_joint_request = None
        self.last_move_ee_pos = None
        self.last_move_end_effector_joint = None
        self.last_joint_servo_control = None
        self.last_joint_control_request = None
        self.last_end_effector_pose_control = None
        self.waist_servo_calls = []
        self.waist_joint_calls = []
        self.end_effector_pose_control_calls = 0
        self.call_order = []
        self.apply_motion_plan_request = True
        self.apply_joint_control_request = True
        self.joint_positions = {
            name: 0.0
            for name in (
                WAIST_JOINT_NAMES
                + HEAD_JOINT_NAMES
                + LEFT_ARM_JOINT_NAMES
                + RIGHT_ARM_JOINT_NAMES
                + ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1")
            )
        }
        self.end_positions = {
            "idx31_gripper_l_inner_joint1": 0.0,
            "idx71_gripper_r_inner_joint1": 0.0,
        }

    def get_motion_control_status(self):
        return _FakeStatus(["arm_l_end_link"], [self.pose])

    def get_whole_body_status(self):
        return {
            "left_arm_error": 0,
            "left_end_error": 0,
            "right_arm_error": 0,
            "right_end_error": 0,
            "waist_error": 0,
            "lift_error": 0,
            "chassis_error": 0,
            "left_arm_estop": False,
            "right_arm_estop": False,
        }

    def get_joint_states(self):
        return {"states": [{"name": name, "motor_position": value} for name, value in self.joint_positions.items()]}

    def get_end_state(self):
        return {
            "left_end_state": {
                "names": ["idx31_gripper_l_inner_joint1"],
                "end_states": [{"position": self.end_positions["idx31_gripper_l_inner_joint1"]}],
            },
            "right_end_state": {
                "names": ["idx71_gripper_r_inner_joint1"],
                "end_states": [{"position": self.end_positions["idx71_gripper_r_inner_joint1"]}],
            },
        }

    def move_head_joint(self, positions, velocities):
        self.call_order.append("move_head_joint")
        self.last_head_joint_request = {"positions": positions, "velocities": velocities}
        for name, position in zip(HEAD_JOINT_NAMES, positions):
            self.joint_positions[str(name)] = float(position)
        return 0

    def motion_plan_request(self, robot_actions, **kwargs):
        self.call_order.append("motion_plan_request")
        self.last_motion_plan_request = {"robot_actions": robot_actions, **kwargs}
        if self.apply_motion_plan_request:
            self._apply_motion_plan_actions(robot_actions)
        return 0

    def _apply_motion_plan_actions(self, robot_actions):
        joint_names_by_group = {
            "waist": WAIST_JOINT_NAMES,
            "left_arm": LEFT_ARM_JOINT_NAMES,
            "right_arm": RIGHT_ARM_JOINT_NAMES,
        }
        for action in robot_actions:
            for group_name, group_action in action.items():
                if group_action.get("control_type") != "ABS_JOINT":
                    continue
                names = joint_names_by_group.get(group_name)
                if names is None:
                    continue
                for name, position in zip(names, group_action.get("action_data", [])):
                    self.joint_positions[str(name)] = float(position)

    def move_ee_pos(self, joint_states):
        self.last_move_ee_pos = joint_states
        for state in joint_states.states:
            self.end_positions[str(state.name)] = float(state.position)
        return 0

    def move_end_effector_joint(self, positions, velocities, group):
        self.last_move_end_effector_joint = {"positions": positions, "velocities": velocities, "group": group}
        if group == "left_tool":
            self.end_positions["idx31_gripper_l_inner_joint1"] = float(positions[0])
        elif group == "right_tool":
            self.end_positions["idx71_gripper_r_inner_joint1"] = float(positions[0])
        return 0

    def joint_servo_control(self, req, enable_low_latency=False):
        self.last_joint_servo_control = {
            "control_period": req.control_period,
            "joint_names": list(req.joint_names),
            "joint_positions": list(req.joint_positions),
            "joint_velocities": list(getattr(req, "joint_velocities", [])),
            "enable_low_latency": enable_low_latency,
        }
        return 0

    def joint_control_request(self, req):
        self.call_order.append("joint_control_request")
        self.last_joint_control_request = {
            "life_time": req.life_time,
            "joint_names": list(req.joint_names),
            "joint_positions": list(req.joint_positions),
            "joint_velocities": list(req.joint_velocities),
            "detail": req.detail,
        }
        if self.apply_joint_control_request:
            for name, position in zip(req.joint_names, req.joint_positions):
                self.joint_positions[str(name)] = float(position)
        return 0

    def move_waist_joint_servo(self, positions, control_period, enable_low_latency=False):
        self.call_order.append("move_waist_joint_servo")
        self.waist_servo_calls.append(
            {
                "positions": list(positions),
                "control_period": control_period,
                "enable_low_latency": enable_low_latency,
            }
        )
        return 0

    def move_waist_joint(self, positions, velocities):
        self.call_order.append("move_waist_joint")
        self.waist_joint_calls.append({"positions": list(positions), "velocities": list(velocities)})
        return 0

    def end_effector_pose_control(self, end_pose):
        self.last_end_effector_pose_control = end_pose
        self.end_effector_pose_control_calls += 1
        return 0


class _FakeNoEndEffectorJointRobot(_FakePlannerRobot):
    def move_end_effector_joint(self, positions, velocities, group):
        raise AttributeError("move_end_effector_joint unavailable")


class _FakeFailingGripperGdkRobot(_FakePlannerRobot):
    def move_end_effector_joint(self, positions, velocities, group):
        raise RuntimeError("Failed to move end effector joint (servo)")

    def joint_servo_control(self, req, enable_low_latency=False):
        raise RuntimeError("JointServoControl failed")

    def move_ee_pos(self, joint_states):
        raise RuntimeError("Failed to move end effector position")


class _FakeFailingHeadGdkRobot(_FakePlannerRobot):
    def move_head_joint(self, positions, velocities):
        self.call_order.append("move_head_joint")
        self.last_head_joint_request = {"positions": positions, "velocities": velocities}
        raise RuntimeError("Failed to move head")


class _FakeSpeedPlannerRobot(_FakePlannerRobot):
    def motion_plan_request(self, robot_actions, **kwargs):
        self.call_order.append("motion_plan_request")
        if "trajectory_reference_time" in kwargs:
            raise TypeError("motion_plan_request(): incompatible function arguments")
        self.last_motion_plan_request = {"robot_actions": robot_actions, **kwargs}
        if self.apply_motion_plan_request:
            self._apply_motion_plan_actions(robot_actions)
        return 0


class _FakeFailingPlannerRobot(_FakePlannerRobot):
    def motion_plan_request(self, robot_actions, **kwargs):
        self.call_order.append("motion_plan_request")
        self.last_motion_plan_request = {"robot_actions": robot_actions, **kwargs}
        raise RuntimeError("MotionPlanRequest failed")


class _FakePnc:
    def __init__(self):
        self.requested_control_modes = []
        self.twist_commands = []
        self.cancelled_task_ids = []
        self.relative_move_count = 0

    def get_task_state(self):
        return _FakePncTaskState()

    def request_chassis_control(self, mode):
        self.requested_control_modes.append(mode)

    def move_chassis(self, twist):
        self.twist_commands.append(
            {
                "linear": {"x": twist.linear.x, "y": twist.linear.y, "z": twist.linear.z},
                "angular": {"x": twist.angular.x, "y": twist.angular.y, "z": twist.angular.z},
            }
        )

    def cancel_task(self, task_id):
        self.cancelled_task_ids.append(task_id)

    def relative_move(self, navi_req):
        self.relative_move_count += 1
        self.last_relative_move = navi_req


class _FakeFailingRelativeMovePnc(_FakePnc):
    def relative_move(self, navi_req):
        self.relative_move_count += 1
        self.last_relative_move = navi_req
        raise RuntimeError("relative_move failed")


class _FakeLegacyPnc:
    def __init__(self):
        self.relative_move_count = 0

    def get_task_state(self):
        return _FakePncTaskState()

    def relative_move(self, navi_req):
        self.relative_move_count += 1
        self.last_relative_move = navi_req


class _FakePncTaskState:
    id = 0
    state = 0
    type = 0
    message = "idle"


class _StaticJointPresetLibrary:
    def __init__(self, presets):
        self._presets = {preset.name: preset for preset in presets}
        self.source_paths = []
        self.errors = {}

    def list_presets(self):
        return list(self._presets.values())

    def get(self, name):
        return self._presets[name]


class _RecordingImageRobot(MockMotionRobotInterface):
    def __init__(self):
        super().__init__()
        self.requested_cameras = []

    def latest_image_for_camera(self, camera_type: str, timeout_ms: float) -> ImageFrame:
        self.requested_cameras.append(camera_type)
        return ImageFrame(b"", 1, 1, "mono8", 0)


class _ColorImageRobot(MockMotionRobotInterface):
    def __init__(self):
        super().__init__()
        self.requested_cameras = []
        self.frame_index = 0

    def latest_image_for_camera(self, camera_type: str, timeout_ms: float) -> ImageFrame:
        self.requested_cameras.append(camera_type)
        self.frame_index += 1
        color = {
            "kHeadColor": [255, 0, 0],
            "kHandLeftColor": [0, 255, 0],
            "kHandRightColor": [0, 0, 255],
        }.get(camera_type, [128, 128, 128])
        data = np.full((4, 6, 3), color, dtype=np.uint8)
        return ImageFrame(data, 6, 4, "rgb8", self.frame_index)


class _FakeVideoEncoder:
    def __init__(self, output_path, fps):
        self.output_path = Path(output_path)
        self.fps = fps
        self.writes = []
        self.closed = False

    def write(self, jpeg: bytes) -> None:
        if self.closed:
            raise RuntimeError("closed")
        self.writes.append(bytes(jpeg))

    def close(self) -> dict:
        self.closed = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(b"".join(self.writes) or b"empty")
        return {"returncode": 0, "fake": True, "writes": len(self.writes), "fps": self.fps}


def _wait_for_recorded_frames(service: MotionControlService, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = service.video_recording_status()
        feeds = status.get("feeds", {})
        if feeds and all(feed.get("frame_count", 0) > 0 for feed in feeds.values()):
            return True
        time.sleep(0.01)
    return False


def _upper_body_preset(
    name: str,
    *,
    left_j1: float = 0.0,
    right_j1: float = 0.0,
    head_j1: float | None = None,
) -> JointPreset:
    positions = {joint_name: 0.0 for joint_name in WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES}
    positions["idx21_arm_l_joint1"] = left_j1
    positions["idx61_arm_r_joint1"] = right_j1
    if head_j1 is not None:
        positions.update({joint_name: 0.0 for joint_name in HEAD_JOINT_NAMES})
        positions["idx11_head_joint1"] = head_j1
    return JointPreset(name=name, label=name, source_path="test", joint_positions=positions)


def _body_height_anchor_library() -> _StaticJointPresetLibrary:
    return _StaticJointPresetLibrary(
        [
            _body_height_anchor_preset("initial_pose.stand", (0.0, 0.0, 0.0)),
            _body_height_anchor_preset(
                "initial_pose.standard",
                (math.radians(-40.0), math.radians(90.0), math.radians(-50.0)),
            ),
            _body_height_anchor_preset(
                "initial_pose.kneel",
                (math.radians(-60.0), math.radians(150.0), math.radians(-90.0)),
            ),
        ]
    )


def _body_height_anchor_preset(name: str, waist_j1_j2_j3: tuple[float, float, float]) -> JointPreset:
    positions = {joint_name: 0.0 for joint_name in UPPER_BODY_JOINT_NAMES}
    positions.update(_body_height_joint_positions(waist_j1_j2_j3))
    return JointPreset(name=name, label=name, source_path="test", joint_positions=positions)


def _body_height_joint_positions(waist_j1_j2_j3: tuple[float, float, float]) -> dict[str, float]:
    return dict(zip(BODY_HEIGHT_JOINT_NAMES, waist_j1_j2_j3))


class _FakeStatus:
    def __init__(self, frame_names, frame_poses):
        self.frame_names = frame_names
        self.frame_poses = frame_poses


class _FakePose:
    def __init__(self, transform: Transform3D):
        quat = transform.as_quat_xyzw()
        self.position = _FakeVec3(*transform.translation.tolist())
        self.orientation = _FakeQuat(*quat.tolist())


class _FakeVec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeQuat:
    def __init__(self, x, y, z, w):
        self.x = x
        self.y = y
        self.z = z
        self.w = w


_FakeGdk.Vector3 = _FakeVec3
_FakeGdk.Twist = _FakeTwist
_FakeGdk.NaviReq = _FakeNaviReq


def _decode_jpeg(jpeg: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpeg)))


if __name__ == "__main__":
    unittest.main()
