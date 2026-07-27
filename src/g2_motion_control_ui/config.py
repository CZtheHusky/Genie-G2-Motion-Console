from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .joint_presets import DEFAULT_JOINT_PRESET_PATHS
from .paths import default_saved_preset_dir
from .preferences import (
    DEFAULT_ANGULAR_PRESETS_DEG,
    DEFAULT_BODY_HEIGHT_PRESETS_MM,
    DEFAULT_BODY_SHIFT_PRESETS_MM,
    DEFAULT_CHASSIS_DISTANCE_PRESETS_M,
    DEFAULT_CHASSIS_YAW_PRESETS_DEG,
    DEFAULT_LINEAR_PRESETS_MM,
    DEFAULT_WAIST_TURN_PRESETS_DEG,
)


ChassisBackend = Literal["auto", "twist-pulse", "relative-move-gdk", "relative-move-dds"]
HeadBackend = Literal["auto", "move-head-joint", "dds-joint-servo"]
PresetRestoreBackend = Literal[
    "auto",
    "planner",
    "terminal-motion-plan",
    "joint-position-service",
    "joint-control-request",
]
GripperBackend = Literal[
    "auto",
    "move-end-effector-joint",
    "joint-servo",
    "move-ee-pos",
    "dds-ee-command",
    "dds-joint-servo",
]
DEFAULT_EMERGENCY_RESTART_SERVICE = "genie_app.service"


@dataclass(frozen=True)
class ArmSpec:
    name: str
    ee_frame: str
    camera_type: str
    control_group: str
    pose_field: str


@dataclass(frozen=True)
class JogMotionConfig:
    rate_hz: float = 50.0
    life_time_s: float = 0.02
    max_step_m: float = 0.002
    max_step_rad: float = 0.035
    max_single_translation_m: float = 0.10
    max_single_rotation_rad: float = math.radians(15.0)
    default_linear_presets_mm: tuple[float, ...] = DEFAULT_LINEAR_PRESETS_MM
    default_angular_presets_deg: tuple[float, ...] = DEFAULT_ANGULAR_PRESETS_DEG
    planner_move_type: str = "INTERP_CARTESIAN_SPACE"
    planner_trajectory_reference_time_s: float = 0.5
    planner_speed: float = 0.5
    planner_timeout_s: float = 10.0
    planner_acceleration_limit: float = 1.0
    strict_motion_plan_speed_scale: float = 0.5
    strict_motion_plan_response_timeout_s: float = 10.0
    strict_motion_plan_position_tolerance_m: float = 0.001
    strict_motion_plan_rotation_tolerance_rad: float = math.radians(0.5)
    joint_preset_move_type: str = "INTERP_JOINT_SPACE"
    joint_preset_trajectory_reference_time_s: float = 1.0
    joint_preset_speed: float = 0.3
    joint_preset_acceleration_limit: float = 0.6
    joint_preset_timeout_s: float = 20.0
    joint_preset_head_velocity: float = 0.2
    preset_restore_backend: PresetRestoreBackend = "auto"
    preset_restore_response_timeout_s: float = 25.0
    manual_joint_velocity_radps: float = 0.10
    manual_joint_lifetime_margin_s: float = 1.0
    manual_joint_min_lifetime_s: float = 1.0
    head_backend: HeadBackend = "auto"
    head_control_period_s: float = 0.02
    head_dds_command_duration_s: float = 1.2
    head_dds_topic: str = "/gdk/joint_control"
    max_chassis_translation_m: float = 1.0
    max_chassis_yaw_rad: float = math.radians(45.0)
    default_chassis_distance_presets_m: tuple[float, ...] = DEFAULT_CHASSIS_DISTANCE_PRESETS_M
    default_chassis_yaw_presets_deg: tuple[float, ...] = DEFAULT_CHASSIS_YAW_PRESETS_DEG
    chassis_backend: ChassisBackend = "auto"
    chassis_linear_speed_mps: float = 0.10
    chassis_angular_speed_radps: float = 0.20
    chassis_twist_rate_hz: float = 50.0
    chassis_stop_repeat: int = 3
    chassis_wheel_align_delay_s: float = 0.0
    body_height_max_single_step_m: float = 0.10
    default_body_height_presets_mm: tuple[float, ...] = DEFAULT_BODY_HEIGHT_PRESETS_MM
    body_height_waypoint_height_step_m: float = 0.005
    body_height_max_waypoint_joint_delta_rad: float = 0.003
    body_height_curve_tolerance_rad: float = 0.08
    body_shift_max_single_step_m: float = 0.10
    default_body_shift_presets_mm: tuple[float, ...] = DEFAULT_BODY_SHIFT_PRESETS_MM
    body_shift_waypoint_x_step_m: float = 0.005
    body_shift_max_waypoint_joint_delta_rad: float = 0.003
    body_shift_upright_tolerance_rad: float = 0.08
    body_shift_max_height_drift_m: float = 1.0
    waist_turn_max_single_rotation_rad: float = math.radians(90.0)
    default_waist_turn_presets_deg: tuple[float, ...] = DEFAULT_WAIST_TURN_PRESETS_DEG
    gripper_backend: GripperBackend = "auto"
    gripper_velocity_radps: float = 0.0
    gripper_control_period_s: float = 0.02
    gripper_dds_command_duration_s: float = 1.0
    recording_fps: float = 12.5


@dataclass(frozen=True)
class MotionControlConfig:
    left: ArmSpec = ArmSpec(
        name="left",
        ee_frame="arm_l_end_link",
        camera_type="kHandLeftColor",
        control_group="kLeftArm",
        pose_field="left_end_effector_pose",
    )
    right: ArmSpec = ArmSpec(
        name="right",
        ee_frame="arm_r_end_link",
        camera_type="kHandRightColor",
        control_group="kRightArm",
        pose_field="right_end_effector_pose",
    )
    motion: JogMotionConfig = JogMotionConfig()
    camera_timeout_ms: float = 1000.0
    head_camera_type: str = "kHeadColor"
    joint_preset_paths: tuple[str, ...] = DEFAULT_JOINT_PRESET_PATHS
    saved_joint_preset_dir: str | None = str(default_saved_preset_dir())
    recording_dir: str = "recordings"
    auth_token: str | None = None
    emergency_restart_service: str | None = DEFAULT_EMERGENCY_RESTART_SERVICE
    robot_identity_path: str | None = None
    battery_capacity_wh_per_battery: float = 825.6

    def arm(self, name: str) -> ArmSpec:
        normalized = str(name).lower()
        if normalized == "left":
            return self.left
        if normalized == "right":
            return self.right
        raise ValueError(f"unsupported arm: {name}")
