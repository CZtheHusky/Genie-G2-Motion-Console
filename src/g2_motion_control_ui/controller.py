from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Literal
from uuid import uuid4

import numpy as np

from .body_height import (
    BODY_HEIGHT_JOINT_NAMES,
    BodyHeightCurve,
    BodyHeightCurveUnavailable,
    BodyHeightPlan,
)
from .body_shift import BodyShiftPlan, BodyShiftPlanner
from g2_common.gdk_io import GDKContext
from g2_common.geometry import Transform3D, pose_to_transform, transform_from_gdk
from g2_common.vision import ImageFrame

from .config import DEFAULT_EMERGENCY_RESTART_SERVICE, MotionControlConfig, ArmSpec, JogMotionConfig
from .joint_presets import (
    HEAD_JOINT_NAMES,
    JointPreset,
    JointPresetLibrary,
    JOINT_LIMITS_RAD,
    LEFT_ARM_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    UPPER_BODY_JOINT_NAMES,
    WAIST_JOINT_NAMES,
)
from .preferences import (
    EEF_CONTROL_BACKENDS,
    JogPreferences,
    ManualJointBackend,
    EefControlBackend,
    MAX_CHASSIS_WHEEL_ALIGN_DELAY_S,
    MAX_PRESET_COUNT,
    PreferencesStore,
)
from .recording import VideoRecordingManager

ArmName = Literal["left", "right"]
AxisName = Literal["dx", "dy", "dz", "dr", "dp", "dyaw"]
ChassisMode = Literal["ackermann", "crab"]
ChassisAxis = Literal["x", "y", "yaw"]
GripperCompletionMode = Literal["target", "target_or_stable"]

GRIPPER_JOINT_BY_ARM: dict[ArmName, str] = {
    "left": "idx31_gripper_l_inner_joint1",
    "right": "idx71_gripper_r_inner_joint1",
}
GRIPPER_EE_COMMAND_TOPIC_BY_ARM: dict[ArmName, str] = {
    "left": "/wbc/left_ee_command",
    "right": "/wbc/right_ee_command",
}
GRIPPER_TOOL_GROUP_BY_ARM: dict[ArmName, str] = {
    "left": "left_tool",
    "right": "right_tool",
}
GRIPPER_TARGET_TYPE = "omnipicker"
GRIPPER_OPEN_RAD = -0.785
GRIPPER_CLOSED_RAD = 0.0
GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD = 0.03
GRIPPER_COMPLETION_TARGET_SAMPLE_COUNT = 3
GRIPPER_COMPLETION_POLL_S = 0.10
GRIPPER_COMPLETION_STABLE_WINDOW_S = 0.50
GRIPPER_COMPLETION_STABLE_TOLERANCE_RAD = 0.01
GRIPPER_COMPLETION_MIN_MOTION_RAD = 0.02
BACKUP_FORMAT = "robot_motion_console_backup.v1"
BACKUP_FILENAME_PREFIX = "robot_motion_console_backup"
DDS_PUB_PATH_ENV = "ROBOT_MOTION_CONSOLE_DDS_PUB_PATH"
DDS_RELATIVE_MOVE_TOPIC = "/pnc/task_service/relative_move/request"
DDS_RELATIVE_MOVE_TYPE = "pnc_msgs.RelativeMoveRequest"
JOINT_POSITION_SERVICE_REQUEST_TOPIC = "/MotionControlService/JointPosition/request"
JOINT_POSITION_SERVICE_RESPONSE_TOPIC = "/MotionControlService/JointPosition/response"
JOINT_POSITION_SERVICE_SUCCESS = 0
MANUAL_JOINT_VERIFY_TOLERANCE_RAD = math.radians(0.1)
MANUAL_JOINT_VERIFY_MIN_TOLERANCE_RAD = math.radians(0.01)
MANUAL_JOINT_VERIFY_DELTA_FRACTION = 0.25
MANUAL_JOINT_VERIFY_POLL_S = 0.10
MOTION_CONTROL_SERVICE_REQUEST_TOPIC = "/MotionControlService/MotionControl/request"
MOTION_CONTROL_SERVICE_RESPONSE_TOPIC = "/MotionControlService/MotionControl/response"
MOTION_CONTROL_SERVICE_SUCCESS = 0
EMERGENCY_RESTART_SERVICE_ENV = "ROBOT_MOTION_CONSOLE_RESTART_SERVICE"
STRICT_MOTION_CONTROL_TYPE_LINEAR = 7
STRICT_MOTION_CONTROL_FRAME = "base_link"
BODY_HEIGHT_PRESET_RESTORE_BACKEND = "planner"
BODY_SHIFT_PRESET_RESTORE_BACKEND = "planner"
WAIST_TURN_PRESET_RESTORE_BACKEND = "planner"
MANUAL_JOINT_BACKEND_WIRELESS: ManualJointBackend = "wireless-joint-position"
MANUAL_JOINT_BACKEND_LEGACY: ManualJointBackend = "legacy-planner"
WAIST_TURN_JOINT_NAME = WAIST_JOINT_NAMES[4]
WAIST_TURN_ARM_JOINT_NAMES = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
JOINT_LIMIT_CLIP_MARGIN_RAD = 1e-4
TERMINAL_JOINT_MOTION_PLAN_BACKEND = "terminal-motion-plan"
TERMINAL_JOINT_MOVE_TYPE = "PLAN_JOINT_SPACE"
BATTERY_CHARGING_CURRENT_THRESHOLD_A = 0.05
BATTERY_FULL_SOC_THRESHOLD_PERCENT = 99.5
PHYSICAL_ESTOP_CHEST_POWER_TOPIC = "/hal/chest_power_state"
PHYSICAL_ESTOP_POWER_MODE_TOPIC = "/power_manager/power_mode"
POWER_MODE_LABELS = {
    0: "无效",
    1: "休眠",
    2: "全功率",
    3: "低功率",
    4: "换电",
    5: "急停",
}
CHARGE_STATE_LABELS = {
    0: "无效",
    1: "充电",
    2: "放电",
}
DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC = "/hal/chassis_joint_state"
DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC = "/hal/joint_state"
DIAGNOSTIC_HEAD_STATE_TOPIC = "/hal/neck_state"
DIAGNOSTIC_PNC_TASK_STATE_TOPIC = "/pnc/task_state"
DIAGNOSTIC_JOINT_ERROR_CODE_DOC_ENV = "ROBOT_MOTION_CONSOLE_JOINT_ERROR_CODES_MD"
DIAGNOSTIC_ROBOT_FAULT_CODES_JSON_ENV = "ROBOT_MOTION_CONSOLE_FAULT_CODES_JSON"
DIAGNOSTIC_JOINT_STATE_FIELDS = (
    "position",
    "velocity",
    "motor_velocity",
    "motor_current",
    "temperature",
    "voltage",
    "effort",
    "error_code",
    "mode",
    "driver_state",
)
HEAD_STATE_INDEX_TO_JOINT_NAME = (
    "idx11_head_joint1",
    "idx12_head_joint2",
)
HEAD_STATE_JOINT_NAME_ALIASES = {
    "idx11_head_joint1": "idx11_head_joint1",
    "joint_head_yaw": "idx11_head_joint1",
    "head_yaw": "idx11_head_joint1",
    "yaw": "idx11_head_joint1",
    "idx12_head_joint2": "idx12_head_joint2",
    "joint_head_pitch": "idx12_head_joint2",
    "head_pitch": "idx12_head_joint2",
    "pitch": "idx12_head_joint2",
}
PNC_TASK_STATE_LABELS = {
    0: "IDLE",
    1: "STARTING",
    2: "RUNNING",
    3: "PAUSING",
    4: "PAUSED",
    5: "RESUMING",
    6: "CANCELING",
    7: "CANCELED",
    8: "FAIL",
    9: "SUCCESS",
}
PNC_TASK_TYPE_LABELS = {
    0: "IDLE",
    1: "NORMAL_NAVIGATION",
    2: "HIGH_PRECISION_NAVIGATION",
    3: "REMOTE_CONTROL",
    4: "RELATIVE_MOVE",
    5: "PATH_FOLLOW_NAVIGATION",
}
STATUS_SECTIONS = {
    "base",
    "battery",
    "video_recording",
    "eef_pose",
    "gripper",
    "joints",
    "body_height",
    "body_shift",
    "waist_turn",
    "physical_estop",
    "diagnostics",
}
DIAGNOSTICS_STATUS_CACHE_TTL_S = 5.0


class MotionPlanError(RuntimeError):
    def __init__(self, message: str, *, context: dict[str, Any]):
        super().__init__(message)
        self.context = context

    def as_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "kind": "motion_plan_request_failed",
            "context": _jsonable(self.context),
        }


class MotionControlError(RuntimeError):
    def __init__(self, message: str, *, kind: str, context: dict[str, Any]):
        super().__init__(message)
        self.kind = kind
        self.context = context

    def as_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "kind": self.kind,
            "context": _jsonable(self.context),
        }


class ChassisBackendUnavailable(RuntimeError):
    pass


class GripperBackendUnavailable(RuntimeError):
    pass


class HeadBackendUnavailable(RuntimeError):
    pass


class JointPositionServiceBackendUnavailable(RuntimeError):
    pass


class StrictMotionPlanBackendUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class JogCommand:
    arm: ArmName
    axis: AxisName
    value: float
    unit: Literal["mm", "deg"]
    confirm_motion: bool = False


@dataclass(frozen=True)
class JointJogCommand:
    joint_name: str
    value: float
    unit: Literal["deg"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


@dataclass(frozen=True)
class BodyHeightCommand:
    value: float
    unit: Literal["mm"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


@dataclass(frozen=True)
class BodyShiftCommand:
    value: float
    unit: Literal["mm"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    max_height_drift_m: float | None = None
    allow_unsafe_fallback: bool = False


@dataclass(frozen=True)
class WaistTurnCommand:
    value: float
    unit: Literal["deg"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


@dataclass(frozen=True)
class GripperCommand:
    arm: ArmName
    opening_percent: float
    confirm_motion: bool = False
    wait_for_completion: bool = False
    completion_mode: GripperCompletionMode = "target"
    completion_timeout_s: float = 10.0


@dataclass(frozen=True)
class ChassisJogCommand:
    mode: ChassisMode
    axis: ChassisAxis
    value: float
    unit: Literal["m", "rad", "deg"]
    confirm_motion: bool = False


@dataclass(frozen=True)
class JogResult:
    arm: ArmName
    axis: AxisName
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    current_pose: Transform3D
    target_pose: Transform3D
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "axis": self.axis,
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "current_pose": self.current_pose.to_dict(),
            "target_pose": self.target_pose.to_dict(),
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class JointJogResult:
    joint_name: str
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    current_joint_positions: dict[str, float]
    target_joint_positions: dict[str, float]
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "joint_name": self.joint_name,
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "current_joint_positions": self.current_joint_positions,
            "target_joint_positions": self.target_joint_positions,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class BodyHeightResult:
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    current_height_m: float
    target_height_m: float
    min_height_m: float
    max_height_m: float
    current_joint_positions: dict[str, float]
    target_joint_positions: dict[str, float]
    waypoint_count: int
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "current_height_m": self.current_height_m,
            "target_height_m": self.target_height_m,
            "min_height_m": self.min_height_m,
            "max_height_m": self.max_height_m,
            "current_joint_positions": self.current_joint_positions,
            "target_joint_positions": self.target_joint_positions,
            "waypoint_count": self.waypoint_count,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class BodyShiftResult:
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    current_x_m: float
    target_x_m: float
    current_height_m: float
    target_height_m: float
    height_delta_m: float
    max_height_drift_m: float
    current_joint_positions: dict[str, float]
    target_joint_positions: dict[str, float]
    waypoint_count: int
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "current_x_m": self.current_x_m,
            "target_x_m": self.target_x_m,
            "current_height_m": self.current_height_m,
            "target_height_m": self.target_height_m,
            "height_delta_m": self.height_delta_m,
            "max_height_drift_m": self.max_height_drift_m,
            "current_joint_positions": self.current_joint_positions,
            "target_joint_positions": self.target_joint_positions,
            "waypoint_count": self.waypoint_count,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class WaistTurnResult:
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    current_angle_rad: float
    target_angle_rad: float
    current_joint_positions: dict[str, float]
    target_joint_positions: dict[str, float]
    restored_arm_joint_positions: dict[str, float]
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "current_angle_rad": self.current_angle_rad,
            "current_angle_deg": math.degrees(self.current_angle_rad),
            "target_angle_rad": self.target_angle_rad,
            "target_angle_deg": math.degrees(self.target_angle_rad),
            "current_joint_positions": self.current_joint_positions,
            "target_joint_positions": self.target_joint_positions,
            "restored_arm_joint_positions": self.restored_arm_joint_positions,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class GripperResult:
    arm: ArmName
    opening_percent: float
    joint_name: str
    target_position_rad: float
    current_position_rad: float | None
    executed: bool
    motion_enabled: bool
    message: str
    control_backend: str
    control_response: dict[str, Any]
    completion: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "opening_percent": self.opening_percent,
            "joint_name": self.joint_name,
            "target_position_rad": self.target_position_rad,
            "current_position_rad": self.current_position_rad,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
            "completion": self.completion,
        }


@dataclass(frozen=True)
class ChassisJogResult:
    mode: ChassisMode
    axis: ChassisAxis
    value: float
    unit: str
    executed: bool
    motion_enabled: bool
    relative_target: dict[str, dict[str, float]]
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "axis": self.axis,
            "value": self.value,
            "unit": self.unit,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "relative_target": self.relative_target,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


@dataclass(frozen=True)
class JointPresetRestoreCommand:
    preset_name: str
    confirm_motion: bool = False
    include_head: bool = True
    allow_unsafe_fallback: bool = False


@dataclass(frozen=True)
class JointPresetSaveResult:
    preset_name: str
    label: str
    source_path: str
    joint_count: int
    missing_joint_names: list[str]
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset_name": self.preset_name,
            "label": self.label,
            "source_path": self.source_path,
            "joint_count": self.joint_count,
            "missing_joint_names": self.missing_joint_names,
            "message": self.message,
        }


@dataclass(frozen=True)
class JointPresetDeleteResult:
    preset_name: str
    label: str
    source_path: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset_name": self.preset_name,
            "label": self.label,
            "source_path": self.source_path,
            "message": self.message,
        }


@dataclass(frozen=True)
class JointPresetRestoreResult:
    preset_name: str
    executed: bool
    motion_enabled: bool
    include_head: bool
    target_joint_positions: dict[str, float]
    current_joint_positions: dict[str, float]
    max_abs_delta_rad: float
    message: str
    control_backend: str
    control_response: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset_name": self.preset_name,
            "executed": self.executed,
            "motion_enabled": self.motion_enabled,
            "include_head": self.include_head,
            "target_joint_positions": self.target_joint_positions,
            "current_joint_positions": self.current_joint_positions,
            "max_abs_delta_rad": self.max_abs_delta_rad,
            "message": self.message,
            "control_backend": self.control_backend,
            "control_response": self.control_response,
        }


class MotionRobotInterface(ABC):
    @abstractmethod
    def current_pose(self, arm: ArmSpec) -> Transform3D:
        raise NotImplementedError

    @abstractmethod
    def latest_image(self, arm: ArmSpec, timeout_ms: float) -> ImageFrame:
        raise NotImplementedError

    def latest_image_for_camera(self, camera_type: str, timeout_ms: float) -> ImageFrame:
        raise NotImplementedError

    @abstractmethod
    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        raise NotImplementedError

    def current_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        raise NotImplementedError

    def restore_joint_preset(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        enable_com_check: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def move_joint_positions_wireless(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def move_gripper(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def move_chassis_relative(self, target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
        raise NotImplementedError

    def battery_status(self) -> dict[str, Any]:
        raise NotImplementedError

    def physical_estop_status(self) -> dict[str, Any]:
        return build_physical_estop_status(errors={"physical_estop": "not supported by this robot interface"})

    def diagnostics(self) -> dict[str, Any]:
        return build_robot_diagnostics(errors={"diagnostics": "not supported by this robot interface"})

    def check_healthy(self) -> dict[str, Any]:
        return {}

    @property
    def control_backend(self) -> str:
        return "unknown"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {}


class GDKDirectEndEffectorRobotInterface(MotionRobotInterface):
    """Low-level EEF pose control used by the EEF delta backend."""

    def __init__(self, context: GDKContext):
        self.context = context
        self._gripper_dds_node: Any | None = None
        self._gripper_dds_joint_control_publisher_cache: Any | None = None
        self._gripper_dds_ee_command_publishers: dict[ArmName, Any] = {}
        self._gripper_auto_backend_cache: str | None = None
        self._head_dds_joint_control_publishers: dict[str, Any] = {}
        self._head_auto_backend_cache: str | None = None
        self._joint_position_service_dds_node: Any | None = None
        self._joint_position_service_publisher_cache: Any | None = None
        self._joint_position_service_subscriber_cache: Any | None = None
        self._joint_position_service_pending: dict[str, dict[str, Any]] = {}
        self._joint_position_service_lock = threading.Lock()
        self._motion_control_service_dds_node: Any | None = None
        self._motion_control_service_publisher_cache: Any | None = None
        self._motion_control_service_subscriber_cache: Any | None = None
        self._motion_control_service_pending: dict[str, dict[str, Any]] = {}
        self._motion_control_service_lock = threading.Lock()
        self._diagnostics_dds_node: Any | None = None
        self._diagnostics_dds_started = False
        self._diagnostics_samples: dict[str, dict[str, Any]] = {}
        self._diagnostics_sample_times: dict[str, float] = {}
        self._diagnostics_lock = threading.Lock()
        self._physical_estop_dds_node: Any | None = None
        self._physical_estop_dds_started = False
        self._physical_estop_samples: dict[str, dict[str, Any]] = {}
        self._physical_estop_sample_times: dict[str, float] = {}
        self._physical_estop_lock = threading.Lock()

    @property
    def control_backend(self) -> str:
        return "eef-delta"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {
            "env_collision": False,
            "self_collision": False,
            "source": "end_effector_pose_control is documented as no collision detection",
        }

    def check_healthy(self) -> dict[str, Any]:
        status = self.context.robot.get_whole_body_status()
        bad = {
            key: status[key]
            for key in (
                "left_arm_error",
                "left_end_error",
                "right_arm_error",
                "right_end_error",
                "waist_error",
                "lift_error",
                "chassis_error",
            )
            if status.get(key, 0) != 0
        }
        if status.get("left_arm_estop") or status.get("right_arm_estop"):
            bad["arm_estop"] = True
        if bad:
            raise RuntimeError(f"robot not healthy: {bad}")
        return status

    def current_pose(self, arm: ArmSpec) -> Transform3D:
        status = self.context.robot.get_motion_control_status()
        for frame_name, pose in zip(status.frame_names, status.frame_poses):
            if frame_name == arm.ee_frame:
                return pose_to_transform(pose)
        transform, _ = self.context.tf.lookup_transform_latest("base_link", arm.ee_frame)
        return transform_from_gdk(transform)

    def latest_image(self, arm: ArmSpec, timeout_ms: float) -> ImageFrame:
        return self.latest_image_for_camera(arm.camera_type, timeout_ms)

    def latest_image_for_camera(self, camera_type_name: str, timeout_ms: float) -> ImageFrame:
        camera_type = getattr(self.context.gdk.CameraType, camera_type_name)
        image = self.context.camera.get_latest_image(camera_type, timeout_ms)
        if image is None:
            raise RuntimeError(f"no image from {camera_type_name}")
        return ImageFrame(image.data, image.width, image.height, image.encoding, image.timestamp_ns)

    def current_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        states = self.context.robot.get_joint_states()
        by_name: dict[str, float] = {}
        for state in states.get("states", []):
            name = str(state.get("name", ""))
            if not name:
                continue
            by_name[name] = float(state.get("motor_position", state.get("position", 0.0)))
        missing_gripper_names = set(joint_names) & set(GRIPPER_JOINT_BY_ARM.values()) - set(by_name)
        if missing_gripper_names:
            end_state = self.context.robot.get_end_state()
            for side in ("left_end_state", "right_end_state"):
                side_state = end_state.get(side, {})
                for name, state in zip(side_state.get("names", []), side_state.get("end_states", [])):
                    if name in missing_gripper_names:
                        by_name[name] = float(state["position"])
        return {name: by_name[name] for name in joint_names if name in by_name}

    def battery_status(self) -> dict[str, Any]:
        chassis_power_state = self.context.robot.get_chassis_power_state()
        return _battery_status_from_chassis_power_state(chassis_power_state)

    def physical_estop_status(self) -> dict[str, Any]:
        errors: dict[str, str] = {}
        chest_power_state: Any | None = None
        getter = getattr(self.context.robot, "get_chest_power_state", None)
        if callable(getter):
            try:
                chest_power_state = getter()
            except Exception as exc:
                errors["Robot.get_chest_power_state"] = str(exc)
        dds_snapshot = self._physical_estop_dds_snapshot()
        errors.update(dds_snapshot.get("errors", {}))
        if chest_power_state is None:
            chest_power_state = dds_snapshot.get(PHYSICAL_ESTOP_CHEST_POWER_TOPIC)
        else:
            errors.pop(PHYSICAL_ESTOP_CHEST_POWER_TOPIC, None)
        return build_physical_estop_status(
            chest_power_state=chest_power_state,
            power_mode_state=dds_snapshot.get(PHYSICAL_ESTOP_POWER_MODE_TOPIC),
            errors=errors,
            sample_ages_s=dds_snapshot.get("sample_ages_s"),
        )

    def diagnostics(self) -> dict[str, Any]:
        whole_body_status: Any | None = None
        upper_body_joint_states: Any | None = None
        chassis_power_state: Any | None = None
        errors: dict[str, str] = {}
        try:
            whole_body_status = self.context.robot.get_whole_body_status()
        except Exception as exc:
            errors["whole_body"] = str(exc)
        try:
            upper_body_joint_states = self.context.robot.get_joint_states()
        except Exception as exc:
            errors["upper_body_joints"] = str(exc)
        try:
            chassis_power_state = self.context.robot.get_chassis_power_state()
        except Exception as exc:
            errors["chassis_power"] = str(exc)
        dds_snapshot = self._diagnostics_dds_snapshot()
        errors.update(dds_snapshot.get("errors", {}))
        physical_estop_snapshot = self._physical_estop_dds_snapshot()
        physical_estop_status = build_physical_estop_status(
            chest_power_state=physical_estop_snapshot.get(PHYSICAL_ESTOP_CHEST_POWER_TOPIC),
            power_mode_state=physical_estop_snapshot.get(PHYSICAL_ESTOP_POWER_MODE_TOPIC),
            errors=physical_estop_snapshot.get("errors"),
            sample_ages_s=physical_estop_snapshot.get("sample_ages_s"),
        )
        return build_robot_diagnostics(
            whole_body_status=whole_body_status,
            upper_body_joint_states=upper_body_joint_states,
            upper_body_joint_state_dds=dds_snapshot.get(DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC),
            head_state_dds=dds_snapshot.get(DIAGNOSTIC_HEAD_STATE_TOPIC),
            chassis_power_state=chassis_power_state,
            chassis_joint_state=dds_snapshot.get(DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC),
            pnc_task_state=dds_snapshot.get(DIAGNOSTIC_PNC_TASK_STATE_TOPIC),
            physical_estop_status=physical_estop_status,
            errors=errors,
            dds_sample_ages_s=dds_snapshot.get("sample_ages_s"),
        )

    def _diagnostics_dds_snapshot(self) -> dict[str, Any]:
        errors: dict[str, str] = {}
        try:
            from genie_msgs_pb.msg.JointState_pb2 import JointState  # type: ignore
        except Exception as exc:
            return {
                "errors": {"diagnostics_dds": str(exc)},
                "sample_ages_s": {},
            }
        topic_types: list[tuple[str, Any]] = [
            (DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC, JointState),
            (DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC, JointState),
        ]
        try:
            from genie_msgs_pb.msg.HeadState_pb2 import HeadState  # type: ignore

            topic_types.append((DIAGNOSTIC_HEAD_STATE_TOPIC, HeadState))
        except Exception as exc:
            errors[f"{DIAGNOSTIC_HEAD_STATE_TOPIC}_type"] = str(exc)
        try:
            from pnc_msgs_pb.pnc_service_pb2 import TaskState as PncTaskState  # type: ignore

            topic_types.append((DIAGNOSTIC_PNC_TASK_STATE_TOPIC, PncTaskState))
        except Exception as exc:
            errors[f"{DIAGNOSTIC_PNC_TASK_STATE_TOPIC}_type"] = str(exc)
        samples, sample_ages, read_errors = self._read_dds_topics_once(topic_types)
        errors.update(read_errors)
        for topic in (DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC, DIAGNOSTIC_HEAD_STATE_TOPIC):
            if topic not in samples and not any(key.startswith(topic) for key in errors):
                errors[topic] = "no sample received yet"
        samples["errors"] = errors
        samples["sample_ages_s"] = sample_ages
        return samples

    def _physical_estop_dds_snapshot(self) -> dict[str, Any]:
        errors: dict[str, str] = {}
        try:
            from genie_msgs_pb.msg.ChestPowerState_pb2 import ChestPowerState  # type: ignore
        except Exception as exc:
            return {
                "errors": {"physical_estop_dds": str(exc)},
                "sample_ages_s": {},
            }
        topic_types: list[tuple[str, Any]] = [(PHYSICAL_ESTOP_CHEST_POWER_TOPIC, ChestPowerState)]
        try:
            from genie_msgs_pb.msg.PowerMode_pb2 import PowerMode  # type: ignore

            topic_types.append((PHYSICAL_ESTOP_POWER_MODE_TOPIC, PowerMode))
        except Exception as exc:
            errors[f"{PHYSICAL_ESTOP_POWER_MODE_TOPIC}_type"] = str(exc)
        samples, sample_ages, read_errors = self._read_dds_topics_once(topic_types)
        errors.update(read_errors)
        if (
            PHYSICAL_ESTOP_CHEST_POWER_TOPIC not in samples
            and PHYSICAL_ESTOP_POWER_MODE_TOPIC not in samples
            and not any(key.startswith(PHYSICAL_ESTOP_CHEST_POWER_TOPIC) for key in errors)
        ):
            errors[PHYSICAL_ESTOP_CHEST_POWER_TOPIC] = "no sample received yet"
        samples["errors"] = errors
        samples["sample_ages_s"] = sample_ages
        return samples

    def _read_dds_topics_once(
        self,
        topic_types: list[tuple[str, Any]],
        *,
        wait_timeout_s: float = 0.25,
        poll_s: float = 0.02,
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, str]]:
        samples: dict[str, Any] = {}
        sample_ages: dict[str, float] = {}
        errors: dict[str, str] = {}
        try:
            import agibot_gdk as agibot_gdk_internal  # type: ignore
            from agibot_gdk import dds as agibotdds  # type: ignore
        except Exception as exc:
            return samples, sample_ages, {"dds_import": str(exc)}
        try:
            qos = _volatile_best_effort_dds_qos(agibotdds).to_internal_qos()
        except Exception as exc:
            return samples, sample_ages, {"dds_qos": str(exc)}
        for topic, message_type in topic_types:
            try:
                subscriber = agibot_gdk_internal.Subscriber(topic, message_type.DESCRIPTOR.full_name, qos)
                deadline = time.monotonic() + max(0.0, wait_timeout_s)
                payload = None
                while True:
                    payload = subscriber.read_frame_nearest(time.time_ns())
                    if payload is not None and len(payload) > 0:
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(max(0.0, poll_s))
                if payload is None or len(payload) <= 0:
                    continue
                message = message_type()
                message.ParseFromString(bytes(payload))
                samples[topic] = _protobuf_message_to_dict(message)
                sample_ages[topic] = 0.0
            except Exception as exc:
                errors[f"{topic}_read"] = str(exc)
        return samples, sample_ages, errors

    def _ensure_physical_estop_dds(self) -> None:
        with self._physical_estop_lock:
            if self._physical_estop_dds_started:
                return
            self._physical_estop_dds_started = True
        import_errors: dict[str, str] = {}
        try:
            from agibot_gdk import dds as agibotdds  # type: ignore
            from genie_msgs_pb.msg.ChestPowerState_pb2 import ChestPowerState  # type: ignore
        except Exception:
            with self._physical_estop_lock:
                self._physical_estop_dds_started = False
            raise
        try:
            from genie_msgs_pb.msg.PowerMode_pb2 import PowerMode  # type: ignore
        except Exception as exc:
            PowerMode = None
            import_errors[f"{PHYSICAL_ESTOP_POWER_MODE_TOPIC}_type"] = str(exc)

        qos = _volatile_best_effort_dds_qos(agibotdds)
        try:
            node = agibotdds.Node("g2_motion_control_ui_physical_estop")
        except Exception:
            with self._physical_estop_lock:
                self._physical_estop_dds_started = False
            raise
        self._physical_estop_dds_node = node

        def make_callback(topic: str):
            def callback(message: Any, *args: Any) -> None:
                with self._physical_estop_lock:
                    self._physical_estop_samples[topic] = _protobuf_message_to_dict(message)
                    self._physical_estop_sample_times[topic] = time.time()

            return callback

        subscriptions = [(PHYSICAL_ESTOP_CHEST_POWER_TOPIC, ChestPowerState)]
        if PowerMode is not None:
            subscriptions.append((PHYSICAL_ESTOP_POWER_MODE_TOPIC, PowerMode))
        subscription_errors: dict[str, str] = dict(import_errors)
        for topic, message_type in subscriptions:
            try:
                node.create_subscriber(topic, message_type, qos, make_callback(topic))
            except Exception as exc:
                subscription_errors[f"{topic}_subscribe"] = str(exc)
        if subscription_errors:
            with self._physical_estop_lock:
                self._physical_estop_samples["subscription_errors"] = subscription_errors

    def _ensure_diagnostics_dds(self) -> None:
        with self._diagnostics_lock:
            if self._diagnostics_dds_started:
                return
            self._diagnostics_dds_started = True
        import_errors: dict[str, str] = {}
        try:
            from agibot_gdk import dds as agibotdds  # type: ignore
            from genie_msgs_pb.msg.JointState_pb2 import JointState  # type: ignore
        except Exception:
            with self._diagnostics_lock:
                self._diagnostics_dds_started = False
            raise
        try:
            from pnc_msgs_pb.pnc_service_pb2 import TaskState as PncTaskState  # type: ignore
        except Exception as exc:
            PncTaskState = None
            import_errors[f"{DIAGNOSTIC_PNC_TASK_STATE_TOPIC}_type"] = str(exc)
        try:
            from genie_msgs_pb.msg.HeadState_pb2 import HeadState  # type: ignore
        except Exception as exc:
            HeadState = None
            import_errors[f"{DIAGNOSTIC_HEAD_STATE_TOPIC}_type"] = str(exc)

        qos = _volatile_best_effort_dds_qos(agibotdds)
        try:
            node = agibotdds.Node("g2_motion_control_ui_diagnostics")
        except Exception:
            with self._diagnostics_lock:
                self._diagnostics_dds_started = False
            raise
        self._diagnostics_dds_node = node

        def make_callback(topic: str):
            def callback(message: Any, *args: Any) -> None:
                with self._diagnostics_lock:
                    self._diagnostics_samples[topic] = _protobuf_message_to_dict(message)
                    self._diagnostics_sample_times[topic] = time.time()

            return callback

        subscriptions = [
            (DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC, JointState),
            (DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC, JointState),
        ]
        if HeadState is not None:
            subscriptions.append((DIAGNOSTIC_HEAD_STATE_TOPIC, HeadState))
        if PncTaskState is not None:
            subscriptions.append((DIAGNOSTIC_PNC_TASK_STATE_TOPIC, PncTaskState))
        subscription_errors: dict[str, str] = dict(import_errors)
        for topic, message_type in subscriptions:
            try:
                node.create_subscriber(topic, message_type, qos, make_callback(topic))
            except Exception as exc:
                subscription_errors[f"{topic}_subscribe"] = str(exc)
        if subscription_errors:
            with self._diagnostics_lock:
                self._diagnostics_samples["subscription_errors"] = subscription_errors

    def restore_joint_preset(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        enable_com_check: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        response = self._restore_direct_preset_body(
            "joint-control-request",
            preset,
            motion,
        )
        return self._attach_head_preset_response(response, preset, motion, include_head=include_head)

    def move_joint_positions_wireless(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        names = preset.target_joint_names(include_head=include_head)
        if not names:
            raise RuntimeError(f"joint preset has no target joints: {preset.name}")
        manual_motion = replace(
            motion,
            joint_preset_timeout_s=self._manual_joint_lifetime_s(preset, names, motion),
            joint_preset_head_velocity=float(motion.manual_joint_velocity_radps),
        )
        try:
            initial_positions = self.current_joint_positions(names)
        except Exception:
            initial_positions = {}
        groups = preset.grouped_positions()
        body_names = [
            name
            for name in names
            if name not in HEAD_JOINT_NAMES
        ]
        if include_head and groups["head"] and not body_names:
            return self._move_head_joint_positions_wireless(
                preset,
                manual_motion,
                names=names,
                initial_positions=initial_positions,
            )
        attempts: list[dict[str, Any]] = []
        backend_order = (TERMINAL_JOINT_MOTION_PLAN_BACKEND, "joint-position-service", "joint-control-request")
        for backend in backend_order:
            try:
                if backend == TERMINAL_JOINT_MOTION_PLAN_BACKEND:
                    response = self._restore_joint_preset_terminal_motion_plan(
                        preset,
                        manual_motion,
                        include_head=include_head,
                        initial_positions=initial_positions,
                    )
                else:
                    response = self._restore_direct_preset_body(
                        backend,
                        preset,
                        manual_motion,
                        include_head=include_head,
                        initial_positions=initial_positions,
                    )
            except MotionControlError as exc:
                if exc.kind == "manual_joint_target_not_reached":
                    context = dict(exc.context)
                    context["previous_attempts"] = list(attempts)
                    context["backend_order"] = list(backend_order)
                    raise MotionControlError(
                        str(exc),
                        kind=exc.kind,
                        context=context,
                    ) from exc
                attempts.append({"backend": backend, "error": exc.as_dict()})
                if backend == TERMINAL_JOINT_MOTION_PLAN_BACKEND and not allow_unsafe_fallback:
                    raise _unsafe_fallback_confirmation_required(
                        preset=preset,
                        names=names,
                        initial_positions=initial_positions,
                        attempts=attempts,
                        backend_order=backend_order,
                    ) from exc
                continue
            except (JointPositionServiceBackendUnavailable, RuntimeError, TypeError, AttributeError) as exc:
                attempts.append({"backend": backend, "error": _exception_detail(exc)})
                if backend == TERMINAL_JOINT_MOTION_PLAN_BACKEND and not allow_unsafe_fallback:
                    raise _unsafe_fallback_confirmation_required(
                        preset=preset,
                        names=names,
                        initial_positions=initial_positions,
                        attempts=attempts,
                        backend_order=backend_order,
                    ) from exc
                continue
            response["fallback_attempts"] = list(attempts)
            if attempts and backend != TERMINAL_JOINT_MOTION_PLAN_BACKEND:
                response["unsafe_fallback_confirmed"] = bool(allow_unsafe_fallback)
                response["unsafe_fallback_warning"] = (
                    "direct fallback was used after terminal MotionPlan failed; "
                    "this fallback does not expose planner env/self/COM checks"
                )
            response = self._attach_manual_joint_wireless_metadata(response, motion)
            return response
        target_not_reached = any(
            isinstance(attempt.get("error"), dict)
            and attempt["error"].get("kind") == "manual_joint_target_not_reached"
            for attempt in attempts
        )
        raise MotionControlError(
            "manual joint control did not reach target"
            if target_not_reached
            else "manual joint control failed for all direct backends",
            kind="manual_joint_target_not_reached" if target_not_reached else "manual_joint_control_failed",
            context={
                "joint_names": names,
                "target_joint_positions": {name: float(preset.joint_positions[name]) for name in names},
                "initial_joint_positions": dict(initial_positions),
                "attempts": attempts,
                "backend_order": list(backend_order),
            },
        )

    def _move_head_joint_positions_wireless(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        names: list[str],
        initial_positions: dict[str, float],
    ) -> dict[str, Any]:
        groups = preset.grouped_positions()
        try:
            response = self._move_head_positions(groups["head"], motion)
        except (HeadBackendUnavailable, RuntimeError, TypeError, AttributeError) as exc:
            raise MotionControlError(
                "head joint control failed",
                kind="manual_joint_control_failed",
                context={
                    "backend": "head-control",
                    "joint_names": names,
                    "target_joint_positions": {name: float(preset.joint_positions[name]) for name in names},
                    "initial_joint_positions": dict(initial_positions),
                    "underlying_error": _exception_detail(exc),
                },
            ) from exc
        verification = self._wait_for_joint_targets(
            names,
            preset.joint_positions,
            timeout_s=max(float(response.get("duration_s", 0.0)), float(motion.joint_preset_timeout_s)),
            initial_positions=initial_positions,
        )
        response["actual_preset_restore_backend"] = "head-control"
        response["post_execute_verification"] = verification
        if not verification["ok"]:
            raise MotionControlError(
                "head joint control accepted request but target joints did not reach target",
                kind="manual_joint_target_not_reached",
                context={
                    "backend": "head-control",
                    "joint_names": names,
                    "verification": verification,
                    "response": response,
                },
            )
        return self._attach_manual_joint_wireless_metadata(response, motion)

    def _attach_manual_joint_wireless_metadata(
        self,
        response: dict[str, Any],
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        response["manual_joint_backend"] = MANUAL_JOINT_BACKEND_WIRELESS
        response["requested_manual_joint_backend"] = MANUAL_JOINT_BACKEND_WIRELESS
        response["manual_joint_velocity_radps"] = float(motion.manual_joint_velocity_radps)
        response["collision_warning"] = (
            "terminal-style MotionPlan is tried first; direct joint-position fallback does not expose planner collision checks"
        )
        response["collision_protection"] = manual_joint_collision_protection(MANUAL_JOINT_BACKEND_WIRELESS)
        return response

    def _restore_joint_preset_terminal_motion_plan(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        initial_positions: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        groups = preset.grouped_positions()
        action = _joint_preset_planner_action(groups)
        body_target_names = [
            name
            for name in preset.target_joint_names(include_head=include_head)
            if name not in HEAD_JOINT_NAMES
        ]
        if not action:
            response = {
                "backend": self.control_backend,
                "method": "terminal_style_motion_plan_no_body_joints",
                "actual_preset_restore_backend": TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                "move_type": TERMINAL_JOINT_MOVE_TYPE,
                "body_skipped": True,
                "result": 0,
            }
            return self._attach_head_preset_response(response, preset, motion, include_head=include_head)

        speed_scale = float(motion.joint_preset_speed)
        terminal_motion = replace(
            motion,
            planner_move_type=TERMINAL_JOINT_MOVE_TYPE,
            planner_trajectory_reference_time_s=speed_scale,
            planner_speed=speed_scale,
            planner_timeout_s=motion.joint_preset_timeout_s,
            planner_acceleration_limit=speed_scale * speed_scale,
        )
        result, signature = _motion_plan_request_compat(
            self.context.robot,
            [action],
            terminal_motion,
            enable_com_check=True,
        )
        if result != 0:
            raise RuntimeError(f"terminal motion plan failed: {result}")
        if initial_positions is None:
            try:
                initial_positions = self.current_joint_positions(body_target_names)
            except Exception:
                initial_positions = {}
        verification = self._wait_for_joint_targets(
            body_target_names,
            preset.joint_positions,
            timeout_s=float(motion.joint_preset_timeout_s),
            initial_positions=initial_positions,
        )
        response = {
            "backend": self.control_backend,
            "method": "gdk motion_plan_request terminal-style PLAN_JOINT_SPACE",
            "actual_preset_restore_backend": TERMINAL_JOINT_MOTION_PLAN_BACKEND,
            "move_type": TERMINAL_JOINT_MOVE_TYPE,
            "signature": signature,
            "speed_scale": speed_scale,
            "acceleration_scale": speed_scale * speed_scale,
            "timeout_s": float(motion.joint_preset_timeout_s),
            "env_collision": True,
            "self_collision": True,
            "com_check": True,
            "joint_limit": True,
            "robot_actions": [action],
            "joint_count": len(body_target_names),
            "joint_names": list(body_target_names),
            "result": result,
            "post_execute_verification": verification,
            "collision_note": "Uses the AgiBot Genie G2 wireless MotionPlan joint path.",
        }
        if not verification["ok"]:
            raise MotionControlError(
                "terminal motion plan accepted request but target joints did not reach target",
                kind="manual_joint_target_not_reached",
                context={
                    "backend": TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                    "joint_names": body_target_names,
                    "verification": verification,
                    "response": response,
                },
            )
        return self._attach_head_preset_response(response, preset, motion, include_head=include_head)

    def _manual_joint_lifetime_s(
        self,
        preset: JointPreset,
        joint_names: list[str],
        motion: JogMotionConfig,
    ) -> float:
        velocity = abs(float(motion.manual_joint_velocity_radps))
        min_lifetime = max(0.1, float(motion.manual_joint_min_lifetime_s))
        margin = max(0.0, float(motion.manual_joint_lifetime_margin_s))
        if velocity <= 0.0:
            return max(min_lifetime, margin)
        try:
            current = self.current_joint_positions(joint_names)
        except Exception:
            current = {}
        max_delta = max(
            (
                abs(float(preset.joint_positions[name]) - float(current[name]))
                for name in joint_names
                if name in current and name in preset.joint_positions
            ),
            default=0.0,
        )
        return max(min_lifetime, (max_delta / velocity) + margin)

    def _wait_for_joint_targets(
        self,
        joint_names: list[str],
        target_positions: dict[str, float],
        *,
        timeout_s: float,
        initial_positions: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        required_names = [name for name in joint_names if name in target_positions]
        initial_positions = initial_positions or {}
        tolerances = {
            name: _manual_joint_verify_tolerance(
                float(target_positions[name]) - float(initial_positions[name])
            )
            if name in initial_positions
            else MANUAL_JOINT_VERIFY_TOLERANCE_RAD
            for name in required_names
        }
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        last_positions: dict[str, float] = {}
        last_errors: dict[str, float] = {}
        while True:
            try:
                last_positions = self.current_joint_positions(required_names)
            except Exception as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "target_joint_positions": {name: float(target_positions[name]) for name in required_names},
                }
            last_errors = {
                name: abs(float(last_positions.get(name, float("nan"))) - float(target_positions[name]))
                for name in required_names
                if name in last_positions
            }
            missing = [name for name in required_names if name not in last_positions]
            max_error = max(last_errors.values(), default=float("inf"))
            exceeded = [
                {
                    "joint_name": name,
                    "error_rad": float(error),
                    "error_deg": math.degrees(float(error)),
                    "tolerance_rad": tolerances[name],
                    "tolerance_deg": math.degrees(tolerances[name]),
                }
                for name, error in last_errors.items()
                if error > tolerances[name]
            ]
            if not missing and not exceeded:
                return {
                    "ok": True,
                    "tolerance_rad": MANUAL_JOINT_VERIFY_TOLERANCE_RAD,
                    "tolerance_deg": math.degrees(MANUAL_JOINT_VERIFY_TOLERANCE_RAD),
                    "joint_tolerances_rad": dict(tolerances),
                    "joint_tolerances_deg": {name: math.degrees(value) for name, value in tolerances.items()},
                    "initial_joint_positions": {
                        name: float(initial_positions[name]) for name in required_names if name in initial_positions
                    },
                    "current_joint_positions": dict(last_positions),
                    "target_joint_positions": {name: float(target_positions[name]) for name in required_names},
                    "max_abs_error_rad": max_error,
                    "max_abs_error_deg": math.degrees(max_error),
                }
            now = time.monotonic()
            if now >= deadline:
                return {
                    "ok": False,
                    "tolerance_rad": MANUAL_JOINT_VERIFY_TOLERANCE_RAD,
                    "tolerance_deg": math.degrees(MANUAL_JOINT_VERIFY_TOLERANCE_RAD),
                    "joint_tolerances_rad": dict(tolerances),
                    "joint_tolerances_deg": {name: math.degrees(value) for name, value in tolerances.items()},
                    "initial_joint_positions": {
                        name: float(initial_positions[name]) for name in required_names if name in initial_positions
                    },
                    "current_joint_positions": dict(last_positions),
                    "target_joint_positions": {name: float(target_positions[name]) for name in required_names},
                    "missing_joint_names": missing,
                    "joint_errors_rad": dict(last_errors),
                    "exceeded_joint_errors": exceeded,
                    "max_abs_error_rad": max_error,
                    "max_abs_error_deg": math.degrees(max_error) if math.isfinite(max_error) else None,
                    "timeout_s": max(0.1, float(timeout_s)),
                }
            time.sleep(min(MANUAL_JOINT_VERIFY_POLL_S, max(0.0, deadline - now)))

    def _restore_direct_preset_body(
        self,
        backend: str,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool = False,
        initial_positions: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        target_names = preset.target_joint_names(include_head=include_head)
        if not target_names:
            return {
                "backend": self.control_backend,
                "method": "head_only_preset_restore",
                "actual_preset_restore_backend": backend,
                "joint_count": 0,
                "body_skipped": True,
                "result": 0,
            }
        if backend == "joint-position-service":
            response = self._restore_joint_preset_joint_position_service(preset, motion, include_head=include_head)
        elif backend == "joint-control-request":
            response = self._restore_joint_preset_joint_control_request(preset, motion, include_head=include_head)
        else:
            raise ValueError(f"unsupported direct preset backend: {backend}")
        if initial_positions is None:
            try:
                initial_positions = self.current_joint_positions(target_names)
            except Exception:
                initial_positions = {}
        verification = self._wait_for_joint_targets(
            target_names,
            preset.joint_positions,
            timeout_s=float(response.get("lifetime_s", motion.joint_preset_timeout_s)),
            initial_positions=initial_positions,
        )
        response["post_execute_verification"] = verification
        if not verification["ok"]:
            raise MotionControlError(
                f"{backend} accepted request but target joints did not reach target",
                kind="manual_joint_target_not_reached",
                context={
                    "backend": backend,
                    "joint_names": target_names,
                    "verification": verification,
                    "response": response,
                },
            )
        response["body_joint_count"] = len([name for name in target_names if name not in HEAD_JOINT_NAMES])
        return response

    def _attach_head_preset_response(
        self,
        response: dict[str, Any],
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
    ) -> dict[str, Any]:
        head_positions = preset.grouped_positions()["head"] if include_head else []
        if not head_positions:
            return response
        head_response = self._move_head_positions(head_positions, motion)
        response["head_method"] = head_response.get("method")
        response["head_result"] = head_response.get("result")
        response["head_response"] = head_response
        return response

    def _restore_joint_preset_joint_control_request(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
    ) -> dict[str, Any]:
        req = self.context.gdk.JointControlReq()
        req.life_time = motion.joint_preset_timeout_s
        names = preset.target_joint_names(include_head=include_head)
        if not names:
            raise RuntimeError(f"joint preset has no target joints: {preset.name}")
        req.joint_names = names
        req.joint_positions = [preset.joint_positions[name] for name in names]
        req.joint_velocities = [motion.joint_preset_head_velocity] * len(names)
        req.detail = f"g2_motion_control_ui restore {preset.name}"
        result = self.context.robot.joint_control_request(req)
        if result != 0:
            raise RuntimeError(f"joint_control_request failed: {result}")
        return {
            "backend": self.control_backend,
            "method": "joint_control_request",
            "actual_preset_restore_backend": "joint-control-request",
            "joint_count": len(names),
            "result": result,
            "collision_note": "joint_control_request has no explicit collision flags in the GDK Python API",
        }

    def _restore_joint_preset_joint_position_service(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
    ) -> dict[str, Any]:
        names = preset.target_joint_names(include_head=include_head)
        if not names:
            raise RuntimeError(f"joint preset has no target joints: {preset.name}")
        publisher, request_type = self._joint_position_service_publisher()
        self._ensure_joint_position_service_subscriber()
        request_id = f"g2_motion_control_ui.{uuid4().hex}"
        event = threading.Event()
        pending: dict[str, Any] = {"event": event, "response": None}
        with self._joint_position_service_lock:
            self._joint_position_service_pending[request_id] = pending
        try:
            msg = request_type()
            t_now = time.time()
            try:
                msg.header.stamp.sec = int(t_now)
                msg.header.stamp.nanosec = int((t_now - int(t_now)) * 1e9)
            except AttributeError:
                pass
            msg.lifetime = float(motion.joint_preset_timeout_s)
            msg.joint_names.extend(names)
            msg.joint_positions.extend([float(preset.joint_positions[name]) for name in names])
            msg.joint_velocities.extend([float(motion.joint_preset_head_velocity)] * len(names))
            msg.uuid = request_id
            msg.detail = f"g2_motion_control_ui restore {preset.name}"
            publisher.publish(msg)
            timeout_s = max(0.1, float(motion.preset_restore_response_timeout_s))
            if not event.wait(timeout_s):
                raise RuntimeError(f"joint position service response timeout after {timeout_s:.1f}s")
            response = pending.get("response")
        finally:
            with self._joint_position_service_lock:
                self._joint_position_service_pending.pop(request_id, None)
        if response is None:
            raise RuntimeError("joint position service returned no response")
        result = int(getattr(response, "result", -1))
        reason = str(getattr(response, "reason", ""))
        if result != JOINT_POSITION_SERVICE_SUCCESS:
            raise RuntimeError(f"joint position service failed: result={result} reason={reason}")
        return {
            "backend": self.control_backend,
            "method": "dds JointPositionRequst /MotionControlService/JointPosition",
            "actual_preset_restore_backend": "joint-position-service",
            "request_topic": JOINT_POSITION_SERVICE_REQUEST_TOPIC,
            "response_topic": JOINT_POSITION_SERVICE_RESPONSE_TOPIC,
            "uuid": request_id,
            "joint_count": len(names),
            "joint_names": names,
            "lifetime_s": float(motion.joint_preset_timeout_s),
            "response_timeout_s": max(0.1, float(motion.preset_restore_response_timeout_s)),
            "result": result,
            "reason": reason,
            "collision_note": "JointPosition service follows the robot's direct joint-position restore path and does not expose planner collision flags",
        }

    def _joint_position_service_publisher(self) -> tuple[Any, Any]:
        try:
            from genie_msgs_pb.msg.JointPositionRequst_pb2 import JointPositionRequst
        except Exception as exc:
            raise JointPositionServiceBackendUnavailable(
                f"JointPositionRequst protobuf is not available: {exc}"
            ) from exc
        if self._joint_position_service_publisher_cache is not None:
            return self._joint_position_service_publisher_cache, JointPositionRequst

        dds = self._gripper_dds()
        self._ensure_joint_position_service_dds_node(dds)
        self._joint_position_service_publisher_cache = self._joint_position_service_dds_node.create_publisher(
            JOINT_POSITION_SERVICE_REQUEST_TOPIC,
            JointPositionRequst,
            self._gripper_dds_qos(dds),
        )
        return self._joint_position_service_publisher_cache, JointPositionRequst

    def _ensure_joint_position_service_subscriber(self) -> Any:
        try:
            from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse
        except Exception as exc:
            raise JointPositionServiceBackendUnavailable(
                f"CommonResponse protobuf is not available: {exc}"
            ) from exc
        if self._joint_position_service_subscriber_cache is not None:
            return self._joint_position_service_subscriber_cache

        dds = self._gripper_dds()
        self._ensure_joint_position_service_dds_node(dds)
        subscriber = self._joint_position_service_dds_node.create_subscriber(
            JOINT_POSITION_SERVICE_RESPONSE_TOPIC,
            CommonResponse,
            self._gripper_dds_qos(dds),
            self._handle_joint_position_service_response,
        )
        if subscriber is None:
            raise JointPositionServiceBackendUnavailable(
                f"could not subscribe {JOINT_POSITION_SERVICE_RESPONSE_TOPIC}"
            )
        self._joint_position_service_subscriber_cache = subscriber
        return subscriber

    def _handle_joint_position_service_response(self, response: Any, msg_info: Any = None) -> None:
        del msg_info
        request_id = str(getattr(response, "uuid", ""))
        if not request_id:
            return
        with self._joint_position_service_lock:
            pending = self._joint_position_service_pending.get(request_id)
        if pending is None:
            return
        pending["response"] = response
        pending["event"].set()

    def _ensure_joint_position_service_dds_node(self, dds: Any) -> None:
        if self._joint_position_service_dds_node is None:
            self._joint_position_service_dds_node = dds.Node("g2_motion_control_joint_position")

    def _move_head_positions(self, positions: list[float], motion: JogMotionConfig) -> dict[str, Any]:
        requested_backend = motion.head_backend
        if len(positions) != len(HEAD_JOINT_NAMES):
            raise ValueError(f"head control expects {len(HEAD_JOINT_NAMES)} joints, got {len(positions)}")

        if requested_backend == "auto":
            attempts: list[dict[str, str]] = []
            default_order = ("move-head-joint", "dds-joint-servo")
            if self._head_auto_backend_cache in default_order:
                backend_order = (self._head_auto_backend_cache,) + tuple(
                    backend for backend in default_order if backend != self._head_auto_backend_cache
                )
            else:
                backend_order = default_order
            for backend in backend_order:
                try:
                    response = self._move_head_positions_with_backend(backend, positions, motion)
                    response["auto_backend_cache_hit"] = backend == self._head_auto_backend_cache
                    self._head_auto_backend_cache = backend
                    response["requested_head_backend"] = requested_backend
                    if attempts:
                        response["fallback_attempts"] = attempts
                    return response
                except (HeadBackendUnavailable, RuntimeError, TypeError, AttributeError) as exc:
                    attempts.append({"backend": backend, "error": str(exc)})
            raise RuntimeError(f"head control failed for all backends: {attempts}")

        response = self._move_head_positions_with_backend(requested_backend, positions, motion)
        response["requested_head_backend"] = requested_backend
        return response

    def _move_head_positions_with_backend(
        self,
        backend: str,
        positions: list[float],
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        if backend == "move-head-joint":
            return self._move_head_joint_gdk(positions, motion)
        if backend == "dds-joint-servo":
            return self._move_head_dds_joint_servo(positions, motion)
        raise ValueError(f"unsupported head backend: {backend}")

    def _move_head_joint_gdk(self, positions: list[float], motion: JogMotionConfig) -> dict[str, Any]:
        if not hasattr(self.context.robot, "move_head_joint"):
            raise HeadBackendUnavailable("Robot.move_head_joint is not available")
        target_positions = [float(position) for position in positions]
        velocities = [float(motion.joint_preset_head_velocity)] * len(target_positions)
        result = self.context.robot.move_head_joint(target_positions, velocities)
        if result != 0:
            raise RuntimeError(f"move_head_joint failed: {result}")
        return {
            "backend": self.control_backend,
            "method": "move_head_joint",
            "actual_head_backend": "move-head-joint",
            "joint_names": list(HEAD_JOINT_NAMES),
            "target_positions_rad": target_positions,
            "velocities_radps": velocities,
            "result": result,
        }

    def _move_head_dds_joint_servo(self, positions: list[float], motion: JogMotionConfig) -> dict[str, Any]:
        topic = str(motion.head_dds_topic)
        publisher, message_type = self._head_dds_joint_control_publisher(topic)
        target_positions = [float(position) for position in positions]
        velocity = float(motion.joint_preset_head_velocity)
        control_period_s = max(0.005, float(motion.head_control_period_s))
        base_duration_s = max(control_period_s, float(motion.head_dds_command_duration_s))
        current_position_error: str | None = None
        try:
            current_positions = self.current_joint_positions(list(HEAD_JOINT_NAMES))
        except Exception as exc:
            current_positions = {}
            current_position_error = str(exc)
        current_values = [current_positions.get(name) for name in HEAD_JOINT_NAMES]
        known_deltas = [
            abs(target - current)
            for target, current in zip(target_positions, current_values)
            if current is not None
        ]
        max_delta_rad = max(known_deltas, default=0.0)
        move_duration_s = max_delta_rad / abs(velocity) if velocity else 0.0
        estimated_duration_s = move_duration_s + (2.0 * control_period_s) if velocity else 0.0
        duration_s = max(base_duration_s, estimated_duration_s)
        start_time = time.monotonic()
        end_time = time.monotonic() + duration_s
        publish_count = 0
        last_command_positions = list(target_positions)
        while True:
            elapsed_s = max(0.0, time.monotonic() - start_time)
            progress = 1.0 if move_duration_s <= 0.0 else min(1.0, elapsed_s / move_duration_s)
            command_positions = [
                target if current is None else current + (target - current) * progress
                for target, current in zip(target_positions, current_values)
            ]
            last_command_positions = command_positions
            msg = message_type()
            t_now = time.time()
            try:
                msg.header.stamp.sec = int(t_now)
                msg.header.stamp.nanosec = int((t_now - int(t_now)) * 1e9)
            except AttributeError:
                pass
            msg.control_period = control_period_s
            msg.joint_names.extend(HEAD_JOINT_NAMES)
            msg.joint_positions.extend(command_positions)
            msg.joint_velocities.extend([velocity] * len(target_positions))
            publisher.publish(msg)
            publish_count += 1
            remaining_s = end_time - time.monotonic()
            if remaining_s <= 0:
                break
            time.sleep(min(control_period_s, remaining_s))
        return {
            "backend": self.control_backend,
            "method": f"dds JointPositionServo {topic}",
            "actual_head_backend": "dds-joint-servo",
            "topic": topic,
            "joint_names": list(HEAD_JOINT_NAMES),
            "target_positions_rad": target_positions,
            "current_positions_rad": current_values,
            "current_position_error": current_position_error,
            "max_delta_rad": max_delta_rad,
            "velocity_radps": velocity,
            "ramped": bool(known_deltas and move_duration_s > 0.0),
            "move_duration_s": move_duration_s,
            "last_command_positions_rad": last_command_positions,
            "publish_count": publish_count,
            "control_period_s": control_period_s,
            "base_duration_s": base_duration_s,
            "estimated_duration_s": estimated_duration_s,
            "duration_s": duration_s,
            "result": 0,
        }

    def _head_dds_joint_control_publisher(self, topic: str) -> tuple[Any, Any]:
        try:
            from genie_msgs_pb.msg.JointPositionServo_pb2 import JointPositionServo
        except Exception as exc:
            raise HeadBackendUnavailable(f"JointPositionServo protobuf is not available: {exc}") from exc
        if topic in self._head_dds_joint_control_publishers:
            return self._head_dds_joint_control_publishers[topic], JointPositionServo

        dds = self._gripper_dds()
        self._ensure_gripper_dds_node(dds)
        publisher = self._gripper_dds_node.create_publisher(
            topic,
            JointPositionServo,
            self._gripper_dds_qos(dds),
        )
        self._head_dds_joint_control_publishers[topic] = publisher
        return publisher, JointPositionServo

    def move_gripper(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        requested_backend = motion.gripper_backend
        if requested_backend == "auto":
            attempts: list[dict[str, str]] = []
            default_order = ("move-end-effector-joint", "joint-servo", "move-ee-pos", "dds-ee-command")
            if self._gripper_auto_backend_cache in default_order:
                backend_order = (self._gripper_auto_backend_cache,) + tuple(
                    backend for backend in default_order if backend != self._gripper_auto_backend_cache
                )
            else:
                backend_order = default_order
            for backend in backend_order:
                try:
                    response = self._move_gripper_with_backend(backend, arm, joint_name, target_position_rad, motion)
                    response["auto_backend_cache_hit"] = backend == self._gripper_auto_backend_cache
                    self._gripper_auto_backend_cache = backend
                    response["requested_gripper_backend"] = requested_backend
                    if attempts:
                        response["fallback_attempts"] = attempts
                    return response
                except (GripperBackendUnavailable, RuntimeError, TypeError, AttributeError) as exc:
                    attempts.append({"backend": backend, "error": str(exc)})
            raise RuntimeError(f"gripper control failed for all backends: {attempts}")

        response = self._move_gripper_with_backend(requested_backend, arm, joint_name, target_position_rad, motion)
        response["requested_gripper_backend"] = requested_backend
        return response

    def _move_gripper_with_backend(
        self,
        backend: str,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        if backend == "move-end-effector-joint":
            return self._move_gripper_end_effector_joint(arm, joint_name, target_position_rad, motion)
        if backend == "joint-servo":
            return self._move_gripper_joint_servo(arm, joint_name, target_position_rad, motion)
        if backend == "dds-ee-command":
            return self._move_gripper_dds_ee_command(arm, joint_name, target_position_rad, motion)
        if backend == "dds-joint-servo":
            return self._move_gripper_dds_joint_servo(arm, joint_name, target_position_rad, motion)
        if backend == "move-ee-pos":
            return self._move_gripper_ee_pos(arm, joint_name, target_position_rad)
        raise ValueError(f"unsupported gripper backend: {backend}")

    def _move_gripper_end_effector_joint(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        if not hasattr(self.context.robot, "move_end_effector_joint"):
            raise GripperBackendUnavailable("Robot.move_end_effector_joint is not available")
        group = GRIPPER_TOOL_GROUP_BY_ARM[arm.name]
        positions = [float(target_position_rad)]
        velocities = [float(motion.gripper_velocity_radps)]
        result = self.context.robot.move_end_effector_joint(positions, velocities, group)
        if result != 0:
            raise RuntimeError(f"move_end_effector_joint failed: {result}")
        return {
            "backend": self.control_backend,
            "method": "move_end_effector_joint",
            "actual_gripper_backend": "move-end-effector-joint",
            "group": group,
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
            "positions": positions,
            "velocities": velocities,
            "result": result,
        }

    def _move_gripper_joint_servo(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        del arm
        if not hasattr(self.context.robot, "joint_servo_control"):
            raise GripperBackendUnavailable("Robot.joint_servo_control is not available")
        if not hasattr(self.context.gdk, "JointServoControlReq"):
            raise GripperBackendUnavailable("GDK JointServoControlReq is not available")
        req = self.context.gdk.JointServoControlReq()
        req.control_period = float(motion.gripper_control_period_s)
        req.joint_names = [joint_name]
        req.joint_positions = [float(target_position_rad)]
        try:
            req.joint_velocities = [float(motion.gripper_velocity_radps)]
        except AttributeError:
            pass
        try:
            result = self.context.robot.joint_servo_control(req, False)
            signature = "joint_servo_control(req, False)"
        except TypeError:
            result = self.context.robot.joint_servo_control(req)
            signature = "joint_servo_control(req)"
        if result != 0:
            raise RuntimeError(f"joint_servo_control failed: {result}")
        return {
            "backend": self.control_backend,
            "method": signature,
            "actual_gripper_backend": "joint-servo",
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
            "control_period_s": float(motion.gripper_control_period_s),
            "velocity_radps": float(motion.gripper_velocity_radps),
            "result": result,
        }

    def _move_gripper_dds_joint_servo(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        del arm
        publisher, message_type = self._gripper_dds_joint_control_publisher()
        msg = message_type()
        t_now = time.time()
        try:
            msg.header.stamp.sec = int(t_now)
            msg.header.stamp.nanosec = int((t_now - int(t_now)) * 1e9)
        except AttributeError:
            pass
        msg.control_period = float(motion.gripper_control_period_s)
        msg.joint_names.extend([joint_name])
        msg.joint_positions.extend([float(target_position_rad)])
        msg.joint_velocities.extend([float(motion.gripper_velocity_radps)])
        publisher.publish(msg)
        return {
            "backend": self.control_backend,
            "method": "dds JointPositionServo /wbc/joint_control",
            "actual_gripper_backend": "dds-joint-servo",
            "topic": "/wbc/joint_control",
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
            "control_period_s": float(motion.gripper_control_period_s),
            "velocity_radps": float(motion.gripper_velocity_radps),
            "result": 0,
        }

    def _move_gripper_dds_ee_command(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        publisher, message_type = self._gripper_dds_ee_command_publisher(arm.name)
        topic = GRIPPER_EE_COMMAND_TOPIC_BY_ARM[arm.name]
        control_period_s = max(0.005, float(motion.gripper_control_period_s))
        duration_s = max(control_period_s, float(motion.gripper_dds_command_duration_s))
        end_time = time.monotonic() + duration_s
        publish_count = 0
        while True:
            msg = message_type()
            t_now = time.time()
            try:
                msg.header.stamp.sec = int(t_now)
                msg.header.stamp.nanosec = int((t_now - int(t_now)) * 1e9)
            except AttributeError:
                pass
            msg.name.extend([joint_name])
            msg.position.extend([float(target_position_rad)])
            msg.velocity.extend([0.0])
            msg.effort.extend([0.0])
            publisher.publish(msg)
            publish_count += 1
            remaining_s = end_time - time.monotonic()
            if remaining_s <= 0:
                break
            time.sleep(min(control_period_s, remaining_s))
        return {
            "backend": self.control_backend,
            "method": f"dds JointState {topic}",
            "actual_gripper_backend": "dds-ee-command",
            "topic": topic,
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
            "publish_count": publish_count,
            "control_period_s": control_period_s,
            "duration_s": duration_s,
            "result": 0,
        }

    def _gripper_dds_ee_command_publisher(self, arm: ArmName) -> tuple[Any, Any]:
        try:
            from sensor_msgs_pb.msg.JointState_pb2 import JointState
        except Exception as exc:
            raise GripperBackendUnavailable(f"sensor_msgs JointState protobuf is not available: {exc}") from exc
        if arm in self._gripper_dds_ee_command_publishers:
            return self._gripper_dds_ee_command_publishers[arm], JointState

        dds = self._gripper_dds()
        self._ensure_gripper_dds_node(dds)
        topic = GRIPPER_EE_COMMAND_TOPIC_BY_ARM[arm]
        publisher = self._gripper_dds_node.create_publisher(
            topic,
            JointState,
            self._gripper_dds_qos(dds),
        )
        self._gripper_dds_ee_command_publishers[arm] = publisher
        return publisher, JointState

    def _gripper_dds_joint_control_publisher(self) -> tuple[Any, Any]:
        try:
            from genie_msgs_pb.msg.JointPositionServo_pb2 import JointPositionServo
        except Exception as exc:
            raise GripperBackendUnavailable(f"JointPositionServo protobuf is not available: {exc}") from exc
        if self._gripper_dds_joint_control_publisher_cache is not None:
            return self._gripper_dds_joint_control_publisher_cache, JointPositionServo

        dds = self._gripper_dds()
        self._ensure_gripper_dds_node(dds)
        self._gripper_dds_joint_control_publisher_cache = self._gripper_dds_node.create_publisher(
            "/wbc/joint_control",
            JointPositionServo,
            self._gripper_dds_qos(dds),
        )
        return self._gripper_dds_joint_control_publisher_cache, JointPositionServo

    def _gripper_dds(self) -> Any:
        dds = getattr(getattr(self.context, "gdk", None), "dds", None)
        if dds is not None:
            return dds
        try:
            from agibot_gdk import dds as agibotdds  # type: ignore
        except Exception as exc:
            raise GripperBackendUnavailable(f"agibot_gdk.dds is not available: {exc}") from exc
        return agibotdds

    def _ensure_gripper_dds_node(self, dds: Any) -> None:
        if self._gripper_dds_node is None:
            self._gripper_dds_node = dds.Node("g2_motion_control_gripper")

    def _gripper_dds_qos(self, dds: Any) -> Any:
        try:
            return dds.GDKQoS(
                history=dds.GDKQoSHistory.KEEP_LAST,
                depth=10,
                reliability=dds.GDKQoSReliability.RELIABLE,
                durability=dds.GDKQoSDurability.VOLATILE,
            )
        except Exception:
            try:
                return dds.GDKQoS()
            except AttributeError:
                return dds.qos()

    def _move_gripper_ee_pos(self, arm: ArmSpec, joint_name: str, target_position_rad: float) -> dict[str, Any]:
        if not hasattr(self.context.robot, "move_ee_pos"):
            raise GripperBackendUnavailable("Robot.move_ee_pos is not available")
        joint_states = self.context.gdk.JointStates()
        joint_states.group = GRIPPER_TOOL_GROUP_BY_ARM[arm.name]
        joint_states.target_type = GRIPPER_TARGET_TYPE
        joint_state = self.context.gdk.JointState()
        joint_state.name = joint_name
        joint_state.position = float(target_position_rad)
        joint_states.states = [joint_state]
        joint_states.nums = len(joint_states.states)
        result = self.context.robot.move_ee_pos(joint_states)
        if result != 0:
            raise RuntimeError(f"move_ee_pos failed: {result}")
        return {
            "backend": self.control_backend,
            "method": "move_ee_pos",
            "actual_gripper_backend": "move-ee-pos",
            "group": joint_states.group,
            "target_type": joint_states.target_type,
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
            "result": result,
        }

    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        current = self.current_pose(arm)
        dt = 1.0 / motion.rate_hz
        group = getattr(self.context.gdk.EndEffectorControlGroup, arm.control_group)
        for pose in interpolate_trajectory(current, target, motion.max_step_m, motion.max_step_rad):
            req = self.context.gdk.EndEffectorPose()
            req.life_time = motion.life_time_s
            req.group = group
            _assign_pose(getattr(req, arm.pose_field), pose)
            result = self.context.robot.end_effector_pose_control(req)
            if result != 0:
                raise RuntimeError(f"end_effector_pose_control failed: {result}")
            time.sleep(dt)
        return {
            "backend": self.control_backend,
            "method": "end_effector_pose_control",
            "steps": len(interpolate_trajectory(current, target, motion.max_step_m, motion.max_step_rad)),
            "env_collision": False,
            "self_collision": False,
            "frame": "base_link",
        }

    def move_chassis_relative(self, target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
        requested_backend = motion.chassis_backend
        if requested_backend == "auto":
            return self._move_chassis_auto(target, motion)
        if requested_backend == "twist-pulse":
            return self._move_chassis_twist_pulse(target, motion)
        if requested_backend == "relative-move-gdk":
            return self._move_chassis_relative_gdk(target)
        if requested_backend == "relative-move-dds":
            return self._move_chassis_relative_dds(target)
        raise ValueError(f"unsupported chassis backend: {requested_backend}")

    def _move_chassis_auto(self, target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        for backend, mover in (
            ("relative-move-gdk", self._move_chassis_relative_gdk),
            ("relative-move-dds", self._move_chassis_relative_dds),
            ("twist-pulse", lambda target: self._move_chassis_twist_pulse(target, motion)),
        ):
            try:
                response = mover(target)
            except Exception as exc:
                attempts.append({"backend": backend, "error": _exception_detail(exc)})
                continue
            if backend.startswith("relative-move") and _chassis_relative_move_failed(response):
                attempts.append(
                    {
                        "backend": backend,
                        "error": "relative_move task failed",
                        "response": response,
                    }
                )
                continue
            response["requested_chassis_backend"] = "auto"
            response["auto_backend_order"] = ["relative-move-gdk", "relative-move-dds", "twist-pulse"]
            if attempts:
                response["fallback_attempts"] = attempts
            return response
        raise ChassisBackendUnavailable(f"auto chassis backend failed for all backends: {_jsonable(attempts)}")

    def _move_chassis_relative_gdk(self, target: dict[str, dict[str, float]]) -> dict[str, Any]:
        task_state_before = _pnc_task_state_dict(self.context.pnc)
        navi_req = _relative_target_to_gdk(self.context.gdk, target)
        self.context.pnc.relative_move(navi_req)
        time.sleep(0.05)
        task_state_after = _pnc_task_state_dict(self.context.pnc)
        return {
            "backend": self.control_backend,
            "method": "Pnc.relative_move",
            "actual_chassis_backend": "relative-move-gdk",
            "frame": "base_link",
            "relative_target": target,
            "task_state_before": task_state_before,
            "task_state_after": task_state_after,
            "collision_note": "GDK docs describe relative_move as simple stop-obstacle/no obstacle avoidance",
        }

    def _move_chassis_relative_dds(self, target: dict[str, dict[str, float]]) -> dict[str, Any]:
        task_state_before = _pnc_task_state_dict(self.context.pnc)
        dds_response = _publish_relative_move_request(target)
        time.sleep(0.05)
        task_state_after = _pnc_task_state_dict(self.context.pnc)
        return {
            "backend": self.control_backend,
            "method": "dds_pub RelativeMoveRequest",
            "actual_chassis_backend": "relative-move-dds",
            "frame": "base_link",
            "relative_target": target,
            "dds_response": dds_response,
            "task_state_before": task_state_before,
            "task_state_after": task_state_after,
            "collision_note": "GDK docs describe relative_move as simple stop-obstacle/no obstacle avoidance",
        }

    def _move_chassis_twist_pulse(self, target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
        if not hasattr(self.context.pnc, "request_chassis_control") or not hasattr(self.context.pnc, "move_chassis"):
            raise ChassisBackendUnavailable("PNC twist chassis control is not available")
        pulse = build_chassis_twist_pulse(target, motion)
        task_state_before = _pnc_task_state_dict(self.context.pnc)
        try:
            self.context.pnc.request_chassis_control(0)
        except Exception as exc:
            raise ChassisBackendUnavailable(f"request_chassis_control failed: {exc}") from exc
        start = time.monotonic()
        align_delay_s = float(motion.chassis_wheel_align_delay_s)
        if not math.isfinite(align_delay_s) or align_delay_s < 0.0 or align_delay_s > MAX_CHASSIS_WHEEL_ALIGN_DELAY_S:
            raise ValueError(
                f"chassis_wheel_align_delay_s must be within [0, {MAX_CHASSIS_WHEEL_ALIGN_DELAY_S}] seconds"
            )
        align_sent_count = 0
        sent_count = 0
        stop_count = 0
        error: Exception | None = None
        cancel_response: dict[str, Any] | None = None
        try:
            align_deadline = start + align_delay_s
            while time.monotonic() < align_deadline:
                self.context.pnc.move_chassis(_chassis_twist_to_gdk(self.context.gdk, pulse["twist"]))
                align_sent_count += 1
                time.sleep(pulse["interval_s"])
            deadline = start + pulse["duration_s"]
            if align_delay_s > 0.0:
                deadline = time.monotonic() + pulse["duration_s"]
            while time.monotonic() < deadline:
                self.context.pnc.move_chassis(_chassis_twist_to_gdk(self.context.gdk, pulse["twist"]))
                sent_count += 1
                time.sleep(pulse["interval_s"])
        except Exception as exc:
            error = exc
            raise
        finally:
            for _ in range(max(1, motion.chassis_stop_repeat)):
                try:
                    self.context.pnc.move_chassis(_chassis_twist_to_gdk(self.context.gdk, zero_chassis_twist()))
                    stop_count += 1
                except Exception:
                    if error is None:
                        raise
                time.sleep(pulse["interval_s"])
            cancel_response = _cancel_pnc_current_task(self.context.pnc)
        task_state_after = _pnc_task_state_dict(self.context.pnc)
        return {
            "backend": self.control_backend,
            "method": "Pnc.move_chassis_twist_pulse",
            "actual_chassis_backend": "twist-pulse",
            "frame": "base_link",
            "relative_target": target,
            "twist": pulse["twist"],
            "duration_s": pulse["duration_s"],
            "wheel_align_delay_s": align_delay_s,
            "align_sent_count": align_sent_count,
            "rate_hz": motion.chassis_twist_rate_hz,
            "sent_count": sent_count,
            "stop_count": stop_count,
            "cancel_response": cancel_response,
            "task_state_before": task_state_before,
            "task_state_after": task_state_after,
            "collision_note": "move_chassis remote control has no planner collision avoidance",
        }


class GDKMotionPlanRobotInterface(GDKDirectEndEffectorRobotInterface):
    """Collision-aware motion-control planner backend for real robot jogs."""

    @property
    def control_backend(self) -> str:
        return "planner"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {
            "env_collision": True,
            "self_collision": True,
            "com_check": False,
            "joint_limit": "motion planner default",
            "source": "robot.motion_plan_request",
        }

    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        action = planner_action_for_arm(arm, target)
        current: Transform3D | None = None
        current_error: str | None = None
        try:
            current = self.current_pose(arm)
        except Exception as exc:
            current_error = str(exc)
        try:
            result, signature = _motion_plan_request_compat(self.context.robot, [action], motion)
        except Exception as exc:
            raise MotionPlanError(
                "MotionPlanRequest failed",
                context=self._motion_plan_failure_context(
                    operation="eef_jog",
                    robot_actions=[action],
                    motion=motion,
                    arm=arm,
                    current_pose=current,
                    target_pose=target,
                    current_pose_error=current_error,
                    underlying_error=str(exc),
                    diagnostic_joint_names=UPPER_BODY_JOINT_NAMES,
                ),
            ) from exc
        if result != 0:
            raise MotionPlanError(
                f"motion_plan_request failed: {result}",
                context=self._motion_plan_failure_context(
                    operation="eef_jog",
                    robot_actions=[action],
                    motion=motion,
                    arm=arm,
                    current_pose=current,
                    target_pose=target,
                    current_pose_error=current_error,
                    planner_result=result,
                    diagnostic_joint_names=UPPER_BODY_JOINT_NAMES,
                ),
            )
        return {
            "backend": self.control_backend,
            "move_type": motion.planner_move_type,
            "signature": signature,
            "trajectory_reference_time_s": motion.planner_trajectory_reference_time_s,
            "speed": motion.planner_speed,
            "timeout_s": motion.planner_timeout_s,
            "acceleration_limit": motion.planner_acceleration_limit,
            "env_collision": True,
            "self_collision": True,
            "com_check": False,
            "robot_actions": [action],
            "result": result,
        }

    def restore_joint_preset(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        enable_com_check: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        preset_motion = replace(
            motion,
            planner_move_type=motion.joint_preset_move_type,
            planner_trajectory_reference_time_s=motion.joint_preset_trajectory_reference_time_s,
            planner_speed=motion.joint_preset_speed,
            planner_timeout_s=motion.joint_preset_timeout_s,
            planner_acceleration_limit=motion.joint_preset_acceleration_limit,
        )
        requested_backend = motion.preset_restore_backend
        if requested_backend == "planner":
            response = self._restore_joint_preset_planner(
                preset,
                preset_motion,
                include_head=include_head,
                move_head_before_planner=True,
                enable_com_check=enable_com_check,
            )
            response["requested_preset_restore_backend"] = requested_backend
            response["actual_preset_restore_backend"] = "planner"
            return response
        if requested_backend == TERMINAL_JOINT_MOTION_PLAN_BACKEND:
            response = self._restore_joint_preset_terminal_motion_plan(preset, motion, include_head=include_head)
            response["requested_preset_restore_backend"] = requested_backend
            return response
        if requested_backend == "joint-position-service":
            response = self._restore_direct_preset_body("joint-position-service", preset, motion)
            response = self._attach_head_preset_response(response, preset, motion, include_head=include_head)
            response["requested_preset_restore_backend"] = requested_backend
            return response
        if requested_backend == "joint-control-request":
            response = self._restore_direct_preset_body("joint-control-request", preset, motion)
            response = self._attach_head_preset_response(response, preset, motion, include_head=include_head)
            response["requested_preset_restore_backend"] = requested_backend
            return response
        if requested_backend != "auto":
            raise ValueError(f"unsupported preset restore backend: {requested_backend}")

        attempts: list[dict[str, Any]] = []
        try:
            response = self._restore_joint_preset_planner(
                preset,
                preset_motion,
                include_head=include_head,
                move_head_before_planner=True,
                enable_com_check=enable_com_check,
            )
            response["requested_preset_restore_backend"] = requested_backend
            response["actual_preset_restore_backend"] = "planner"
            return response
        except MotionPlanError as exc:
            attempts.append({"backend": "planner", "error": exc.as_dict()})

        backend_order = (TERMINAL_JOINT_MOTION_PLAN_BACKEND, "joint-position-service", "joint-control-request")
        target_names = preset.target_joint_names(include_head=include_head)
        try:
            initial_positions = self.current_joint_positions(target_names)
        except Exception:
            initial_positions = {}
        for backend in backend_order:
            if backend != TERMINAL_JOINT_MOTION_PLAN_BACKEND and not allow_unsafe_fallback:
                raise _unsafe_fallback_confirmation_required(
                    preset=preset,
                    names=target_names,
                    initial_positions=initial_positions,
                    attempts=attempts,
                    backend_order=(
                        "planner",
                        TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                        "joint-position-service",
                        "joint-control-request",
                    ),
                    operation="joint_preset_restore",
                    safe_backends=("planner", TERMINAL_JOINT_MOTION_PLAN_BACKEND),
                )
            try:
                if backend == TERMINAL_JOINT_MOTION_PLAN_BACKEND:
                    response = self._restore_joint_preset_terminal_motion_plan(
                        preset,
                        motion,
                        include_head=include_head,
                    )
                else:
                    response = self._restore_direct_preset_body(backend, preset, motion)
                if backend != TERMINAL_JOINT_MOTION_PLAN_BACKEND:
                    response = self._attach_head_preset_response(response, preset, motion, include_head=include_head)
                response["requested_preset_restore_backend"] = requested_backend
                response["actual_preset_restore_backend"] = backend
                response["planner_attempt"] = attempts[0]["error"] if attempts else None
                response["fallback_attempts"] = attempts
                if backend != TERMINAL_JOINT_MOTION_PLAN_BACKEND:
                    response["unsafe_fallback_confirmed"] = bool(allow_unsafe_fallback)
                    response["collision_warning"] = (
                        "planner and terminal MotionPlan failed; preset restore used a direct fallback backend"
                    )
                else:
                    response["collision_warning"] = "planner failed; preset restore used terminal MotionPlan fallback"
                return response
            except MotionControlError as exc:
                if exc.kind == "manual_joint_target_not_reached":
                    context = dict(exc.context)
                    context["previous_attempts"] = list(attempts)
                    context["backend_order"] = [
                        TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                        "joint-position-service",
                        "joint-control-request",
                    ]
                    raise MotionControlError(
                        str(exc),
                        kind=exc.kind,
                        context=context,
                    ) from exc
                attempts.append({"backend": backend, "error": exc.as_dict()})
            except (JointPositionServiceBackendUnavailable, RuntimeError, TypeError, AttributeError) as exc:
                attempts.append({"backend": backend, "error": _exception_detail(exc)})
        raise RuntimeError(f"joint preset restore failed for all backends: {_jsonable(attempts)}")

    def _restore_joint_preset_planner(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        move_head_before_planner: bool,
        enable_com_check: bool = False,
    ) -> dict[str, Any]:
        groups = preset.grouped_positions()
        action = self._joint_preset_planner_action(groups)
        if not action and not (include_head and groups["head"]):
            raise RuntimeError(f"joint preset has no planner-supported joints: {preset.name}")
        result: int | None = None
        signature: str | None = None
        head_response: dict[str, Any] | None = None
        head_response_before_planner: dict[str, Any] | None = None
        head_response_after_planner: dict[str, Any] | None = None
        if move_head_before_planner and include_head and groups["head"]:
            head_response_before_planner = self._move_head_positions(groups["head"], motion)
            head_response = head_response_before_planner

        if action:
            target_names = preset.target_joint_names(include_head=include_head)
            try:
                result, signature = _motion_plan_request_compat(
                    self.context.robot,
                    [action],
                    motion,
                    enable_com_check=enable_com_check,
                )
            except Exception as exc:
                raise MotionPlanError(
                    "MotionPlanRequest failed",
                    context=self._motion_plan_failure_context(
                        operation="joint_preset_restore",
                        robot_actions=[action],
                        motion=motion,
                        preset_name=preset.name,
                        include_head=include_head,
                        target_joint_positions={
                            name: preset.joint_positions[name] for name in target_names if name in preset.joint_positions
                        },
                        underlying_error=str(exc),
                        diagnostic_joint_names=tuple(target_names),
                        enable_com_check=enable_com_check,
                    ),
                ) from exc
            if result != 0:
                raise MotionPlanError(
                    f"motion_plan_request failed: {result}",
                    context=self._motion_plan_failure_context(
                        operation="joint_preset_restore",
                        robot_actions=[action],
                        motion=motion,
                        preset_name=preset.name,
                        include_head=include_head,
                        target_joint_positions={
                            name: preset.joint_positions[name] for name in target_names if name in preset.joint_positions
                        },
                        planner_result=result,
                        diagnostic_joint_names=tuple(target_names),
                        enable_com_check=enable_com_check,
                    ),
                )
        if include_head and groups["head"] and (not move_head_before_planner or action):
            head_response_after_planner = self._move_head_positions(groups["head"], motion)
            head_response = head_response_after_planner

        return {
            "backend": self.control_backend,
            "method": "motion_plan_request_abs_joint",
            "actual_preset_restore_backend": "planner",
            "move_type": motion.planner_move_type,
            "signature": signature,
            "trajectory_reference_time_s": motion.planner_trajectory_reference_time_s,
            "speed": motion.planner_speed,
            "timeout_s": motion.planner_timeout_s,
            "acceleration_limit": motion.planner_acceleration_limit,
            "env_collision": True,
            "self_collision": True,
            "com_check": bool(enable_com_check),
            "robot_actions": [action] if action else [],
            "planner_result": result,
            "head_method": head_response.get("method") if head_response is not None else None,
            "head_result": head_response.get("result") if head_response is not None else None,
            "head_response": head_response,
            "head_response_before_planner": head_response_before_planner,
            "head_response_after_planner": head_response_after_planner,
        }

    def _joint_preset_planner_action(self, groups: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
        return _joint_preset_planner_action(groups)

    def _motion_plan_failure_context(
        self,
        *,
        operation: str,
        robot_actions: list[dict[str, dict[str, Any]]],
        motion: JogMotionConfig,
        arm: ArmSpec | None = None,
        current_pose: Transform3D | None = None,
        target_pose: Transform3D | None = None,
        current_pose_error: str | None = None,
        preset_name: str | None = None,
        include_head: bool | None = None,
        target_joint_positions: dict[str, float] | None = None,
        underlying_error: str | None = None,
        planner_result: int | None = None,
        diagnostic_joint_names: tuple[str, ...] = UPPER_BODY_JOINT_NAMES,
        enable_com_check: bool = False,
    ) -> dict[str, Any]:
        context: dict[str, Any] = {
            "operation": operation,
            "backend": self.control_backend,
            "request_common_kwargs": _motion_plan_common_kwargs(motion, enable_com_check=enable_com_check),
            "motion": _motion_plan_config_dict(motion),
            "robot_actions": robot_actions,
            "collision_protection": self.collision_protection,
            "status_snapshot": self._planner_status_snapshot(diagnostic_joint_names),
            "hint": (
                "GDK only returns the generic MotionPlanRequest failed string here. "
                "Check status_snapshot for motor/motion-control errors; if status is healthy, "
                "try a smaller step or inspect collision/IK/timeout causes in motion-control logs."
            ),
        }
        if arm is not None:
            context["arm"] = {"name": arm.name, "ee_frame": arm.ee_frame}
        if current_pose is not None:
            context["current_pose"] = current_pose.to_dict()
        if target_pose is not None:
            context["target_pose"] = target_pose.to_dict()
        if current_pose is not None and target_pose is not None:
            delta_rotation_rad = current_pose.angle_to(target_pose)
            context["delta"] = {
                "translation_m": current_pose.distance_to(target_pose),
                "rotation_rad": delta_rotation_rad,
                "rotation_deg": math.degrees(delta_rotation_rad),
            }
        if current_pose_error is not None:
            context["current_pose_error"] = current_pose_error
        if preset_name is not None:
            context["preset_name"] = preset_name
        if include_head is not None:
            context["include_head"] = include_head
        if target_joint_positions is not None:
            context["target_joint_positions"] = target_joint_positions
        if underlying_error is not None:
            context["underlying_error"] = underlying_error
        if planner_result is not None:
            context["planner_result"] = planner_result
        return context

    def _planner_status_snapshot(self, joint_names: tuple[str, ...]) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        try:
            snapshot["whole_body_status"] = self.context.robot.get_whole_body_status()
        except Exception as exc:
            snapshot["whole_body_status_error"] = str(exc)
        try:
            motion_status = self.context.robot.get_motion_control_status()
            snapshot["motion_control_status"] = {
                "frame_names": list(getattr(motion_status, "frame_names", [])),
            }
        except Exception as exc:
            snapshot["motion_control_status_error"] = str(exc)
        try:
            snapshot["joint_states"] = _joint_state_diagnostics(self.context.robot.get_joint_states(), joint_names)
        except Exception as exc:
            snapshot["joint_states_error"] = str(exc)
        return snapshot


class GDKStrictMotionPlanRobotInterface(GDKMotionPlanRobotInterface):
    """EEF jog backend using MotionControl Cartesian linear control_type=7."""

    @property
    def control_backend(self) -> str:
        return "strict-motion-plan"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {
            "env_collision": True,
            "self_collision": True,
            "com_check": False,
            "source": "dds MotionControl control_type=7 Cartesian linear control",
            "post_execute_verification": True,
            "request_topic": MOTION_CONTROL_SERVICE_REQUEST_TOPIC,
            "response_topic": MOTION_CONTROL_SERVICE_RESPONSE_TOPIC,
            "control_type": STRICT_MOTION_CONTROL_TYPE_LINEAR,
            "frame": STRICT_MOTION_CONTROL_FRAME,
        }

    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        current = self.current_pose(arm)
        publisher, request_type, retarget_type, pose_type = self._motion_control_service_publisher()
        self._ensure_motion_control_service_subscriber()
        request_id = f"g2_motion_control_ui.strict.{uuid4().hex}"
        event = threading.Event()
        pending: dict[str, Any] = {"event": event, "response": None}
        with self._motion_control_service_lock:
            self._motion_control_service_pending[request_id] = pending
        try:
            request = request_type()
            request.uuid = request_id
            t_now = time.time()
            try:
                request.header.stamp.sec = int(t_now)
                request.header.stamp.nanosec = int((t_now - int(t_now)) * 1e9)
            except AttributeError:
                pass
            try:
                request.header.frame_id = STRICT_MOTION_CONTROL_FRAME
            except AttributeError:
                pass
            request.speed_scale = float(motion.strict_motion_plan_speed_scale)
            retarget = retarget_type()
            retarget.group_id = _motion_control_group_id(arm, retarget_type)
            retarget.control_type = STRICT_MOTION_CONTROL_TYPE_LINEAR
            retarget.frame_id = STRICT_MOTION_CONTROL_FRAME
            retarget.target_frame_names.append(arm.ee_frame)
            retarget.target_frame_poses.append(_pose_pb_from_transform(pose_type, target))
            request.retarget_groups.append(retarget)
            publisher.publish(request)
            timeout_s = max(0.1, float(motion.strict_motion_plan_response_timeout_s))
            if not event.wait(timeout_s):
                raise MotionControlError(
                    f"strict MotionControl response timeout after {timeout_s:.1f}s",
                    kind="strict_motion_plan_timeout",
                    context=self._strict_motion_control_context(
                        arm=arm,
                        current_pose=current,
                        target_pose=target,
                        request_id=request_id,
                        request_summary=_strict_motion_control_request_summary(arm, target, motion),
                    ),
                )
            response = pending.get("response")
        finally:
            with self._motion_control_service_lock:
                self._motion_control_service_pending.pop(request_id, None)
        if response is None:
            raise MotionControlError(
                "strict MotionControl returned no response",
                kind="strict_motion_plan_failed",
                context=self._strict_motion_control_context(
                    arm=arm,
                    current_pose=current,
                    target_pose=target,
                    request_id=request_id,
                    request_summary=_strict_motion_control_request_summary(arm, target, motion),
                ),
            )
        error_code = int(getattr(response, "error_code", -1))
        error_msg = str(getattr(response, "error_msg", ""))
        if error_code != MOTION_CONTROL_SERVICE_SUCCESS:
            raise MotionControlError(
                f"strict MotionControl failed: error_code={error_code} error_msg={error_msg}",
                kind="strict_motion_plan_failed",
                context=self._strict_motion_control_context(
                    arm=arm,
                    current_pose=current,
                    target_pose=target,
                    request_id=request_id,
                    request_summary=_strict_motion_control_request_summary(arm, target, motion),
                    response={"error_code": error_code, "error_msg": error_msg},
                ),
            )
        final_pose = self.current_pose(arm)
        verification = strict_motion_plan_verification(current, target, final_pose, motion)
        response_payload = {
            "backend": self.control_backend,
            "method": "dds MotionControl control_type=7",
            "request_topic": MOTION_CONTROL_SERVICE_REQUEST_TOPIC,
            "response_topic": MOTION_CONTROL_SERVICE_RESPONSE_TOPIC,
            "uuid": request_id,
            "frame": STRICT_MOTION_CONTROL_FRAME,
            "group_id": _motion_control_group_id(arm, retarget_type),
            "control_type": STRICT_MOTION_CONTROL_TYPE_LINEAR,
            "target_frame_name": arm.ee_frame,
            "speed_scale": float(motion.strict_motion_plan_speed_scale),
            "response_timeout_s": max(0.1, float(motion.strict_motion_plan_response_timeout_s)),
            "env_collision": True,
            "self_collision": True,
            "com_check": False,
            "response": {"error_code": error_code, "error_msg": error_msg},
            "post_execute_verification": verification,
            "collision_note": "MotionControl control_type=7 uses the robot's Cartesian linear controller; request does not disable collision avoidance.",
        }
        if not verification["ok"]:
            raise MotionControlError(
                "strict MotionControl drift check failed",
                kind="strict_motion_plan_drift_exceeded",
                context=self._strict_motion_control_context(
                    arm=arm,
                    current_pose=current,
                    target_pose=target,
                    final_pose=final_pose,
                    request_id=request_id,
                    request_summary=_strict_motion_control_request_summary(arm, target, motion),
                    response=response_payload["response"],
                    verification=verification,
                ),
            )
        return response_payload

    def _motion_control_service_publisher(self) -> tuple[Any, Any, Any, Any]:
        try:
            from mc_msgs_pb.mc_service_pb2 import MotionControlRequest
            from genie_msgs_pb.msg.RetargetInfo_pb2 import RetargetInfo
            from geometry_msgs_pb.msg.Pose_pb2 import Pose
        except Exception as exc:
            raise StrictMotionPlanBackendUnavailable(
                f"MotionControl protobuf types are not available: {exc}"
            ) from exc
        if self._motion_control_service_publisher_cache is not None:
            return self._motion_control_service_publisher_cache, MotionControlRequest, RetargetInfo, Pose

        dds = self._gripper_dds()
        self._ensure_motion_control_service_dds_node(dds)
        self._motion_control_service_publisher_cache = self._motion_control_service_dds_node.create_publisher(
            MOTION_CONTROL_SERVICE_REQUEST_TOPIC,
            MotionControlRequest,
            self._gripper_dds_qos(dds),
        )
        return self._motion_control_service_publisher_cache, MotionControlRequest, RetargetInfo, Pose

    def _ensure_motion_control_service_subscriber(self) -> Any:
        try:
            from mc_msgs_pb.mc_service_pb2 import MotionControlResponse
        except Exception as exc:
            raise StrictMotionPlanBackendUnavailable(
                f"MotionControlResponse protobuf is not available: {exc}"
            ) from exc
        if self._motion_control_service_subscriber_cache is not None:
            return self._motion_control_service_subscriber_cache

        dds = self._gripper_dds()
        self._ensure_motion_control_service_dds_node(dds)
        subscriber = self._motion_control_service_dds_node.create_subscriber(
            MOTION_CONTROL_SERVICE_RESPONSE_TOPIC,
            MotionControlResponse,
            self._gripper_dds_qos(dds),
            self._handle_motion_control_service_response,
        )
        if subscriber is None:
            raise StrictMotionPlanBackendUnavailable(
                f"could not subscribe {MOTION_CONTROL_SERVICE_RESPONSE_TOPIC}"
            )
        self._motion_control_service_subscriber_cache = subscriber
        return subscriber

    def _handle_motion_control_service_response(self, response: Any, msg_info: Any = None) -> None:
        del msg_info
        request_id = str(getattr(response, "uuid", ""))
        if not request_id:
            return
        with self._motion_control_service_lock:
            pending = self._motion_control_service_pending.get(request_id)
        if pending is None:
            return
        pending["response"] = response
        pending["event"].set()

    def _ensure_motion_control_service_dds_node(self, dds: Any) -> None:
        if self._motion_control_service_dds_node is None:
            self._motion_control_service_dds_node = dds.Node("g2_motion_control_strict_eef")

    def _strict_motion_control_context(
        self,
        *,
        arm: ArmSpec,
        current_pose: Transform3D,
        target_pose: Transform3D,
        request_id: str,
        request_summary: dict[str, Any],
        final_pose: Transform3D | None = None,
        response: dict[str, Any] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context: dict[str, Any] = {
            "operation": "strict_eef_jog",
            "backend": self.control_backend,
            "arm": arm.__dict__,
            "uuid": request_id,
            "request": request_summary,
            "current_pose": current_pose.to_dict(),
            "target_pose": target_pose.to_dict(),
            "collision_protection": self.collision_protection,
        }
        if final_pose is not None:
            context["final_pose"] = final_pose.to_dict()
        if response is not None:
            context["response"] = response
        if verification is not None:
            context["verification"] = verification
        try:
            context["status_snapshot"] = self._status_snapshot(UPPER_BODY_JOINT_NAMES)
        except Exception as exc:
            context["status_snapshot_error"] = str(exc)
        return context


class GDKDeltaEndEffectorPlannerRobotInterface(GDKMotionPlanRobotInterface):
    """Direct EEF jog backend with planner-backed joint and preset controls."""

    @property
    def control_backend(self) -> str:
        return "eef-delta"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {
            "env_collision": False,
            "self_collision": False,
            "source": "EEF jog uses end_effector_pose_control without collision checks",
            "eef_jog": {
                "env_collision": False,
                "self_collision": False,
                "method": "end_effector_pose_control",
            },
            "joint_position_and_presets": {
                "env_collision": True,
                "self_collision": True,
                "method": "motion_plan_request first; preset restore auto may fall back to direct joint-position control",
                "fallback_env_collision": False,
                "fallback_self_collision": False,
            },
        }

    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        response = GDKDirectEndEffectorRobotInterface.move_to(self, arm, target, motion)
        response["mode"] = "base_frame_delta_eef"
        response["collision_note"] = "EEF delta backend bypasses motion planner and collision checks"
        return response


def _joint_preset_planner_action(groups: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    action: dict[str, dict[str, Any]] = {}
    if groups["waist"]:
        action["waist"] = {"control_type": "ABS_JOINT", "action_data": groups["waist"]}
    if groups["left_arm"]:
        action["left_arm"] = {"control_type": "ABS_JOINT", "action_data": groups["left_arm"]}
    if groups["right_arm"]:
        action["right_arm"] = {"control_type": "ABS_JOINT", "action_data": groups["right_arm"]}
    return action


def _motion_plan_request_compat(
    robot: Any,
    robot_actions: list[dict[str, dict[str, Any]]],
    motion: JogMotionConfig,
    *,
    enable_com_check: bool = False,
) -> tuple[int, str]:
    common_kwargs = _motion_plan_common_kwargs(motion, enable_com_check=enable_com_check)
    try:
        return (
            robot.motion_plan_request(
                robot_actions,
                **common_kwargs,
                trajectory_reference_time=motion.planner_trajectory_reference_time_s,
            ),
            "trajectory_reference_time",
        )
    except TypeError as exc:
        if "motion_plan_request" not in str(exc):
            raise
    return (
        robot.motion_plan_request(
            robot_actions,
            **common_kwargs,
            speed=motion.planner_speed,
            acceleration_limit=motion.planner_acceleration_limit,
        ),
        "speed_acceleration_limit",
    )


def _motion_plan_common_kwargs(motion: JogMotionConfig, *, enable_com_check: bool = False) -> dict[str, Any]:
    return {
        "robot_link": "base_link",
        "move_type": motion.planner_move_type,
        "timeout": motion.planner_timeout_s,
        "enable_env_collision": True,
        "enable_self_collision": True,
        "enable_com_check": bool(enable_com_check),
        "log_level": 2,
    }


def _motion_plan_config_dict(motion: JogMotionConfig) -> dict[str, Any]:
    return {
        "planner_move_type": motion.planner_move_type,
        "planner_trajectory_reference_time_s": motion.planner_trajectory_reference_time_s,
        "planner_speed": motion.planner_speed,
        "planner_timeout_s": motion.planner_timeout_s,
        "planner_acceleration_limit": motion.planner_acceleration_limit,
    }


def _manual_joint_verify_tolerance(requested_delta_rad: float) -> float:
    requested_delta = abs(float(requested_delta_rad))
    if requested_delta <= 0.0:
        return MANUAL_JOINT_VERIFY_TOLERANCE_RAD
    return min(
        MANUAL_JOINT_VERIFY_TOLERANCE_RAD,
        max(MANUAL_JOINT_VERIFY_MIN_TOLERANCE_RAD, requested_delta * MANUAL_JOINT_VERIFY_DELTA_FRACTION),
    )


def _joint_state_diagnostics(raw_states: Any, joint_names: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(raw_states, dict):
        return [{"raw": raw_states}]
    names = set(joint_names)
    diagnostics: list[dict[str, Any]] = []
    for raw_state in raw_states.get("states", []):
        if not isinstance(raw_state, dict):
            continue
        name = str(raw_state.get("name", ""))
        if not name or name not in names:
            continue
        entry: dict[str, Any] = {"name": name}
        for key in (
            "position",
            "motor_position",
            "velocity",
            "error_code",
            "error",
            "motor_error",
            "mc_error",
            "status",
            "mode",
        ):
            if key in raw_state:
                entry[key] = raw_state[key]
        diagnostics.append(entry)
    return diagnostics


def _diagnostic_joint_error_meaning(joint_name: str, error_code: int | None) -> str:
    if error_code in (None, 0):
        return ""
    body_head_meanings, arm_meanings = _diagnostic_joint_error_meaning_maps()
    if joint_name in LEFT_ARM_JOINT_NAMES or joint_name in RIGHT_ARM_JOINT_NAMES:
        return arm_meanings.get(int(error_code), "")
    if joint_name in WAIST_JOINT_NAMES or joint_name in HEAD_JOINT_NAMES:
        return _diagnostic_body_head_joint_error_meaning(int(error_code), body_head_meanings)
    return ""


def _diagnostic_body_head_joint_error_meaning(error_code: int, meanings: dict[int, str]) -> str:
    exact = meanings.get(error_code)
    if exact:
        return exact
    known_flags = [code for code in meanings if code > 0 and code & (code - 1) == 0]
    known_mask = 0
    for code in known_flags:
        known_mask |= code
    if not known_flags or error_code & ~known_mask:
        return ""
    parts = [meanings[code] for code in sorted(known_flags) if error_code & code]
    return "；".join(parts)


@lru_cache(maxsize=1)
def _diagnostic_joint_error_meaning_maps() -> tuple[dict[int, str], dict[int, str]]:
    doc_path_value = os.environ.get(DIAGNOSTIC_JOINT_ERROR_CODE_DOC_ENV)
    if not doc_path_value:
        return {}, {}
    doc_path = Path(doc_path_value)
    if not doc_path.exists():
        return {}, {}
    body_head_meanings: dict[int, str] = {}
    arm_meanings: dict[int, str] = {}
    section: Literal["body_head", "arm"] | None = None
    try:
        lines = doc_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}, {}
    for line in lines:
        if line.startswith("## 头部和腰部关节错误码"):
            section = "body_head"
            continue
        if line.startswith("## 手臂关节错误码"):
            section = "arm"
            continue
        if section is None or not line.startswith("| `0x"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) < 4:
            continue
        try:
            code = int(_diagnostic_clean_markdown(columns[1]), 0)
        except ValueError:
            continue
        meaning = _diagnostic_format_error_meaning(columns[2], columns[3])
        if not meaning:
            continue
        if section == "body_head":
            body_head_meanings[code] = meaning
        else:
            arm_meanings[code] = meaning
    return body_head_meanings, arm_meanings


@lru_cache(maxsize=1)
def _diagnostic_global_fault_meanings() -> dict[int, str]:
    path_value = os.environ.get(DIAGNOSTIC_ROBOT_FAULT_CODES_JSON_ENV)
    if not path_value:
        return {}
    path = Path(path_value)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    meanings: dict[int, str] = {}
    modules = payload.get("modules") if isinstance(payload, dict) else None
    if not isinstance(modules, dict):
        return meanings
    for module in modules.values():
        faults = module.get("faults") if isinstance(module, dict) else None
        if not isinstance(faults, list):
            continue
        for fault in faults:
            if not isinstance(fault, dict):
                continue
            try:
                code = int(str(fault.get("value", "")), 0)
            except ValueError:
                continue
            description = _diagnostic_clean_markdown(str(fault.get("description") or ""))
            if description:
                meanings[code] = description
    return meanings


def _diagnostic_global_fault_meaning(value: Any) -> str:
    numeric = _coerce_int(value)
    if numeric in (None, 0):
        return ""
    return _diagnostic_global_fault_meanings().get(numeric, "")


def _diagnostic_format_error_meaning(summary: str, reason: str) -> str:
    summary_text = _diagnostic_clean_markdown(summary)
    reason_text = _diagnostic_clean_markdown(reason)
    if reason_text and reason_text != "-":
        return f"{summary_text}；原因：{reason_text}" if summary_text else reason_text
    return summary_text


def _diagnostic_clean_markdown(value: str) -> str:
    text = value.replace("<br />", "；").replace("<br/>", "；").replace("<br>", "；")
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    return None


def build_robot_diagnostics(
    *,
    whole_body_status: Any | None = None,
    upper_body_joint_states: Any | None = None,
    upper_body_joint_state_dds: Any | None = None,
    head_state_dds: Any | None = None,
    chassis_power_state: Any | None = None,
    chassis_joint_state: Any | None = None,
    pnc_task_state: Any | None = None,
    physical_estop_status: dict[str, Any] | None = None,
    errors: dict[str, str] | None = None,
    dds_sample_ages_s: dict[str, float] | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    read_errors = dict(errors or {})
    for source, error in read_errors.items():
        if not error:
            continue
        if source == DIAGNOSTIC_HEAD_STATE_TOPIC and "no sample" in str(error):
            continue
        issues.append(
            _diagnostic_issue(
                "warning",
                "状态读取",
                source,
                f"{source}: {error}",
                value=error,
            )
        )
    whole_body = _whole_body_diagnostics(whole_body_status)
    head_joint_states = _head_state_to_joint_states(head_state_dds)
    merged_upper_body_joint_states = _merge_joint_state_sources(
        upper_body_joint_states,
        upper_body_joint_state_dds,
        head_joint_states,
        joint_names=UPPER_BODY_JOINT_NAMES,
    )
    upper_body_sources = ["Robot.get_joint_states"]
    if upper_body_joint_state_dds is not None:
        upper_body_sources.append(DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC)
    if head_state_dds is not None:
        upper_body_sources.append(DIAGNOSTIC_HEAD_STATE_TOPIC)
    upper_body = _joint_group_diagnostics(
        merged_upper_body_joint_states,
        joint_names=UPPER_BODY_JOINT_NAMES,
        group="上半身关节",
        source=" + ".join(upper_body_sources),
        required_joint_names=UPPER_BODY_JOINT_NAMES,
        missing_joint_sources=_upper_body_missing_joint_sources(),
        missing_sample_sources={DIAGNOSTIC_HEAD_STATE_TOPIC} if head_state_dds is None else set(),
    )
    chassis_joints = _joint_group_diagnostics(
        chassis_joint_state,
        joint_names=None,
        group="底盘关节",
        source=DIAGNOSTIC_CHASSIS_JOINT_STATE_TOPIC,
    )
    chassis_power = _chassis_power_diagnostics(chassis_power_state)
    physical_estop = _physical_estop_diagnostics(physical_estop_status)
    pnc_task = _pnc_task_diagnostics(pnc_task_state)
    for group in (whole_body, physical_estop, upper_body, chassis_joints, chassis_power, pnc_task):
        issues.extend(group.get("issues", []))
    severity = "ok"
    if any(issue.get("severity") == "error" for issue in issues):
        severity = "error"
    elif issues:
        severity = "warning"
    return {
        "summary": {
            "severity": severity,
            "ok": severity == "ok",
            "issue_count": len(issues),
            "error_count": sum(1 for issue in issues if issue.get("severity") == "error"),
            "warning_count": sum(1 for issue in issues if issue.get("severity") == "warning"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        "issues": issues,
        "whole_body": whole_body,
        "physical_estop": physical_estop,
        "upper_body_joints": upper_body,
        "chassis_joints": chassis_joints,
        "chassis_power": chassis_power,
        "pnc_task": pnc_task,
        "dds_sample_ages_s": _jsonable(dds_sample_ages_s or {}),
    }


def _whole_body_diagnostics(raw_status: Any | None) -> dict[str, Any]:
    if raw_status is None:
        return {"available": False, "source": "Robot.get_whole_body_status", "issues": []}
    status_fields = (
        "right_arm_error",
        "left_arm_error",
        "right_end_error",
        "left_end_error",
        "waist_error",
        "lift_error",
        "neck_error",
        "chassis_error",
    )
    control_fields = (
        "right_arm_control",
        "left_arm_control",
        "right_arm_estop",
        "left_arm_estop",
        "right_end_model",
        "left_end_model",
        "right_arm_type",
        "left_arm_type",
        "urdf_type",
    )
    values: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []
    for field in status_fields + control_fields:
        value = _object_field(raw_status, field)
        values[field] = _jsonable(value)
    for field in status_fields:
        value = _optional_int_field(raw_status, field)
        if value not in (None, 0):
            issues.append(
                _diagnostic_issue(
                    "error",
                    "全身状态",
                    field,
                    f"{field} 报错：{value}",
                    value=value,
                )
            )
    for field in ("right_arm_estop", "left_arm_estop"):
        if bool(_object_field(raw_status, field, False)):
            issues.append(
                _diagnostic_issue(
                    "error",
                    "全身状态",
                    field,
                    f"{field} 已触发",
                    value=True,
                )
            )
    return {
        "available": True,
        "source": "Robot.get_whole_body_status",
        "values": values,
        "issues": issues,
    }


def _joint_group_diagnostics(
    raw_states: Any | None,
    *,
    joint_names: tuple[str, ...] | None,
    group: str,
    source: str,
    required_joint_names: tuple[str, ...] = (),
    missing_joint_sources: dict[str, str] | None = None,
    missing_sample_sources: set[str] | None = None,
) -> dict[str, Any]:
    if raw_states is None and not required_joint_names:
        return {"available": False, "source": source, "joints": [], "issues": []}
    joints = _normalize_joint_states(raw_states, joint_names=joint_names) if raw_states is not None else []
    issues: list[dict[str, Any]] = []
    for joint in joints:
        name = str(joint.get("name", ""))
        error_code = _optional_int_field(joint, "error_code")
        if error_code not in (None, 0):
            meaning = _diagnostic_joint_error_meaning(name, error_code)
            if meaning:
                joint["diagnostic_note"] = meaning
            issues.append(
                _diagnostic_issue(
                    "error",
                    group,
                    name or "unknown_joint",
                    f"{name or 'unknown_joint'} error_code={error_code}",
                    value=error_code,
                    details={"joint": joint},
                    meaning=meaning,
                )
            )
        joint["status"] = "error" if error_code not in (None, 0) else "ok"
    present_joint_names = {str(joint.get("name", "")) for joint in joints}
    missing_joint_names = [name for name in required_joint_names if name not in present_joint_names]
    missing_joint_sources = missing_joint_sources or {}
    missing_sample_sources = missing_sample_sources or set()
    source_to_missing_joints: dict[str, list[str]] = {}
    for name in missing_joint_names:
        source_to_missing_joints.setdefault(missing_joint_sources.get(name, source), []).append(name)
    for missing_source, names in source_to_missing_joints.items():
        if missing_source in missing_sample_sources:
            issues.append(
                _diagnostic_issue(
                    "error",
                    group,
                    missing_source,
                    _missing_source_message(missing_source, names),
                    value="no sample received yet",
                    meaning=_missing_source_meaning(missing_source),
                )
            )
    for name in missing_joint_names:
        missing_source = missing_joint_sources.get(name, source)
        missing_note = _missing_joint_note(name)
        missing_joint = {
            "name": name,
            "status": "error",
            "error_code": None,
            "diagnostic_note": missing_note,
            "source": missing_source,
        }
        _add_diagnostic_joint_metadata(missing_joint, name)
        joints.append(missing_joint)
        issues.append(
            _diagnostic_issue(
                "error",
                group,
                name,
                f"{name} 状态缺失",
                value="missing",
                details={"joint": missing_joint},
                meaning=missing_note,
            )
        )
    return {
        "available": True,
        "source": source,
        "count": len(joints),
        "error_count": sum(1 for joint in joints if joint.get("status") == "error"),
        "joints": joints,
        "issues": issues,
    }


def _merge_joint_state_sources(
    primary_states: Any | None,
    *fallback_states: Any | None,
    joint_names: tuple[str, ...],
) -> dict[str, Any] | None:
    raw_state_sources = (primary_states, *fallback_states)
    if all(raw_states is None for raw_states in raw_state_sources):
        return None
    merged_by_name: dict[str, dict[str, Any]] = {}
    for raw_states in raw_state_sources:
        if raw_states is None:
            continue
        for joint in _normalize_joint_states(raw_states, joint_names=joint_names):
            name = str(joint.get("name", ""))
            if name and name not in merged_by_name:
                merged_by_name[name] = dict(joint)
    ordered = [merged_by_name[name] for name in joint_names if name in merged_by_name]
    return {"states": ordered}


def _upper_body_missing_joint_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for name in UPPER_BODY_JOINT_NAMES:
        sources[name] = DIAGNOSTIC_HEAD_STATE_TOPIC if name in HEAD_JOINT_NAMES else DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC
    return sources


def _missing_joint_note(joint_name: str) -> str:
    group = _diagnostic_joint_group(joint_name)
    if group == "头部":
        return "头部关节状态缺失"
    if group == "躯干":
        return "躯干关节状态缺失"
    if group in ("左臂", "右臂"):
        return "手臂关节状态缺失"
    return "关节状态缺失"


def _missing_source_message(source: str, missing_joint_names: list[str]) -> str:
    if source == DIAGNOSTIC_HEAD_STATE_TOPIC:
        return f"{source} 无样本，无法确认头部关节状态"
    if source == DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC:
        return f"{source} 无样本，无法确认上半身关节状态"
    return f"{source} 无样本，无法确认 {len(missing_joint_names)} 个关节状态"


def _missing_source_meaning(source: str) -> str:
    if source == DIAGNOSTIC_HEAD_STATE_TOPIC:
        return "头部状态数据缺失"
    if source == DIAGNOSTIC_UPPER_BODY_JOINT_STATE_TOPIC:
        return "上半身关节状态数据缺失"
    return "关节状态数据缺失"


def _head_state_to_joint_states(raw_state: Any | None) -> dict[str, Any] | None:
    if raw_state is None:
        return None
    motor_states = _object_field(raw_state, "motor_states", []) or []
    if not isinstance(motor_states, list):
        return {"states": []}
    raw_names = _object_field(raw_state, "name", []) or []
    if not isinstance(raw_names, list):
        raw_names = []
    states: list[dict[str, Any]] = []
    for index, motor in enumerate(motor_states):
        raw_name = str(raw_names[index]) if index < len(raw_names) else ""
        joint_name = _head_state_joint_name(raw_name, index)
        if not joint_name:
            continue
        entry: dict[str, Any] = {"name": joint_name}
        position = _optional_float_field(motor, "position")
        if position is not None:
            entry["position"] = position
        velocity = _optional_float_field(motor, "velocity")
        if velocity is not None:
            entry["velocity"] = velocity
        current = _optional_float_field(motor, "current")
        if current is not None:
            entry["motor_current"] = current
        voltage = _optional_float_field(motor, "voltage")
        if voltage is not None:
            entry["voltage"] = voltage
        temperature = _optional_float_field(motor, "temperature")
        if temperature is not None:
            entry["temperature"] = temperature
        error_code = _optional_int_field(motor, "err_code")
        if error_code is not None:
            entry["error_code"] = error_code
        status = _optional_int_field(motor, "status")
        if status is not None:
            entry["mode"] = status
        states.append(entry)
    return {"states": states}


def _head_state_joint_name(raw_name: str, index: int) -> str:
    normalized = raw_name.strip().lower()
    if normalized in HEAD_STATE_JOINT_NAME_ALIASES:
        return HEAD_STATE_JOINT_NAME_ALIASES[normalized]
    if 0 <= index < len(HEAD_STATE_INDEX_TO_JOINT_NAME):
        return HEAD_STATE_INDEX_TO_JOINT_NAME[index]
    return ""


def _normalize_joint_states(raw_states: Any, *, joint_names: tuple[str, ...] | None) -> list[dict[str, Any]]:
    names_filter = set(joint_names) if joint_names is not None else None
    states = _object_field(raw_states, "states")
    if isinstance(states, list):
        joints: list[dict[str, Any]] = []
        for state in states:
            if not isinstance(state, dict):
                continue
            name = str(state.get("name", ""))
            if names_filter is not None and name not in names_filter:
                continue
            entry = {"name": name}
            for field in DIAGNOSTIC_JOINT_STATE_FIELDS:
                if field in state:
                    entry[field] = _jsonable(state[field])
            if "position" not in entry and "motor_position" in state:
                entry["position"] = _jsonable(state["motor_position"])
            _add_diagnostic_joint_metadata(entry, name)
            joints.append(entry)
        return joints
    names = _object_field(raw_states, "name", []) or []
    if not isinstance(names, list):
        return []
    joints = []
    for index, raw_name in enumerate(names):
        name = str(raw_name)
        if names_filter is not None and name not in names_filter:
            continue
        entry = {"name": name}
        for field in DIAGNOSTIC_JOINT_STATE_FIELDS:
            values = _object_field(raw_states, field)
            if isinstance(values, list) and index < len(values):
                entry[field] = _jsonable(values[index])
        motor_positions = _object_field(raw_states, "motor_position")
        if "position" not in entry and isinstance(motor_positions, list) and index < len(motor_positions):
            entry["position"] = _jsonable(motor_positions[index])
        _add_diagnostic_joint_metadata(entry, name)
        joints.append(entry)
    return joints


def _add_diagnostic_joint_metadata(entry: dict[str, Any], joint_name: str) -> None:
    group = _diagnostic_joint_group(joint_name)
    if group:
        entry["joint_group"] = group
    position = _optional_float_field(entry, "position")
    if position is not None:
        entry["position_deg"] = math.degrees(position)
    _add_diagnostic_joint_limits(entry, joint_name)


def _diagnostic_joint_group(joint_name: str) -> str:
    if joint_name in WAIST_JOINT_NAMES:
        return "躯干"
    if joint_name in HEAD_JOINT_NAMES:
        return "头部"
    if joint_name in LEFT_ARM_JOINT_NAMES:
        return "左臂"
    if joint_name in RIGHT_ARM_JOINT_NAMES:
        return "右臂"
    return ""


def _add_diagnostic_joint_limits(entry: dict[str, Any], joint_name: str) -> None:
    limits = JOINT_LIMITS_RAD.get(joint_name)
    if limits is None:
        return
    lower, upper = limits
    entry["lower_limit_rad"] = lower
    entry["upper_limit_rad"] = upper
    entry["lower_limit_deg"] = math.degrees(lower)
    entry["upper_limit_deg"] = math.degrees(upper)


def _chassis_power_diagnostics(raw_state: Any | None) -> dict[str, Any]:
    if raw_state is None:
        return {"available": False, "source": "Robot.get_chassis_power_state", "issues": []}
    issues: list[dict[str, Any]] = []
    fault_fields = {
        "battery_power_supply_button_fault_state": ("主电源按键故障", ("battery_main_power_switch_fault_state",)),
        "charge_plug_input_short_circuit_fault_state": ("充电口短路故障", ()),
        "charge_plug_input_open_circuit_fault_state": ("充电口反接/开路故障", ()),
        "power_48v_bus_power_on_fault_state": ("48V 总线上电故障", ()),
        "power_poe_bus_power_on_fault_state": ("POE 总线上电故障", ()),
        "chassis_board_12v_output_fault_state": ("底盘板 12V 输出故障", ()),
        "chassis_board_5v_output_fault_state": ("底盘板 5V 输出故障", ()),
        "chassis_power_board_fault_state": ("底盘电源板故障码", ()),
    }
    fault_values: dict[str, Any] = {}
    for field, (label, aliases) in fault_fields.items():
        value = _optional_int_any(raw_state, field, *aliases)
        fault_values[field] = value
        if value not in (None, 0):
            issues.append(
                _diagnostic_issue(
                    "error",
                    "底盘电源",
                    field,
                    f"{label}: {value}",
                    value=value,
                    meaning=_diagnostic_global_fault_meaning(value),
                )
            )
    power_states = _chassis_power_state_values(raw_state)
    batteries = _chassis_battery_diagnostics(raw_state)
    for battery in batteries:
        for fault in battery.get("faults", []):
            issues.append(fault)
    return {
        "available": True,
        "source": "Robot.get_chassis_power_state",
        "power_states": power_states,
        "fault_values": fault_values,
        "charge_plug": {
            "insert_state": _optional_int_field(raw_state, "charge_plug_insert_state"),
            "input_voltage_v": _optional_float_field(raw_state, "charge_plug_input_voltage"),
            "input_current_a": _optional_float_field(raw_state, "charge_plug_input_current"),
        },
        "power_board": {
            "temperature_c": _optional_float_field(raw_state, "chassis_power_board_temperature"),
            "software_version": _jsonable(_object_field(raw_state, "power_board_software_version")),
            "hardware_version": _jsonable(_object_field(raw_state, "power_board_hardware_version")),
            "serial_number": _jsonable(_object_field(raw_state, "power_board_serial_number")),
        },
        "batteries": batteries,
        "issues": issues,
    }


def _chassis_power_state_values(raw_state: Any) -> dict[str, Any]:
    fields = {
        "battery_power_supply_button_state": ("battery_main_power_switch_state",),
        "chassis_power_board_power_state": ("chassis_power_board_state",),
        "chassis_left_traction_motor_power_state": (),
        "chassis_right_traction_motor_power_state": (),
        "chassis_left_steering_motor_power_state": (),
        "chassis_right_steering_motor_power_state": (),
        "chassis_lidar1_power_state": (),
        "chassis_lidar2_power_state": (),
        "chassis_ultrasonic_radar_power_state": (),
        "chassis_tof_camera_power_state": (),
        "chassis_ethernet_switch_power_state": (),
        "chassis_output_power_state": ("chassis_external_power_output_state",),
        "battery_power_switch_power_state": ("battery_main_power_output_switch_state",),
        "chassis_led_strip_power_state": (),
    }
    return {field: _optional_int_any(raw_state, field, *aliases) for field, aliases in fields.items()}


def _chassis_battery_diagnostics(raw_state: Any) -> list[dict[str, Any]]:
    battery_states = _object_field(raw_state, "battery_states", []) or []
    batteries: list[dict[str, Any]] = []
    for index, battery in enumerate(battery_states):
        faults: list[dict[str, Any]] = []
        fault_fields = {
            "short_circuit_fault_state": ("电池短路故障", ("battery_bms_short_circuit_fault_state", "battery_short_circuit_fault_state")),
            "open_circuit_fault_state": ("电池开路故障", ("battery_bms_open_circuit_fault_state", "battery_open_circuit_fault_state")),
            "other_fault_state": ("电池其他故障码", ("battery_bms_other_fault_state", "battery_other_fault_state")),
            "outside_open_circuit_fault_state": (
                "电池外部输出开路故障",
                ("battery_outside_open_circuit_fault_state",),
            ),
            "input_fault_state": ("电池输入故障", ("battery_input_fault_state",)),
        }
        fault_values: dict[str, Any] = {}
        for field, (label, aliases) in fault_fields.items():
            value = _optional_int_any(battery, *aliases)
            fault_values[field] = value
            if value not in (None, 0):
                faults.append(
                    _diagnostic_issue(
                        "error",
                        "底盘电池",
                        f"battery_{index}.{field}",
                        f"电池 {index + 1} {label}: {value}",
                        value=value,
                        meaning=_diagnostic_global_fault_meaning(value),
                    )
                )
        batteries.append(
            {
                "index": index,
                "soc_percent": _optional_float_any(battery, "battery_bms_soc", "battery_soc"),
                "soh_percent": _optional_int_any(battery, "battery_bms_soh", "battery_soh"),
                "voltage_v": _optional_float_any(battery, "battery_bms_output_voltage", "battery_output_voltage"),
                "current_a": _optional_float_any(battery, "battery_bms_output_current", "battery_output_current"),
                "charging_current_a": _optional_float_any(
                    battery,
                    "battery_bms_charge_current",
                    "battery_charging_current",
                ),
                "temperature_c": _optional_float_any(battery, "battery_bms_temperature", "battery_temperature"),
                "charge_or_discharge": _optional_int_any(battery, "battery_bms_charge_or_discharge", "battery_charging_status"),
                "switch_state": _optional_int_any(battery, "battery_bms_switch_power_state", "battery_switch_state"),
                "unlock_state": _optional_int_field(battery, "battery_unlock_state"),
                "outside_connection": _optional_int_field(battery, "battery_outside_connection"),
                "charge_mos_power_state": _optional_int_any(
                    battery,
                    "battery_charge_mos_power_state",
                    "battery_charging_mos_switch_state",
                ),
                "fault_values": fault_values,
                "faults": faults,
            }
        )
    return batteries


def _pnc_task_diagnostics(raw_state: Any | None) -> dict[str, Any]:
    if raw_state is None:
        return {"available": False, "source": DIAGNOSTIC_PNC_TASK_STATE_TOPIC, "issues": []}
    state = _optional_int_field(raw_state, "state")
    task_type = _optional_int_field(raw_state, "type")
    payload = {
        "id": _jsonable(_object_field(raw_state, "id")),
        "state": state,
        "state_label": PNC_TASK_STATE_LABELS.get(state, f"UNKNOWN({state})" if state is not None else None),
        "type": task_type,
        "type_label": PNC_TASK_TYPE_LABELS.get(task_type, f"UNKNOWN({task_type})" if task_type is not None else None),
        "message": _jsonable(_object_field(raw_state, "message", "")),
    }
    issues: list[dict[str, Any]] = []
    if state == 8:
        issues.append(
            _diagnostic_issue(
                "error",
                "底盘 PNC",
                "task_state",
                f"PNC task failed: {payload['message'] or state}",
                value=state,
                details=payload,
            )
        )
    return {
        "available": True,
        "source": DIAGNOSTIC_PNC_TASK_STATE_TOPIC,
        "state": payload,
        "issues": issues,
    }


def build_physical_estop_status(
    *,
    chest_power_state: Any | None = None,
    power_mode_state: Any | None = None,
    errors: dict[str, str] | None = None,
    sample_ages_s: dict[str, float] | None = None,
) -> dict[str, Any]:
    button_req = _optional_int_field(chest_power_state, "emergency_stop_button_req")
    button_fault_state = _optional_int_field(chest_power_state, "emergency_stop_button_fault_state")
    power_state = _optional_int_field(power_mode_state, "power_state")
    charge_state = _optional_int_field(power_mode_state, "charge_state")
    robot_estop = power_state == 5
    available = button_req is not None or button_fault_state is not None or power_state is not None
    triggered = robot_estop or button_req not in (None, 0)
    fault = button_fault_state not in (None, 0)
    if triggered:
        state = "triggered"
        label = "急停已触发"
    elif available:
        state = "ok"
        label = "急停正常"
    else:
        state = "unknown"
        label = "急停未知"

    evidence: dict[str, Any] = {}
    if power_state is not None or charge_state is not None:
        evidence["power_mode"] = {
            "source": PHYSICAL_ESTOP_POWER_MODE_TOPIC,
            "power_state": power_state,
            "power_state_label": POWER_MODE_LABELS.get(
                power_state,
                f"UNKNOWN({power_state})" if power_state is not None else None,
            ),
            "charge_state": charge_state,
            "charge_state_label": CHARGE_STATE_LABELS.get(
                charge_state,
                f"UNKNOWN({charge_state})" if charge_state is not None else None,
            ),
            "is_robot_estop": robot_estop,
            "sample_age_s": (sample_ages_s or {}).get(PHYSICAL_ESTOP_POWER_MODE_TOPIC),
        }

    return {
        "available": available,
        "state": state,
        "label": label,
        "power_state": power_state,
        "power_state_label": POWER_MODE_LABELS.get(
            power_state,
            f"UNKNOWN({power_state})" if power_state is not None else None,
        ),
        "charge_state": charge_state,
        "charge_state_label": CHARGE_STATE_LABELS.get(
            charge_state,
            f"UNKNOWN({charge_state})" if charge_state is not None else None,
        ),
        "button_req": button_req,
        "button_fault_state": button_fault_state,
        "triggered": triggered,
        "fault": fault,
        "source": PHYSICAL_ESTOP_CHEST_POWER_TOPIC,
        "sample_age_s": (sample_ages_s or {}).get(PHYSICAL_ESTOP_CHEST_POWER_TOPIC),
        "evidence": evidence,
        "errors": dict(errors or {}),
    }


def _physical_estop_diagnostics(status: dict[str, Any] | None) -> dict[str, Any]:
    if status is None:
        return {"available": False, "source": "physical_estop_status", "fields": [], "issues": []}
    fields = [
        _diagnostic_state_field(
            "power_state",
            status.get("power_state"),
            POWER_MODE_LABELS,
            source=PHYSICAL_ESTOP_POWER_MODE_TOPIC,
        ),
        _diagnostic_state_field(
            "charge_state",
            status.get("charge_state"),
            CHARGE_STATE_LABELS,
            source=PHYSICAL_ESTOP_POWER_MODE_TOPIC,
        ),
        _diagnostic_state_field(
            "emergency_stop_button_req",
            status.get("button_req"),
            {0: "未触发", 1: "已触发"},
            source=PHYSICAL_ESTOP_CHEST_POWER_TOPIC,
        ),
        _diagnostic_state_field(
            "emergency_stop_button_fault_state",
            status.get("button_fault_state"),
            {0: "正常", 1: "故障"},
            source=PHYSICAL_ESTOP_CHEST_POWER_TOPIC,
        ),
    ]
    issues: list[dict[str, Any]] = []
    power_state = _optional_int_field(status, "power_state")
    button_req = _optional_int_field(status, "button_req")
    button_fault_state = _optional_int_field(status, "button_fault_state")
    if power_state == 5:
        issues.append(
            _diagnostic_issue(
                "error",
                "急停",
                "power_state",
                "急停已触发",
                value=power_state,
                meaning=POWER_MODE_LABELS.get(power_state, ""),
            )
        )
    if button_req not in (None, 0):
        issues.append(
            _diagnostic_issue(
                "error",
                "急停",
                "emergency_stop_button_req",
                "急停按钮已触发",
                value=button_req,
                meaning="已触发",
            )
        )
    if button_fault_state not in (None, 0):
        issues.append(
            _diagnostic_issue(
                "error",
                "急停",
                "emergency_stop_button_fault_state",
                "急停按钮故障",
                value=button_fault_state,
                meaning="故障",
            )
        )
    errors = status.get("errors")
    if isinstance(errors, dict):
        for source, error in errors.items():
            if error:
                issues.append(
                    _diagnostic_issue(
                        "warning",
                        "急停",
                        str(source),
                        f"{source}: {error}",
                        value=error,
                    )
                )
    return {
        "available": bool(status.get("available")),
        "source": "build_physical_estop_status",
        "state": status.get("state"),
        "label": status.get("label"),
        "fields": fields,
        "issues": issues,
        "errors": dict(errors or {}) if isinstance(errors, dict) else {},
    }


def _diagnostic_state_field(
    name: str,
    value: Any,
    labels: dict[int, str],
    *,
    source: str,
) -> dict[str, Any]:
    numeric = _optional_int_field({"value": value}, "value")
    meaning = labels.get(numeric, f"UNKNOWN({numeric})" if numeric is not None else "")
    return {
        "name": name,
        "value": _jsonable(value),
        "meaning": meaning,
        "source": source,
    }


def _diagnostic_issue(
    severity: str,
    group: str,
    code: str,
    message: str,
    *,
    value: Any = None,
    details: dict[str, Any] | None = None,
    meaning: str | None = None,
) -> dict[str, Any]:
    issue = {
        "severity": severity,
        "group": group,
        "code": code,
        "message": message,
        "value": _jsonable(value),
    }
    if meaning:
        issue["meaning"] = meaning
    if details:
        issue["details"] = _jsonable(details)
    return issue


def _protobuf_message_to_dict(message: Any) -> dict[str, Any]:
    try:
        from google.protobuf.json_format import MessageToDict  # type: ignore

        return MessageToDict(message, preserving_proto_field_name=True, use_integers_for_enums=True)
    except Exception:
        return {"raw": _jsonable(message)}


def _optional_int_any(obj: Any, *names: str) -> int | None:
    for name in names:
        value = _optional_int_field(obj, name)
        if value is not None:
            return value
    return None


def _optional_float_any(obj: Any, *names: str) -> float | None:
    for name in names:
        value = _optional_float_field(obj, name)
        if value is not None:
            return value
    return None


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def build_relative_move_dds_message(target: dict[str, dict[str, float]], *, header_id: int | None = None) -> str:
    position = target["position"]
    orientation = target["orientation_xyzw"]
    request_id = int(header_id if header_id is not None else (time.time() * 1000)) & 0xFFFFFFFF
    return (
        f"header: {{id: {request_id}}}, "
        "target: { "
        "pose: { "
        f"position: {{x: {_float_message_value(position['x'])}, y: {_float_message_value(position['y'])}, z: {_float_message_value(position['z'])}}}, "
        f"orientation: {{x: {_float_message_value(orientation['x'])}, y: {_float_message_value(orientation['y'])}, "
        f"z: {_float_message_value(orientation['z'])}, w: {_float_message_value(orientation['w'])}}} "
        '}, header: { frame_id: "base_link" } }'
    )


def _publish_relative_move_request(target: dict[str, dict[str, float]]) -> dict[str, Any]:
    dds_pub = _dds_pub_path()
    header_id = int(time.time() * 1000) & 0xFFFFFFFF
    message = build_relative_move_dds_message(target, header_id=header_id)
    command = [dds_pub, "--once", DDS_RELATIVE_MOVE_TOPIC, DDS_RELATIVE_MOVE_TYPE, message]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    response = {
        "publisher": dds_pub,
        "topic": DDS_RELATIVE_MOVE_TOPIC,
        "type": DDS_RELATIVE_MOVE_TYPE,
        "frame": "base_link",
        "header_id": header_id,
        "returncode": completed.returncode,
        "stdout": _trim_output(completed.stdout),
        "stderr": _trim_output(completed.stderr),
    }
    if completed.returncode != 0:
        raise RuntimeError(f"dds_pub relative_move failed: {response}")
    return response


def _dds_pub_path() -> str:
    path = shutil.which("dds_pub")
    if path:
        return path
    fallback = os.environ.get(DDS_PUB_PATH_ENV)
    if fallback and os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(
        f"dds_pub not found; set {DDS_PUB_PATH_ENV} or load the AgiBot Genie G2 SDK environment before starting the UI"
    )


def _pnc_task_state_dict(pnc: Any) -> dict[str, Any]:
    try:
        state = pnc.get_task_state()
    except Exception as exc:
        return {"error": str(exc)}
    return {
        "id": _jsonable(getattr(state, "id", None)),
        "state": _enum_or_value(getattr(state, "state", None)),
        "type": _enum_or_value(getattr(state, "type", None)),
        "message": _jsonable(getattr(state, "message", "")),
    }


def _chassis_relative_move_failed(response: dict[str, Any]) -> bool:
    state_after = response.get("task_state_after")
    if not isinstance(state_after, dict):
        return False
    state = state_after.get("state")
    if hasattr(state, "value"):
        state = getattr(state, "value")
    if str(state).upper() == "FAIL":
        return True
    try:
        return int(state) == 8
    except (TypeError, ValueError):
        return False


def _cancel_pnc_current_task(pnc: Any) -> dict[str, Any]:
    state = _pnc_task_state_dict(pnc)
    task_id = state.get("id")
    if task_id is None:
        return {"attempted": False, "reason": "no task id", "task_state": state}
    try:
        pnc.cancel_task(int(task_id))
        return {"attempted": True, "task_id": int(task_id), "ok": True}
    except Exception as exc:
        return {"attempted": True, "task_id": task_id, "ok": False, "error": str(exc)}


def _enum_or_value(value: Any) -> Any:
    if hasattr(value, "value"):
        return _jsonable(getattr(value, "value"))
    return _jsonable(value)


def _exception_detail(exc: Exception) -> Any:
    as_dict = getattr(exc, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return str(exc)


def _float_message_value(value: float) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"non-finite relative_move value: {value}")
    return format(numeric, ".12g")


def _trim_output(value: str, limit: int = 1000) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[:limit] + "...[truncated]"


def _redacted_emergency_command(command: list[str], *, privilege: str | None = None) -> list[str]:
    return list(command)


def _emergency_restart_requires_sudo_password(stderr: str) -> bool:
    normalized = str(stderr or "").lower()
    return "password is required" in normalized or "a password is required" in normalized


def _volatile_best_effort_dds_qos(dds: Any, *, depth: int = 5) -> Any:
    try:
        return dds.GDKQoS(
            history=dds.GDKQoSHistory.KEEP_LAST,
            depth=depth,
            reliability=dds.GDKQoSReliability.BEST_EFFORT,
            durability=dds.GDKQoSDurability.VOLATILE,
        )
    except Exception:
        try:
            return dds.GDKQoS()
        except AttributeError:
            return dds.qos()


def _unquote_identity_value(value: str) -> str:
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1].strip()
    return stripped


def _read_robot_sn(identity_path: str | None) -> tuple[str, str | None]:
    if not identity_path:
        return "Robot", None
    path = Path(identity_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return "Robot", str(path)
    fields: dict[str, str] = {}
    for line in lines:
        content = line.split("#", 1)[0].strip()
        if ":" not in content:
            continue
        key, value = content.split(":", 1)
        normalized_key = key.strip().lower()
        normalized_value = _unquote_identity_value(value)
        if normalized_key and normalized_value:
            fields[normalized_key] = normalized_value
    for key in ("aid", "sn", "serial_number", "serialnumber", "serial_num"):
        value = fields.get(key)
        if value:
            return value, str(path)
    return "Robot", str(path)


def _preset_source_is_under(preset: JointPreset, saved_dir: Path) -> bool:
    try:
        source_path = Path(preset.source_path).expanduser().resolve()
        saved_root = Path(saved_dir).expanduser().resolve()
    except Exception:
        return preset.name.startswith("saved_pose.")
    return source_path == saved_root or saved_root in source_path.parents


def _saved_preset_restore_fields(item: object, index: int) -> tuple[str, dict[str, float]]:
    if not isinstance(item, dict):
        raise ValueError(f"backup saved_joint_presets[{index}] must be a JSON object")
    raw_label = item.get("label") or item.get("name")
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ValueError(f"backup saved_joint_presets[{index}] missing label")
    raw_positions = item.get("joint_positions")
    if not isinstance(raw_positions, dict):
        raise ValueError(f"backup saved_joint_presets[{index}] missing joint_positions object")
    positions: dict[str, float] = {}
    for raw_name, raw_value in raw_positions.items():
        joint_name = str(raw_name)
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"backup saved_joint_presets[{index}] has non-numeric joint value: {joint_name}") from None
        if not math.isfinite(value):
            raise ValueError(f"backup saved_joint_presets[{index}] has non-finite joint value: {joint_name}")
        limits = JOINT_LIMITS_RAD.get(joint_name)
        if limits is not None:
            lower, upper = limits
            if value < lower - 1e-9 or value > upper + 1e-9:
                raise ValueError(f"backup saved_joint_presets[{index}] joint out of limit: {joint_name}")
        positions[joint_name] = value
    if not positions:
        raise ValueError(f"backup saved_joint_presets[{index}] has no joint positions")
    if not any(name in UPPER_BODY_JOINT_NAMES for name in positions):
        raise ValueError(f"backup saved_joint_presets[{index}] has no upper-body joint positions")
    return raw_label.strip(), positions


def _object_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _optional_float_field(obj: Any, name: str) -> float | None:
    value = _object_field(obj, name)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _optional_int_field(obj: Any, name: str) -> int | None:
    value = _object_field(obj, name)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _charging_state_from_signals(
    *,
    status: int | None = None,
    current_a: float | None = None,
    plug_inserted: bool | None = None,
    plug_current_a: float | None = None,
) -> str:
    if current_a is not None and current_a > BATTERY_CHARGING_CURRENT_THRESHOLD_A:
        return "charging"
    if status is not None:
        return "charging" if status != 0 else "not_charging"
    if plug_inserted is False:
        return "not_charging"
    if plug_current_a is not None:
        if plug_current_a > BATTERY_CHARGING_CURRENT_THRESHOLD_A:
            return "charging"
        return "not_charging"
    return "unknown"


def _positive_power_w(voltage_v: float | None, current_a: float | None) -> float | None:
    if voltage_v is None or current_a is None:
        return None
    power_w = float(voltage_v) * float(current_a)
    if not math.isfinite(power_w) or power_w <= BATTERY_CHARGING_CURRENT_THRESHOLD_A:
        return None
    return power_w


def _batteries_at_full_soc(batteries: list[Any]) -> bool:
    found = False
    for battery in batteries:
        if not isinstance(battery, dict):
            continue
        soc = _optional_float_field(battery, "soc_percent")
        if soc is None:
            return False
        found = True
        if soc < BATTERY_FULL_SOC_THRESHOLD_PERCENT:
            return False
    return found


def _battery_charge_power_w(status: dict[str, Any]) -> tuple[float | None, str | None]:
    batteries = status.get("batteries")
    if isinstance(batteries, list):
        total = 0.0
        has_battery_charging_current = False
        for battery in batteries:
            if not isinstance(battery, dict):
                continue
            charging_current = _optional_float_field(battery, "charging_current_a")
            if charging_current is not None:
                has_battery_charging_current = True
            power = _positive_power_w(
                _optional_float_field(battery, "voltage_v"),
                charging_current,
            )
            if power is not None:
                total += power
        if total > BATTERY_CHARGING_CURRENT_THRESHOLD_A:
            return total, "battery_states"
        if has_battery_charging_current or _batteries_at_full_soc(batteries):
            return None, None
    plug_power = _positive_power_w(
        _optional_float_field(status, "charge_plug_input_voltage_v"),
        _optional_float_field(status, "charge_plug_input_current_a"),
    )
    if plug_power is not None:
        return plug_power, "charge_plug"
    return None, None


def _battery_discharge_power_w(status: dict[str, Any]) -> tuple[float | None, str | None]:
    batteries = status.get("batteries")
    if not isinstance(batteries, list):
        return None, None
    total = 0.0
    for battery in batteries:
        if not isinstance(battery, dict):
            continue
        power = _positive_power_w(
            _optional_float_field(battery, "voltage_v"),
            _optional_float_field(battery, "current_a"),
        )
        if power is not None:
            total += power
    if total > BATTERY_CHARGING_CURRENT_THRESHOLD_A:
        return total, "battery_states"
    return None, None


def _estimated_full_time_h(
    status: dict[str, Any],
    *,
    battery_capacity_wh_per_battery: float,
    charge_power_w: float | None,
) -> float | None:
    if charge_power_w is None or charge_power_w <= BATTERY_CHARGING_CURRENT_THRESHOLD_A:
        return None
    if battery_capacity_wh_per_battery <= 0 or not math.isfinite(battery_capacity_wh_per_battery):
        return None
    batteries = status.get("batteries")
    if not isinstance(batteries, list) or not batteries:
        return None
    remaining_wh = 0.0
    found_soc = False
    for battery in batteries:
        if not isinstance(battery, dict):
            continue
        soc = _optional_float_field(battery, "soc_percent")
        if soc is None:
            continue
        found_soc = True
        bounded_soc = min(100.0, max(0.0, soc))
        remaining_wh += battery_capacity_wh_per_battery * (100.0 - bounded_soc) / 100.0
    if not found_soc:
        return None
    return max(0.0, remaining_wh / charge_power_w)


def _estimated_runtime_h(
    status: dict[str, Any],
    *,
    battery_capacity_wh_per_battery: float,
    discharge_power_w: float | None,
) -> float | None:
    if discharge_power_w is None or discharge_power_w <= BATTERY_CHARGING_CURRENT_THRESHOLD_A:
        return None
    if battery_capacity_wh_per_battery <= 0 or not math.isfinite(battery_capacity_wh_per_battery):
        return None
    batteries = status.get("batteries")
    if not isinstance(batteries, list) or not batteries:
        return None
    available_wh = 0.0
    found_soc = False
    for battery in batteries:
        if not isinstance(battery, dict):
            continue
        soc = _optional_float_field(battery, "soc_percent")
        if soc is None:
            continue
        found_soc = True
        bounded_soc = min(100.0, max(0.0, soc))
        available_wh += battery_capacity_wh_per_battery * bounded_soc / 100.0
    if not found_soc:
        return None
    return max(0.0, available_wh / discharge_power_w)


def battery_status_with_charge_estimate(
    status: dict[str, Any],
    *,
    battery_capacity_wh_per_battery: float,
) -> dict[str, Any]:
    enriched = dict(status)
    if not enriched.get("available", False):
        return enriched
    charge_power_w, charge_power_source = _battery_charge_power_w(enriched)
    estimated_h = _estimated_full_time_h(
        enriched,
        battery_capacity_wh_per_battery=battery_capacity_wh_per_battery,
        charge_power_w=charge_power_w,
    )
    discharge_power_w, discharge_power_source = _battery_discharge_power_w(enriched)
    estimated_runtime_h = _estimated_runtime_h(
        enriched,
        battery_capacity_wh_per_battery=battery_capacity_wh_per_battery,
        discharge_power_w=discharge_power_w,
    )
    enriched["battery_capacity_wh_per_battery"] = float(battery_capacity_wh_per_battery)
    enriched["charge_power_w"] = charge_power_w
    enriched["charge_power_source"] = charge_power_source
    enriched["estimated_full_time_h"] = estimated_h
    enriched["estimated_full_time_min"] = None if estimated_h is None else estimated_h * 60.0
    enriched["discharge_power_w"] = discharge_power_w
    enriched["discharge_power_source"] = discharge_power_source
    enriched["estimated_runtime_h"] = estimated_runtime_h
    enriched["estimated_runtime_min"] = None if estimated_runtime_h is None else estimated_runtime_h * 60.0
    return enriched


def _battery_status_from_chassis_power_state(chassis_power_state: Any) -> dict[str, Any]:
    battery_states = _object_field(chassis_power_state, "battery_states", []) or []
    plug_insert_state = _optional_int_field(chassis_power_state, "charge_plug_insert_state")
    plug_inserted = None if plug_insert_state is None else plug_insert_state != 0
    plug_input_voltage = _optional_float_field(chassis_power_state, "charge_plug_input_voltage")
    plug_input_current = _optional_float_field(chassis_power_state, "charge_plug_input_current")
    batteries: list[dict[str, Any]] = []
    for index, battery in enumerate(battery_states):
        charging_status = _optional_int_field(battery, "battery_charging_status")
        charging_current = _optional_float_field(battery, "battery_charging_current")
        charging_state = _charging_state_from_signals(status=charging_status, current_a=charging_current)
        batteries.append(
            {
                "index": index,
                "soc_percent": _optional_float_field(battery, "battery_soc"),
                "soh_percent": _optional_int_field(battery, "battery_soh"),
                "voltage_v": _optional_float_field(battery, "battery_output_voltage"),
                "current_a": _optional_float_field(battery, "battery_output_current"),
                "charging_current_a": charging_current,
                "temperature_c": _optional_float_field(battery, "battery_temperature"),
                "charging_status": charging_status,
                "charging_state": charging_state,
                "is_charging": charging_state == "charging",
                "charging_mos_switch_state": _optional_int_field(battery, "battery_charging_mos_switch_state"),
                "switch_state": _optional_int_field(battery, "battery_switch_state"),
                "unlock_state": _optional_int_field(battery, "battery_unlock_state"),
                "short_circuit_fault_state": _optional_int_field(battery, "battery_short_circuit_fault_state"),
                "open_circuit_fault_state": _optional_int_field(battery, "battery_open_circuit_fault_state"),
                "other_fault_state": _optional_int_field(battery, "battery_other_fault_state"),
            }
        )
    battery_charging_states = [battery["charging_state"] for battery in batteries]
    if any(state == "charging" for state in battery_charging_states):
        top_level_charging_state = "charging"
    elif any(state == "not_charging" for state in battery_charging_states):
        top_level_charging_state = "not_charging"
    else:
        top_level_charging_state = _charging_state_from_signals(
            plug_inserted=plug_inserted,
            plug_current_a=plug_input_current,
        )
    return {
        "available": True,
        "source": "Robot.get_chassis_power_state",
        "count": len(batteries),
        "batteries": batteries,
        "charge_plug_insert_state": plug_insert_state,
        "charge_plug_inserted": plug_inserted,
        "charge_plug_input_voltage_v": plug_input_voltage,
        "charge_plug_input_current_a": plug_input_current,
        "charging_state": top_level_charging_state,
        "is_charging": top_level_charging_state == "charging",
        "timestamp": _jsonable(_object_field(chassis_power_state, "timestamp")),
    }


class MockMotionRobotInterface(MotionRobotInterface):
    def __init__(self):
        self.poses: dict[str, Transform3D] = {
            "left": Transform3D.identity(),
            "right": Transform3D.identity(),
        }
        self.joint_positions: dict[str, float] = {
            name: 0.0
            for group in (
                WAIST_JOINT_NAMES,
                HEAD_JOINT_NAMES,
                LEFT_ARM_JOINT_NAMES,
                RIGHT_ARM_JOINT_NAMES,
                tuple(GRIPPER_JOINT_BY_ARM.values()),
            )
            for name in group
        }
        self.commands: list[tuple[str, Transform3D]] = []
        self.joint_preset_commands: list[tuple[str, bool]] = []
        self.wireless_joint_position_commands: list[tuple[str, bool]] = []
        self.gripper_commands: list[tuple[str, float]] = []
        self.chassis_relative_commands: list[dict[str, dict[str, float]]] = []
        self.whole_body_status: dict[str, Any] = {
            "timestamp": 0,
            "right_arm_error": 0,
            "left_arm_error": 0,
            "right_arm_control": False,
            "left_arm_control": False,
            "right_arm_estop": False,
            "left_arm_estop": False,
            "right_end_error": 0,
            "left_end_error": 0,
            "right_end_model": "omnipicker",
            "left_end_model": "omnipicker",
            "waist_error": 0,
            "lift_error": 0,
            "neck_error": 0,
            "chassis_error": 0,
            "urdf_type": "mock",
        }
        self.joint_error_codes: dict[str, int] = {name: 0 for name in self.joint_positions}
        self.chassis_joint_states: dict[str, dict[str, Any]] = {
            name: {
                "name": name,
                "position": 0.0,
                "motor_position": 0.0,
                "velocity": 0.0,
                "motor_current": 0.0,
                "error_code": 0,
                "mode": 0,
            }
            for name in (
                "idx112_chassis_lwheel_front_joint2",
                "idx122_chassis_lwheel_rear_joint2",
                "idx132_chassis_rwheel_front_joint2",
                "idx142_chassis_rwheel_rear_joint2",
                "idx111_chassis_lwheel_front_joint1",
                "idx121_chassis_lwheel_rear_joint1",
                "idx131_chassis_rwheel_front_joint1",
                "idx141_chassis_rwheel_rear_joint1",
            )
        }
        self.chassis_power_state: dict[str, Any] = {
            "emergency_stop_pedal_state": 0,
            "battery_power_supply_button_fault_state": 0,
            "emergency_stop_pedal_fault_state": 0,
            "chassis_power_board_power_state": 1,
            "chassis_left_traction_motor_power_state": 1,
            "chassis_right_traction_motor_power_state": 1,
            "chassis_left_steering_motor_power_state": 1,
            "chassis_right_steering_motor_power_state": 1,
            "power_48v_bus_power_on_fault_state": 0,
            "power_poe_bus_power_on_fault_state": 0,
            "chassis_board_12v_output_fault_state": 0,
            "chassis_board_5v_output_fault_state": 0,
            "chassis_power_board_fault_state": 0,
            "battery_states": [],
        }
        self.chest_power_state: dict[str, Any] = {
            "emergency_stop_button_req": 0,
            "emergency_stop_button_fault_state": 0,
        }
        self.power_mode_state: dict[str, Any] = {
            "power_state": 2,
            "charge_state": 2,
        }
        self.pnc_task_state: dict[str, Any] = {"id": 0, "state": 0, "type": 0, "message": "Task State"}
        self.current_pose_calls = 0
        self.current_joint_positions_calls: list[list[str]] = []
        self.battery_status_calls = 0
        self.physical_estop_status_calls = 0
        self.diagnostics_calls = 0

    @property
    def control_backend(self) -> str:
        return "mock"

    @property
    def collision_protection(self) -> dict[str, Any]:
        return {"env_collision": False, "self_collision": False, "source": "mock"}

    def current_pose(self, arm: ArmSpec) -> Transform3D:
        self.current_pose_calls += 1
        return self.poses[arm.name]

    def latest_image(self, arm: ArmSpec, timeout_ms: float) -> ImageFrame:
        return self.latest_image_for_camera(arm.camera_type, timeout_ms)

    def latest_image_for_camera(self, camera_type: str, timeout_ms: float) -> ImageFrame:
        return ImageFrame(b"", 1, 1, "mono8", 0)

    def move_to(self, arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
        self.commands.append((arm.name, target))
        self.poses[arm.name] = target
        return {"backend": self.control_backend, "result": 0}

    def current_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        self.current_joint_positions_calls.append(list(joint_names))
        return {name: self.joint_positions[name] for name in joint_names if name in self.joint_positions}

    def restore_joint_preset(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        enable_com_check: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        self.joint_preset_commands.append((preset.name, include_head))
        for name in preset.target_joint_names(include_head=include_head):
            self.joint_positions[name] = preset.joint_positions[name]
        return {
            "backend": self.control_backend,
            "method": "mock_joint_preset",
            "result": 0,
            "com_check": bool(enable_com_check),
        }

    def move_joint_positions_wireless(
        self,
        preset: JointPreset,
        motion: JogMotionConfig,
        *,
        include_head: bool,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        self.wireless_joint_position_commands.append((preset.name, include_head))
        for name in preset.target_joint_names(include_head=include_head):
            self.joint_positions[name] = preset.joint_positions[name]
        return {
            "backend": self.control_backend,
            "method": "mock_wireless_joint_position",
            "manual_joint_backend": MANUAL_JOINT_BACKEND_WIRELESS,
            "requested_manual_joint_backend": MANUAL_JOINT_BACKEND_WIRELESS,
            "joint_count": len(preset.target_joint_names(include_head=include_head)),
            "velocity_radps": float(motion.manual_joint_velocity_radps),
            "collision_protection": manual_joint_collision_protection(MANUAL_JOINT_BACKEND_WIRELESS),
            "result": 0,
        }

    def move_gripper(
        self,
        arm: ArmSpec,
        joint_name: str,
        target_position_rad: float,
        motion: JogMotionConfig,
    ) -> dict[str, Any]:
        self.gripper_commands.append((arm.name, float(target_position_rad)))
        self.joint_positions[joint_name] = float(target_position_rad)
        return {
            "backend": self.control_backend,
            "method": "mock_move_ee_pos",
            "joint_name": joint_name,
            "target_position_rad": float(target_position_rad),
        }

    def move_chassis_relative(self, target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
        self.chassis_relative_commands.append(target)
        return {
            "backend": self.control_backend,
            "method": "mock_relative_move",
            "relative_target": target,
        }

    def battery_status(self) -> dict[str, Any]:
        self.battery_status_calls += 1
        return {
            "available": True,
            "source": "mock",
            "count": 2,
            "charge_plug_insert_state": 1,
            "charge_plug_inserted": True,
            "charge_plug_input_voltage_v": 51.0,
            "charge_plug_input_current_a": 4.2,
            "charging_state": "charging",
            "is_charging": True,
            "batteries": [
                {
                    "index": 0,
                    "soc_percent": 88.0,
                    "voltage_v": 42.0,
                    "current_a": 0.0,
                    "charging_current_a": 2.1,
                    "charging_status": 1,
                    "charging_state": "charging",
                    "is_charging": True,
                    "temperature_c": 28.0,
                },
                {
                    "index": 1,
                    "soc_percent": 76.0,
                    "voltage_v": 41.6,
                    "current_a": 0.0,
                    "charging_current_a": 2.0,
                    "charging_status": 1,
                    "charging_state": "charging",
                    "is_charging": True,
                    "temperature_c": 29.0,
                },
            ],
        }

    def physical_estop_status(self) -> dict[str, Any]:
        self.physical_estop_status_calls += 1
        return build_physical_estop_status(
            chest_power_state=self.chest_power_state,
            power_mode_state=self.power_mode_state,
        )

    def diagnostics(self) -> dict[str, Any]:
        self.diagnostics_calls += 1
        upper_body_joint_states = {
            "states": [
                {
                    "name": name,
                    "position": position,
                    "motor_position": position,
                    "velocity": 0.0,
                    "motor_current": 0.0,
                    "error_code": self.joint_error_codes.get(name, 0),
                    "mode": 0,
                }
                for name, position in self.joint_positions.items()
            ]
        }
        return build_robot_diagnostics(
            whole_body_status=self.whole_body_status,
            upper_body_joint_states=upper_body_joint_states,
            chassis_power_state=self.chassis_power_state,
            chassis_joint_state={"states": list(self.chassis_joint_states.values())},
            pnc_task_state=self.pnc_task_state,
            physical_estop_status=build_physical_estop_status(
                chest_power_state=self.chest_power_state,
                power_mode_state=self.power_mode_state,
            ),
        )


class MotionControlService:
    def __init__(
        self,
        robot: MotionRobotInterface,
        config: MotionControlConfig,
        *,
        motion_enabled: bool = False,
        initial_arm: ArmName | None = None,
        preferences_store: PreferencesStore | None = None,
        joint_preset_library: JointPresetLibrary | None = None,
        video_recorder: VideoRecordingManager | None = None,
        eef_backends: dict[EefControlBackend, MotionRobotInterface] | None = None,
        default_eef_control_backend: EefControlBackend | None = None,
    ):
        self.robot = robot
        self.config = config
        self.motion_enabled = bool(motion_enabled)
        self._eef_backends = dict(eef_backends or {})
        self.preferences_store = preferences_store
        self.joint_preset_library = joint_preset_library or JointPresetLibrary(
            config.joint_preset_paths,
            saved_dir=config.saved_joint_preset_dir,
        )
        self.video_recorder = video_recorder or VideoRecordingManager(
            config.recording_dir,
            config.motion.recording_fps,
        )
        self.robot_sn, self.robot_identity_source = _read_robot_sn(config.robot_identity_path)
        self._step_config = step_config_for_motion(config.motion)
        runtime_defaults = default_preferences_for_motion(config.motion)
        if default_eef_control_backend is not None:
            if default_eef_control_backend not in EEF_CONTROL_BACKENDS:
                raise ValueError(f"unsupported EEF control backend: {default_eef_control_backend}")
            runtime_defaults = replace(runtime_defaults, eef_control_backend=default_eef_control_backend)
        self._preference_warnings: list[str] = []
        if preferences_store and preferences_store.path.exists():
            try:
                raw_preferences = json.loads(preferences_store.path.read_text())
            except Exception:
                raw_preferences = {}
            if isinstance(raw_preferences, dict) and raw_preferences.get("eef_control_backend") == "unsafe-ee":
                self._preference_warnings.append(
                    "EEF control backend 'unsafe-ee' was removed from the UI; migrated to 'eef-delta'."
                )
        self._preferences = preferences_store.load(defaults=runtime_defaults) if preferences_store else runtime_defaults
        self._preferences, step_preference_warnings = sanitize_step_preferences(self._preferences, config.motion)
        self._preference_warnings.extend(step_preference_warnings)
        self._validate_eef_control_backend(self._preferences.eef_control_backend)
        _validate_step_preferences(self._preferences, config.motion)
        if preferences_store and self._preference_warnings:
            self._preferences = self._save_preferences(self._preferences)
        if initial_arm is not None:
            self._preferences = self._save_preferences(self._preferences.with_updates(active_arm=initial_arm))
        self._active_arm: ArmName = self._preferences.active_arm
        self._lock = threading.Lock()
        self._diagnostics_status_cache_lock = threading.Condition()
        self._diagnostics_status_cache: dict[str, Any] | None = None
        self._diagnostics_status_cache_expires_at = 0.0
        self._diagnostics_status_refreshing = False

    @property
    def active_arm(self) -> ArmName:
        return self._active_arm

    def set_active_arm(self, arm: str) -> ArmName:
        spec = self.config.arm(arm)
        self._active_arm = spec.name  # type: ignore[assignment]
        self._preferences = self._save_preferences(self._preferences.with_updates(active_arm=self._active_arm))
        return self._active_arm

    def preferences(self) -> dict[str, Any]:
        return self._preferences.as_dict()

    def _available_eef_control_backends(self) -> tuple[EefControlBackend, ...]:
        if not self._eef_backends:
            return EEF_CONTROL_BACKENDS
        return tuple(backend for backend in EEF_CONTROL_BACKENDS if backend in self._eef_backends)

    def _validate_eef_control_backend(self, backend: EefControlBackend) -> None:
        if backend not in EEF_CONTROL_BACKENDS:
            raise ValueError(f"unsupported EEF control backend: {backend}")
        if self._eef_backends and backend not in self._eef_backends:
            available = ", ".join(self._available_eef_control_backends())
            raise ValueError(f"EEF control backend {backend!r} is not available; available: {available}")

    def _selected_eef_robot(self) -> MotionRobotInterface:
        backend = self._preferences.eef_control_backend
        if self._eef_backends:
            return self._eef_backends[backend]
        return self.robot

    def export_backup(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        created_at = now.isoformat().replace("+00:00", "Z")
        filename = f"{BACKUP_FILENAME_PREFIX}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
        with self._lock:
            saved_presets = [
                {
                    "name": preset.name,
                    "label": preset.label,
                    "joint_positions": {
                        joint_name: float(preset.joint_positions[joint_name])
                        for joint_name in sorted(preset.joint_positions)
                    },
                }
                for preset in self._saved_joint_presets_for_backup()
            ]
            payload = {
                "format": BACKUP_FORMAT,
                "created_at": created_at,
                "preferences": self._preferences.as_dict(),
                "saved_joint_presets": saved_presets,
                "counts": {
                    "saved_joint_presets": len(saved_presets),
                },
            }
        return {"filename": filename, "payload": payload}

    def restore_backup(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("backup payload must be a JSON object")
        if payload.get("format") != BACKUP_FORMAT:
            raise ValueError(f"unsupported backup format: {payload.get('format')!r}")

        preferences_payload = payload.get("preferences")
        saved_preset_payloads = payload.get("saved_joint_presets", [])
        if saved_preset_payloads is None:
            saved_preset_payloads = []
        if preferences_payload is not None and not isinstance(preferences_payload, dict):
            raise ValueError("backup preferences must be a JSON object")
        if not isinstance(saved_preset_payloads, list):
            raise ValueError("backup saved_joint_presets must be a list")
        runtime_defaults = default_preferences_for_motion(self.config.motion)
        preferences = (
            JogPreferences.from_dict(preferences_payload, strict=True, defaults=runtime_defaults)
            if preferences_payload is not None
            else None
        )
        saved_presets = [
            _saved_preset_restore_fields(item, index)
            for index, item in enumerate(saved_preset_payloads)
        ]

        restored_saved_count = 0
        preferences_restored = False
        preference_warnings: list[str] = []
        with self._lock:
            if preferences is not None:
                self.config.arm(preferences.active_arm)
                self._validate_eef_control_backend(preferences.eef_control_backend)
                preferences, preference_warnings = sanitize_step_preferences(preferences, self.config.motion)
                _validate_step_preferences(preferences, self.config.motion)
                self._preferences = self._save_preferences(preferences)
                self._active_arm = self._preferences.active_arm
                self._preference_warnings = preference_warnings
                preferences_restored = True

            save_preset = getattr(self.joint_preset_library, "save_preset", None)
            if saved_presets and not callable(save_preset):
                raise ValueError("saved preset library cannot restore saved presets")
            for label, positions in saved_presets:
                assert callable(save_preset)
                save_preset(label, positions)
                restored_saved_count += 1
            reload_library = getattr(self.joint_preset_library, "reload", None)
            if callable(reload_library):
                reload_library()

            return {
                "format": BACKUP_FORMAT,
                "message": "restored",
                "preferences_restored": preferences_restored,
                "preference_warnings": preference_warnings,
                "restored_saved_joint_preset_count": restored_saved_count,
                "preferences": self._preferences.as_dict(),
                "joint_preset_count": len(self.joint_preset_library.list_presets()),
            }

    def update_preferences(
        self,
        *,
        active_arm: str | None = None,
        linear_presets_mm: list[float] | None = None,
        angular_presets_deg: list[float] | None = None,
        chassis_distance_presets_m: list[float] | None = None,
        chassis_yaw_presets_deg: list[float] | None = None,
        chassis_yaw_presets_rad: list[float] | None = None,
        body_height_presets_mm: list[float] | None = None,
        body_shift_presets_mm: list[float] | None = None,
        waist_turn_presets_deg: list[float] | None = None,
        selected_linear_step_mm: float | None = None,
        selected_angular_step_deg: float | None = None,
        selected_chassis_distance_m: float | None = None,
        selected_chassis_yaw_deg: float | None = None,
        selected_chassis_yaw_rad: float | None = None,
        selected_body_height_step_mm: float | None = None,
        selected_body_shift_step_mm: float | None = None,
        selected_waist_turn_step_deg: float | None = None,
        manual_joint_backend: str | None = None,
        eef_control_backend: str | None = None,
        chassis_wheel_align_delay_s: float | None = None,
        body_shift_max_height_drift_m: float | None = None,
    ) -> dict[str, Any]:
        preferences = self._preferences.with_updates(
            active_arm=active_arm,
            linear_presets_mm=linear_presets_mm,
            angular_presets_deg=angular_presets_deg,
            chassis_distance_presets_m=chassis_distance_presets_m,
            chassis_yaw_presets_deg=chassis_yaw_presets_deg,
            chassis_yaw_presets_rad=chassis_yaw_presets_rad,
            body_height_presets_mm=body_height_presets_mm,
            body_shift_presets_mm=body_shift_presets_mm,
            waist_turn_presets_deg=waist_turn_presets_deg,
            selected_linear_step_mm=selected_linear_step_mm,
            selected_angular_step_deg=selected_angular_step_deg,
            selected_chassis_distance_m=selected_chassis_distance_m,
            selected_chassis_yaw_deg=selected_chassis_yaw_deg,
            selected_chassis_yaw_rad=selected_chassis_yaw_rad,
            selected_body_height_step_mm=selected_body_height_step_mm,
            selected_body_shift_step_mm=selected_body_shift_step_mm,
            selected_waist_turn_step_deg=selected_waist_turn_step_deg,
            manual_joint_backend=manual_joint_backend,
            eef_control_backend=eef_control_backend,
            chassis_wheel_align_delay_s=chassis_wheel_align_delay_s,
            body_shift_max_height_drift_m=body_shift_max_height_drift_m,
        )
        self.config.arm(preferences.active_arm)
        self._validate_eef_control_backend(preferences.eef_control_backend)
        _validate_step_preferences(preferences, self.config.motion)
        self._preferences = self._save_preferences(preferences)
        self._active_arm = self._preferences.active_arm
        return self._preferences.as_dict()

    def _manual_joint_backend(self, requested: ManualJointBackend | None = None) -> ManualJointBackend:
        backend = requested or self._preferences.manual_joint_backend
        if backend in {MANUAL_JOINT_BACKEND_WIRELESS, MANUAL_JOINT_BACKEND_LEGACY}:
            return backend
        raise ValueError(f"unsupported manual joint backend: {backend}")

    def _execute_manual_joint_preset(
        self,
        preset: JointPreset,
        *,
        backend: ManualJointBackend,
        include_head: bool,
        legacy_motion: JogMotionConfig | None = None,
        enable_com_check: bool = False,
        allow_unsafe_fallback: bool = False,
    ) -> dict[str, Any]:
        if backend == MANUAL_JOINT_BACKEND_WIRELESS:
            response = self.robot.move_joint_positions_wireless(
                preset,
                self.config.motion,
                include_head=include_head,
                allow_unsafe_fallback=allow_unsafe_fallback,
            )
            response["configured_manual_joint_backend"] = self._preferences.manual_joint_backend
            return response
        if backend == MANUAL_JOINT_BACKEND_LEGACY:
            motion = legacy_motion or self.config.motion
            response = self.robot.restore_joint_preset(
                preset,
                motion,
                include_head=include_head,
                enable_com_check=enable_com_check,
                allow_unsafe_fallback=allow_unsafe_fallback,
            )
            response["manual_joint_backend"] = MANUAL_JOINT_BACKEND_LEGACY
            response["requested_manual_joint_backend"] = backend
            response["configured_manual_joint_backend"] = self._preferences.manual_joint_backend
            response["collision_protection"] = manual_joint_collision_protection(
                MANUAL_JOINT_BACKEND_LEGACY,
                com_check=enable_com_check,
            )
            return response
        raise ValueError(f"unsupported manual joint backend: {backend}")

    def _manual_joint_dry_run_response(
        self,
        *,
        backend: ManualJointBackend,
        execution: str,
        enable_com_check: bool = False,
    ) -> dict[str, Any]:
        return {
            "backend": self.robot.control_backend,
            "dry_run": True,
            "manual_joint_backend": backend,
            "requested_manual_joint_backend": backend,
            "configured_manual_joint_backend": self._preferences.manual_joint_backend,
            "collision_protection": manual_joint_collision_protection(backend, com_check=enable_com_check),
            "manual_joint_execution": execution,
        }

    def _status_sections(self, sections: str | list[str] | tuple[str, ...] | set[str] | None) -> set[str] | None:
        if sections is None:
            return None
        if isinstance(sections, str):
            raw_sections = sections.split(",")
        else:
            raw_sections = list(sections)
        requested = {str(section).strip() for section in raw_sections if str(section).strip()}
        if not requested or "all" in requested:
            return None
        return {section for section in requested if section in STATUS_SECTIONS}

    def _diagnostics_status_payload_uncached(self) -> dict[str, Any]:
        try:
            diagnostics = self.robot.diagnostics()
        except Exception as exc:
            diagnostics = build_robot_diagnostics(errors={"diagnostics": str(exc)})
        return {"diagnostics": diagnostics}

    def _diagnostics_status_payload(self) -> dict[str, Any]:
        with self._diagnostics_status_cache_lock:
            cached = self._diagnostics_status_cache
            if cached is not None and time.monotonic() < self._diagnostics_status_cache_expires_at:
                return dict(cached)
            if self._diagnostics_status_refreshing:
                while self._diagnostics_status_refreshing:
                    self._diagnostics_status_cache_lock.wait()
                cached = self._diagnostics_status_cache
                if cached is not None and time.monotonic() < self._diagnostics_status_cache_expires_at:
                    return dict(cached)
            self._diagnostics_status_refreshing = True

        payload: dict[str, Any] | None = None
        try:
            payload = self._diagnostics_status_payload_uncached()
            return dict(payload)
        finally:
            with self._diagnostics_status_cache_lock:
                if payload is not None:
                    self._diagnostics_status_cache = dict(payload)
                    self._diagnostics_status_cache_expires_at = time.monotonic() + DIAGNOSTICS_STATUS_CACHE_TTL_S
                self._diagnostics_status_refreshing = False
                self._diagnostics_status_cache_lock.notify_all()

    def _base_status_payload(self) -> dict[str, Any]:
        eef_robot = self._selected_eef_robot()
        manual_backend = self._preferences.manual_joint_backend
        manual_wireless = manual_backend == MANUAL_JOINT_BACKEND_WIRELESS
        manual_collision = manual_joint_collision_protection(manual_backend)
        return {
            "robot_sn": self.robot_sn,
            "robot_identity_source": self.robot_identity_source,
            "active_arm": self._active_arm,
            "motion_enabled": self.motion_enabled,
            "control_backend": eef_robot.control_backend,
            "base_control_backend": self.robot.control_backend,
            "eef_control_backend": self._preferences.eef_control_backend,
            "eef_control_backend_options": list(self._available_eef_control_backends()),
            "collision_protection": eef_robot.collision_protection,
            "preferences": self._preferences.as_dict(),
            "preference_warnings": list(self._preference_warnings),
            "step_config": self._step_config,
            "preferences_path": str(self.preferences_store.path) if self.preferences_store else None,
            "joint_preset_sources": self.joint_preset_library.source_paths,
            "saved_joint_preset_dir": str(self.joint_preset_library.saved_dir)
            if isinstance(self.joint_preset_library, JointPresetLibrary) and self.joint_preset_library.saved_dir is not None
            else None,
            "joint_preset_count": len(self.joint_preset_library.list_presets()),
            "joint_preset_errors": self.joint_preset_library.errors,
            "camera_feeds": self.camera_feeds(),
            "preset_restore_control": {
                "method": "auto preset restore backend"
                if self.config.motion.preset_restore_backend == "auto"
                else self.config.motion.preset_restore_backend,
                "configured_backend": self.config.motion.preset_restore_backend,
                "backend_order": [
                    "planner",
                    TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                    "joint-position-service",
                    "joint-control-request",
                ],
                "joint_position_request_topic": JOINT_POSITION_SERVICE_REQUEST_TOPIC,
                "joint_position_response_topic": JOINT_POSITION_SERVICE_RESPONSE_TOPIC,
                "response_timeout_s": self.config.motion.preset_restore_response_timeout_s,
                "collision_note": (
                    "auto keeps planner first; if planner fails it tries the wireless-terminal MotionPlan path before direct joint-position fallback"
                ),
            },
            "manual_joint_control": {
                "method": "wireless_terminal_motion_plan_with_feedback_verification"
                if manual_wireless
                else "legacy_restore_joint_preset",
                "configured_backend": manual_backend,
                "backend_options": [MANUAL_JOINT_BACKEND_WIRELESS, MANUAL_JOINT_BACKEND_LEGACY],
                "wireless_primary_backend": TERMINAL_JOINT_MOTION_PLAN_BACKEND,
                "wireless_move_type": TERMINAL_JOINT_MOVE_TYPE,
                "joint_position_request_topic": JOINT_POSITION_SERVICE_REQUEST_TOPIC,
                "joint_position_response_topic": JOINT_POSITION_SERVICE_RESPONSE_TOPIC,
                "wireless_fallback_backend_order": ["joint-position-service", "joint-control-request"],
                "velocity_radps": self.config.motion.manual_joint_velocity_radps,
                "lifetime_margin_s": self.config.motion.manual_joint_lifetime_margin_s,
                "min_lifetime_s": self.config.motion.manual_joint_min_lifetime_s,
                "feedback_tolerance_deg": math.degrees(MANUAL_JOINT_VERIFY_TOLERANCE_RAD),
                "env_collision": manual_collision["env_collision"],
                "self_collision": manual_collision["self_collision"],
                "com_check": manual_collision.get("com_check", False),
                "direct_fallback": manual_collision["direct_fallback"],
                "collision_note": manual_collision["source"],
            },
            "strict_motion_plan_control": {
                "method": "dds MotionControl control_type=7 Cartesian linear control",
                "request_topic": MOTION_CONTROL_SERVICE_REQUEST_TOPIC,
                "response_topic": MOTION_CONTROL_SERVICE_RESPONSE_TOPIC,
                "frame": STRICT_MOTION_CONTROL_FRAME,
                "control_type": STRICT_MOTION_CONTROL_TYPE_LINEAR,
                "speed_scale": self.config.motion.strict_motion_plan_speed_scale,
                "response_timeout_s": self.config.motion.strict_motion_plan_response_timeout_s,
                "position_tolerance_m": self.config.motion.strict_motion_plan_position_tolerance_m,
                "rotation_tolerance_rad": self.config.motion.strict_motion_plan_rotation_tolerance_rad,
                "rotation_tolerance_deg": math.degrees(self.config.motion.strict_motion_plan_rotation_tolerance_rad),
                "env_collision": True,
                "self_collision": True,
                "collision_note": "strict EEF mode uses the AgiBot Genie G2 MotionControl Cartesian linear controller and does not set disable_collision_avoidance",
            },
            "chassis_control": {
                "modes": ["ackermann", "crab"],
                "method": "auto chassis backend" if self.config.motion.chassis_backend == "auto" else self.config.motion.chassis_backend,
                "configured_backend": self.config.motion.chassis_backend,
                "frame": "base_link",
                "translation_unit": "m",
                "yaw_unit": "deg",
                "max_translation_m": self.config.motion.max_chassis_translation_m,
                "max_yaw_deg": math.degrees(self.config.motion.max_chassis_yaw_rad),
                "max_yaw_rad": self.config.motion.max_chassis_yaw_rad,
                "linear_speed_mps": self.config.motion.chassis_linear_speed_mps,
                "angular_speed_radps": self.config.motion.chassis_angular_speed_radps,
                "twist_rate_hz": self.config.motion.chassis_twist_rate_hz,
                "stop_repeat": self.config.motion.chassis_stop_repeat,
                "wheel_align_delay_s": self._preferences.chassis_wheel_align_delay_s,
                "auto_backend_order": ["relative-move-gdk", "relative-move-dds", "twist-pulse"],
                "collision_note": "chassis jog is manual small-step control and does not provide planner obstacle avoidance",
            },
            "body_height_control": {
                "method": "wireless_terminal_motion_plan_control"
                if manual_wireless
                else "planner_joint_position_control",
                "execution_path": "waist-only wireless-terminal MotionPlan path with direct fallback"
                if manual_wireless
                else "waist-only restore_joint_preset path with forced planner backend",
                "preset_restore_backend": manual_backend if manual_wireless else BODY_HEIGHT_PRESET_RESTORE_BACKEND,
                "configured_manual_joint_backend": manual_backend,
                "configured_preset_restore_backend": self.config.motion.preset_restore_backend,
                "backend_order": [TERMINAL_JOINT_MOTION_PLAN_BACKEND, "joint-position-service", "joint-control-request"]
                if manual_wireless
                else [BODY_HEIGHT_PRESET_RESTORE_BACKEND],
                "height_unit": "m",
                "input_unit": "mm",
                "controlled_joint_names": list(BODY_HEIGHT_JOINT_NAMES),
                "held_joint_names": list(WAIST_JOINT_NAMES[3:]),
                "max_single_step_m": self.config.motion.body_height_max_single_step_m,
                "waypoint_height_step_m": self.config.motion.body_height_waypoint_height_step_m,
                "max_waypoint_joint_delta_rad": self.config.motion.body_height_max_waypoint_joint_delta_rad,
                "curve_tolerance_rad": self.config.motion.body_height_curve_tolerance_rad,
                "env_collision": manual_collision["env_collision"],
                "self_collision": manual_collision["self_collision"],
                "direct_fallback": manual_collision["direct_fallback"],
                "collision_note": (
                    "body height uses the wireless-terminal MotionPlan path by default; direct fallback does not expose planner collision checks"
                    if manual_wireless
                    else "body height legacy mode uses planner-backed waist ABS_JOINT restore with env/self collision checks"
                ),
            },
            "body_shift_control": {
                "method": "wireless_terminal_motion_plan_control"
                if manual_wireless
                else "planner_joint_position_control",
                "execution_path": "waist-only wireless-terminal MotionPlan path with direct fallback"
                if manual_wireless
                else "waist-only restore_joint_preset path with forced planner backend and COM check",
                "preset_restore_backend": manual_backend if manual_wireless else BODY_SHIFT_PRESET_RESTORE_BACKEND,
                "configured_manual_joint_backend": manual_backend,
                "configured_preset_restore_backend": self.config.motion.preset_restore_backend,
                "backend_order": [TERMINAL_JOINT_MOTION_PLAN_BACKEND, "joint-position-service", "joint-control-request"]
                if manual_wireless
                else [BODY_SHIFT_PRESET_RESTORE_BACKEND],
                "translation_unit": "m",
                "input_unit": "mm",
                "controlled_joint_names": list(BODY_HEIGHT_JOINT_NAMES),
                "held_joint_names": list(WAIST_JOINT_NAMES[3:]),
                "max_single_step_m": self.config.motion.body_shift_max_single_step_m,
                "waypoint_x_step_m": self.config.motion.body_shift_waypoint_x_step_m,
                "max_waypoint_joint_delta_rad": self.config.motion.body_shift_max_waypoint_joint_delta_rad,
                "upright_tolerance_rad": self.config.motion.body_shift_upright_tolerance_rad,
                "max_height_drift_m": self._preferences.body_shift_max_height_drift_m,
                "max_height_drift_limit_m": self.config.motion.body_shift_max_height_drift_m,
                "env_collision": manual_collision["env_collision"],
                "self_collision": manual_collision["self_collision"],
                "com_check": bool(manual_collision.get("com_check", False)) if manual_wireless else True,
                "direct_fallback": manual_collision["direct_fallback"],
                "collision_note": (
                    "body shift uses the wireless-terminal MotionPlan path by default; direct fallback does not expose planner collision or COM checks"
                    if manual_wireless
                    else "body shift legacy mode uses planner-backed waist ABS_JOINT restore with env/self collision and COM checks"
                ),
            },
            "waist_turn_control": {
                "method": "wireless_terminal_motion_plan_control"
                if manual_wireless
                else "planner_joint_position_control",
                "execution_path": "waist-only wireless-terminal MotionPlan path with direct fallback"
                if manual_wireless
                else "waist turn restore_joint_preset path with forced planner backend, arm restore targets, and COM check",
                "preset_restore_backend": manual_backend if manual_wireless else WAIST_TURN_PRESET_RESTORE_BACKEND,
                "configured_manual_joint_backend": manual_backend,
                "configured_preset_restore_backend": self.config.motion.preset_restore_backend,
                "backend_order": [TERMINAL_JOINT_MOTION_PLAN_BACKEND, "joint-position-service", "joint-control-request"]
                if manual_wireless
                else [WAIST_TURN_PRESET_RESTORE_BACKEND],
                "input_unit": "deg",
                "angle_unit": "rad",
                "controlled_joint_names": [WAIST_TURN_JOINT_NAME],
                "held_waist_joint_names": list(WAIST_JOINT_NAMES[:4]),
                "restored_arm_joint_names": [] if manual_wireless else list(WAIST_TURN_ARM_JOINT_NAMES),
                "not_commanded_arm_joint_names": list(WAIST_TURN_ARM_JOINT_NAMES) if manual_wireless else [],
                "max_single_rotation_rad": self.config.motion.waist_turn_max_single_rotation_rad,
                "max_single_rotation_deg": math.degrees(self.config.motion.waist_turn_max_single_rotation_rad),
                "env_collision": manual_collision["env_collision"],
                "self_collision": manual_collision["self_collision"],
                "com_check": bool(manual_collision.get("com_check", False)) if manual_wireless else True,
                "direct_fallback": manual_collision["direct_fallback"],
                "collision_note": (
                    "waist turn uses the wireless-terminal MotionPlan path by default; direct fallback commands waist joints only and does not expose planner collision or COM checks"
                    if manual_wireless
                    else "waist turn legacy mode uses planner-backed ABS_JOINT restore with env/self collision and COM checks; the final target restores both arms to their pre-turn joint positions"
                ),
            },
            "gripper_control": {
                "method": "auto gripper backend"
                if self.config.motion.gripper_backend == "auto"
                else self.config.motion.gripper_backend,
                "configured_backend": self.config.motion.gripper_backend,
                "cached_auto_backend": getattr(self.robot, "_gripper_auto_backend_cache", None),
                "backend_order": ["move-end-effector-joint", "joint-servo", "move-ee-pos", "dds-ee-command"],
                "target_type": GRIPPER_TARGET_TYPE,
                "ee_command_topics": dict(GRIPPER_EE_COMMAND_TOPIC_BY_ARM),
                "opening_unit": "percent",
                "joint_unit": "rad",
                "open_position_rad": GRIPPER_OPEN_RAD,
                "closed_position_rad": GRIPPER_CLOSED_RAD,
                "velocity_radps": self.config.motion.gripper_velocity_radps,
                "control_period_s": self.config.motion.gripper_control_period_s,
                "dds_command_duration_s": self.config.motion.gripper_dds_command_duration_s,
                "left_joint": GRIPPER_JOINT_BY_ARM["left"],
                "right_joint": GRIPPER_JOINT_BY_ARM["right"],
                "left_group": GRIPPER_TOOL_GROUP_BY_ARM["left"],
                "right_group": GRIPPER_TOOL_GROUP_BY_ARM["right"],
                "completion_confirmation": {
                    "schema_version": 1,
                    "modes": ["target", "target_or_stable"],
                    "feedback_source": "Robot.get_end_state().*.end_states[].position",
                    "target_tolerance_rad": GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD,
                    "target_sample_count": GRIPPER_COMPLETION_TARGET_SAMPLE_COUNT,
                    "poll_period_s": GRIPPER_COMPLETION_POLL_S,
                    "stable_window_s": GRIPPER_COMPLETION_STABLE_WINDOW_S,
                    "stable_tolerance_rad": GRIPPER_COMPLETION_STABLE_TOLERANCE_RAD,
                    "minimum_motion_rad": GRIPPER_COMPLETION_MIN_MOTION_RAD,
                },
            },
            "left": self.config.left.__dict__,
            "right": self.config.right.__dict__,
        }

    def status(self, sections: str | list[str] | tuple[str, ...] | set[str] | None = None) -> dict[str, Any]:
        requested = self._status_sections(sections)
        if requested is None:
            requested = set(STATUS_SECTIONS)
        payload: dict[str, Any] = {}
        if "base" in requested:
            payload.update(self._base_status_payload())
        if "video_recording" in requested:
            payload["video_recording"] = self.video_recording_status()
        if "battery" in requested:
            try:
                payload["battery_status"] = battery_status_with_charge_estimate(
                    self.robot.battery_status(),
                    battery_capacity_wh_per_battery=self.config.battery_capacity_wh_per_battery,
                )
            except Exception as exc:
                payload["battery_status"] = {"available": False, "batteries": [], "error": str(exc)}
        if "physical_estop" in requested:
            try:
                payload["physical_estop_status"] = self.robot.physical_estop_status()
            except Exception as exc:
                payload["physical_estop_status"] = build_physical_estop_status(errors={"physical_estop": str(exc)})
        if "diagnostics" in requested:
            payload.update(self._diagnostics_status_payload())
        if "eef_pose" in requested:
            arm = self.config.arm(self._active_arm)
            eef_robot = self._selected_eef_robot()
            try:
                payload["current_pose"] = eef_robot.current_pose(arm).to_dict()
                payload["healthy"] = True
            except Exception as exc:
                payload["healthy"] = False
                payload["error"] = str(exc)
        joint_dependent_sections = {"joints", "body_height", "body_shift", "waist_turn"} & requested
        if joint_dependent_sections:
            try:
                current_joint_positions = self.robot.current_joint_positions(list(UPPER_BODY_JOINT_NAMES))
                if "joints" in requested:
                    payload["current_joint_positions"] = current_joint_positions
                if "body_height" in requested:
                    payload["body_height"] = self.body_height_status(current_joint_positions)
                if "body_shift" in requested:
                    payload["body_shift"] = self.body_shift_status(current_joint_positions)
                if "waist_turn" in requested:
                    payload["waist_turn"] = self.waist_turn_status(current_joint_positions)
            except Exception as exc:
                payload["joint_position_error"] = str(exc)
        if "gripper" in requested:
            try:
                payload["current_gripper_positions"] = self.robot.current_joint_positions(list(GRIPPER_JOINT_BY_ARM.values()))
            except Exception as exc:
                payload["gripper_position_error"] = str(exc)
        return payload

    def emergency_restart_system_service(self) -> dict[str, Any]:
        service_name = (
            self.config.emergency_restart_service
            or os.environ.get(EMERGENCY_RESTART_SERVICE_ENV)
            or DEFAULT_EMERGENCY_RESTART_SERVICE
        )
        if not service_name:
            raise MotionControlError(
                "emergency restart service is not configured",
                kind="emergency_restart_service_not_configured",
                context={
                    "hint": f"pass --emergency-restart-service or set {EMERGENCY_RESTART_SERVICE_ENV}",
                },
            )
        return self._restart_system_service(service_name)

    def _restart_system_service(self, service_name: str) -> dict[str, Any]:
        if os.geteuid() == 0:
            command = ["systemctl", "restart", service_name]
            privilege = "root"
        else:
            command = ["sudo", "-n", "systemctl", "restart", service_name]
            privilege = "sudo-noninteractive"
        started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        completed = self._run_emergency_restart_command(command, service_name=service_name)

        response = {
            "service": service_name,
            "command": _redacted_emergency_command(command, privilege=privilege),
            "privilege": privilege,
            "started_at": started_at,
            "returncode": completed.returncode,
            "stdout": _trim_output(completed.stdout),
            "stderr": _trim_output(completed.stderr),
        }
        if (
            completed.returncode != 0
            and privilege == "sudo-noninteractive"
            and _emergency_restart_requires_sudo_password(completed.stderr)
        ):
            response["hint"] = (
                "Run the UI process as root or configure a NOPASSWD sudoers rule limited to "
                f"systemctl restart {service_name}."
            )
            raise MotionControlError(
                "emergency restart requires a restricted passwordless sudo rule",
                kind="emergency_restart_permission_denied",
                context=response,
            )
        if completed.returncode != 0:
            raise MotionControlError(
                f"failed to restart {service_name}",
                kind="emergency_restart_failed",
                context=response,
            )
        return {
            "executed": True,
            "message": f"{service_name} restarted",
            **response,
        }

    def _run_emergency_restart_command(
        self,
        command: list[str],
        *,
        service_name: str,
    ) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except FileNotFoundError as exc:
            raise MotionControlError(
                "emergency restart command is unavailable",
                kind="emergency_restart_unavailable",
                context={
                    "service": service_name,
                    "command": _redacted_emergency_command(command),
                    "underlying_error": str(exc),
                },
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise MotionControlError(
                "emergency restart command timed out",
                kind="emergency_restart_timeout",
                context={
                    "service": service_name,
                    "command": _redacted_emergency_command(command),
                    "timeout_s": 10.0,
                    "stdout": _trim_output(exc.stdout or ""),
                    "stderr": _trim_output(exc.stderr or ""),
                },
            ) from exc

    def latest_image(self) -> ImageFrame:
        return self.robot.latest_image(self.config.arm(self._active_arm), self.config.camera_timeout_ms)

    def camera_feeds(self) -> dict[str, dict[str, str]]:
        return {
            "head": {"label": "头顶", "camera_type": self.config.head_camera_type},
            "left": {"label": "左手", "camera_type": self.config.left.camera_type},
            "right": {"label": "右手", "camera_type": self.config.right.camera_type},
        }

    def start_video_recording(self) -> dict[str, Any]:
        return self.video_recorder.start(self.camera_feeds(), self.latest_image_for_feed)

    def stop_video_recording(self) -> dict[str, Any]:
        return self.video_recorder.stop()

    def video_recording_status(self) -> dict[str, Any]:
        return self.video_recorder.status()

    def camera_type_for_feed(self, feed: str) -> str:
        feeds = self.camera_feeds()
        try:
            return feeds[feed]["camera_type"]
        except KeyError:
            raise ValueError(f"unknown video feed: {feed}") from None

    def latest_image_for_feed(self, feed: str) -> ImageFrame:
        return self.robot.latest_image_for_camera(self.camera_type_for_feed(feed), self.config.camera_timeout_ms)

    def jog(self, command: JogCommand) -> JogResult:
        arm = self.config.arm(command.arm)
        with self._lock:
            eef_robot = self._selected_eef_robot()
            current = eef_robot.current_pose(arm)
            target = apply_base_frame_jog(current, command)
            validate_single_jog(current, target, self.config.motion)
            if self.motion_enabled and command.confirm_motion:
                eef_robot.check_healthy()
                control_response = eef_robot.move_to(arm, target, self.config.motion)
                executed = True
                message = "executed"
            else:
                control_response = {
                    "backend": eef_robot.control_backend,
                    "dry_run": True,
                    "collision_protection": eef_robot.collision_protection,
                }
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return JogResult(
                arm=command.arm,
                axis=command.axis,
                value=command.value,
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                current_pose=current,
                target_pose=target,
                message=message,
                control_backend=eef_robot.control_backend,
                control_response=control_response,
            )

    def joint_jog(self, command: JointJogCommand) -> JointJogResult:
        joint_name = command.joint_name
        if command.unit != "deg":
            raise ValueError("joint jog expects unit=deg")
        group_names = joint_group_names(joint_name)
        with self._lock:
            backend = self._manual_joint_backend(command.backend)
            current = self.robot.current_joint_positions(list(group_names))
            missing = [name for name in group_names if name not in current]
            if missing:
                raise ValueError(f"missing current joint positions: {missing}")
            target = dict(current)
            requested_target = current[joint_name] + math.radians(command.value)
            target[joint_name], clip_info = clip_joint_target_to_limits(joint_name, requested_target)
            preset = JointPreset(
                name=f"joint_jog.{joint_name}",
                label=f"joint jog {joint_name}",
                source_path="runtime",
                joint_positions=target,
            )
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self._execute_manual_joint_preset(
                    preset,
                    backend=backend,
                    include_head=True,
                    legacy_motion=replace(self.config.motion, preset_restore_backend="auto"),
                    allow_unsafe_fallback=command.allow_unsafe_fallback,
                )
                control_response["manual_joint_execution"] = (
                    "wireless_terminal_motion_plan_control"
                    if backend == MANUAL_JOINT_BACKEND_WIRELESS
                    else "legacy_restore_joint_preset"
                )
                control_response["joint_limit_clip"] = clip_info
                executed = True
                message = "executed"
            else:
                control_response = self._manual_joint_dry_run_response(
                    backend=backend,
                    execution=(
                        "wireless_terminal_motion_plan_control"
                        if backend == MANUAL_JOINT_BACKEND_WIRELESS
                        else "legacy_restore_joint_preset"
                    ),
                )
                control_response["joint_limit_clip"] = clip_info
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return JointJogResult(
                joint_name=joint_name,
                value=command.value,
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                current_joint_positions=current,
                target_joint_positions=target,
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )

    def _wait_for_gripper_completion(
        self,
        *,
        joint_name: str,
        target_position_rad: float,
        initial_position_rad: float | None,
        mode: GripperCompletionMode,
        timeout_s: float,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        deadline = started_at + timeout_s
        sample_count = 0
        target_sample_count = 0
        stable_samples: list[tuple[float, float]] = []
        maximum_directed_motion = 0.0
        allow_stable = (
            mode == "target_or_stable"
            and initial_position_rad is not None
            and math.isfinite(initial_position_rad)
            and target_position_rad - initial_position_rad > GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD
        )

        def result(status: str, reason: str, final_position_rad: float | None, error: str = "") -> dict[str, Any]:
            error_rad = (
                abs(float(final_position_rad) - target_position_rad)
                if final_position_rad is not None and math.isfinite(final_position_rad)
                else None
            )
            return {
                "confirmed": status == "succeeded",
                "status": status,
                "reason": reason,
                "mode": mode,
                "target_position_rad": float(target_position_rad),
                "final_position_rad": final_position_rad,
                "error_rad": error_rad,
                "tolerance_rad": GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD,
                "elapsed_ms": int(round((time.monotonic() - started_at) * 1000.0)),
                "sample_count": sample_count,
                "error": error,
            }

        final_position_rad: float | None = None
        while True:
            sampled_at = time.monotonic()
            try:
                positions = self.robot.current_joint_positions([joint_name])
                raw_position = positions.get(joint_name)
                if raw_position is None or not math.isfinite(float(raw_position)):
                    return result("error", "position_unavailable", final_position_rad, f"missing position: {joint_name}")
                final_position_rad = float(raw_position)
            except Exception as exc:
                return result("error", "position_read_failed", final_position_rad, str(exc))

            sample_count += 1
            target_error = abs(final_position_rad - target_position_rad)
            if target_error <= GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD:
                target_sample_count += 1
            else:
                target_sample_count = 0
            if target_sample_count >= GRIPPER_COMPLETION_TARGET_SAMPLE_COUNT:
                return result("succeeded", "target_reached", final_position_rad)

            if allow_stable:
                directed_motion = final_position_rad - float(initial_position_rad)
                maximum_directed_motion = max(maximum_directed_motion, directed_motion)
                stable_samples.append((sampled_at, final_position_rad))
                stable_samples = [
                    sample
                    for sample in stable_samples
                    if sampled_at - sample[0]
                    <= GRIPPER_COMPLETION_STABLE_WINDOW_S + GRIPPER_COMPLETION_POLL_S
                ]
                stable_duration_s = stable_samples[-1][0] - stable_samples[0][0]
                stable_spread_rad = max(sample[1] for sample in stable_samples) - min(sample[1] for sample in stable_samples)
                if (
                    stable_duration_s >= GRIPPER_COMPLETION_STABLE_WINDOW_S - GRIPPER_COMPLETION_POLL_S * 0.5
                    and maximum_directed_motion >= GRIPPER_COMPLETION_MIN_MOTION_RAD
                    and directed_motion >= GRIPPER_COMPLETION_MIN_MOTION_RAD
                    and stable_spread_rad <= GRIPPER_COMPLETION_STABLE_TOLERANCE_RAD
                ):
                    return result("succeeded", "stable_before_target", final_position_rad)

            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                return result("timeout", "completion_timeout", final_position_rad)
            time.sleep(min(GRIPPER_COMPLETION_POLL_S, remaining_s))

    def gripper_control(self, command: GripperCommand) -> GripperResult:
        arm = self.config.arm(command.arm)
        joint_name = gripper_joint_name(command.arm)
        target_position_rad = opening_percent_to_gripper_rad(command.opening_percent)
        completion_mode = str(command.completion_mode)
        completion_timeout_s = float(command.completion_timeout_s)
        if completion_mode not in {"target", "target_or_stable"}:
            raise ValueError(f"unsupported gripper completion mode: {completion_mode}")
        if not math.isfinite(completion_timeout_s) or not (0.5 <= completion_timeout_s <= 60.0):
            raise ValueError("gripper completion timeout must be within [0.5, 60.0] seconds")
        with self._lock:
            current = self.robot.current_joint_positions([joint_name])
            current_position_rad = current.get(joint_name)
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self.robot.move_gripper(
                    arm,
                    joint_name,
                    target_position_rad,
                    self.config.motion,
                )
                executed = True
                message = "executed"
            else:
                control_response = {
                    "backend": self.robot.control_backend,
                    "dry_run": True,
                    "collision_protection": self.robot.collision_protection,
                }
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            if executed and command.wait_for_completion:
                completion = self._wait_for_gripper_completion(
                    joint_name=joint_name,
                    target_position_rad=target_position_rad,
                    initial_position_rad=current_position_rad,
                    mode=completion_mode,
                    timeout_s=completion_timeout_s,
                )
                message = (
                    "executed_and_confirmed"
                    if completion["status"] == "succeeded"
                    else f"executed_but_completion_{completion['status']}"
                )
            else:
                completion = {
                    "confirmed": False,
                    "status": "not_requested",
                    "reason": "completion_not_requested",
                    "mode": completion_mode,
                    "target_position_rad": float(target_position_rad),
                    "final_position_rad": None,
                    "error_rad": None,
                    "tolerance_rad": GRIPPER_COMPLETION_TARGET_TOLERANCE_RAD,
                    "elapsed_ms": 0,
                    "sample_count": 0,
                    "error": "",
                }
            return GripperResult(
                arm=command.arm,
                opening_percent=float(command.opening_percent),
                joint_name=joint_name,
                target_position_rad=target_position_rad,
                current_position_rad=current_position_rad,
                executed=executed,
                motion_enabled=self.motion_enabled,
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
                completion=completion,
            )

    def chassis_jog(self, command: ChassisJogCommand) -> ChassisJogResult:
        target = build_chassis_relative_target(command, self.config.motion)
        with self._lock:
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self.robot.move_chassis_relative(target, self._effective_chassis_motion())
                executed = True
                message = "executed"
            else:
                control_response = {
                    "backend": self.robot.control_backend,
                    "dry_run": True,
                    "configured_chassis_backend": self.config.motion.chassis_backend,
                    "wheel_align_delay_s": self._preferences.chassis_wheel_align_delay_s,
                    "collision_protection": {
                        "source": "chassis jog is manual small-step control and does not provide planner obstacle avoidance",
                    },
                }
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return ChassisJogResult(
                mode=command.mode,
                axis=command.axis,
                value=command.value,
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                relative_target=target,
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )

    def _effective_chassis_motion(self) -> JogMotionConfig:
        return replace(
            self.config.motion,
            chassis_wheel_align_delay_s=self._preferences.chassis_wheel_align_delay_s,
        )

    def _effective_body_shift_max_height_drift_m(self, requested: float | None = None) -> float:
        value = self._preferences.body_shift_max_height_drift_m if requested is None else float(requested)
        limit = float(self.config.motion.body_shift_max_height_drift_m)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("body_shift_max_height_drift_m must be finite and non-negative")
        if not math.isfinite(limit) or limit < 0.0:
            raise ValueError("configured body_shift_max_height_drift_m must be finite and non-negative")
        if value > limit + 1e-12:
            raise ValueError(f"body_shift_max_height_drift_m {value:.4f}m exceeds configured limit {limit:.4f}m")
        return value

    def body_height_status(self, current_joint_positions: dict[str, float] | None = None) -> dict[str, Any]:
        try:
            curve = self._body_height_curve()
            current = current_joint_positions
            if current is None:
                current = self.robot.current_joint_positions(list(WAIST_JOINT_NAMES))
            return curve.status(
                current,
                curve_tolerance_rad=self.config.motion.body_height_curve_tolerance_rad,
            )
        except BodyHeightCurveUnavailable as exc:
            return {
                "available": False,
                "error": str(exc),
                "controlled_joint_names": list(BODY_HEIGHT_JOINT_NAMES),
                "held_joint_names": list(WAIST_JOINT_NAMES[3:]),
            }

    def body_shift_status(self, current_joint_positions: dict[str, float] | None = None) -> dict[str, Any]:
        planner = BodyShiftPlanner()
        current = current_joint_positions
        if current is None:
            current = self.robot.current_joint_positions(list(WAIST_JOINT_NAMES))
        return planner.status(
            current,
            upright_tolerance_rad=self.config.motion.body_shift_upright_tolerance_rad,
        )

    def waist_turn_status(self, current_joint_positions: dict[str, float] | None = None) -> dict[str, Any]:
        current = current_joint_positions
        if current is None:
            current = self.robot.current_joint_positions(list(WAIST_JOINT_NAMES + WAIST_TURN_ARM_JOINT_NAMES))
        required_names = WAIST_JOINT_NAMES + WAIST_TURN_ARM_JOINT_NAMES
        missing = [name for name in required_names if name not in current]
        if missing:
            return {
                "available": False,
                "error": f"missing current waist turn joint positions: {missing}",
                "controlled_joint_names": [WAIST_TURN_JOINT_NAME],
                "held_waist_joint_names": list(WAIST_JOINT_NAMES[:4]),
                "restored_arm_joint_names": list(WAIST_TURN_ARM_JOINT_NAMES),
            }
        lower, upper = JOINT_LIMITS_RAD[WAIST_TURN_JOINT_NAME]
        current_angle = float(current[WAIST_TURN_JOINT_NAME])
        return {
            "available": True,
            "current_angle_rad": current_angle,
            "current_angle_deg": math.degrees(current_angle),
            "joint_limit_rad": {"min": lower, "max": upper},
            "joint_limit_deg": {"min": math.degrees(lower), "max": math.degrees(upper)},
            "controlled_joint_names": [WAIST_TURN_JOINT_NAME],
            "held_waist_joint_names": list(WAIST_JOINT_NAMES[:4]),
            "restored_arm_joint_names": list(WAIST_TURN_ARM_JOINT_NAMES),
        }

    def body_height_jog(self, command: BodyHeightCommand) -> BodyHeightResult:
        if command.unit != "mm":
            raise ValueError("body height jog expects unit=mm")
        value_m = float(command.value) / 1000.0
        with self._lock:
            backend = self._manual_joint_backend(command.backend)
            current = self.robot.current_joint_positions(list(WAIST_JOINT_NAMES))
            missing = [name for name in WAIST_JOINT_NAMES if name not in current]
            if missing:
                raise ValueError(f"missing current waist joint positions: {missing}")
            curve = self._body_height_curve()
            plan = curve.plan_delta(
                current,
                value_m,
                max_single_step_m=self.config.motion.body_height_max_single_step_m,
                waypoint_height_step_m=self.config.motion.body_height_waypoint_height_step_m,
                max_waypoint_joint_delta_rad=self.config.motion.body_height_max_waypoint_joint_delta_rad,
                curve_tolerance_rad=self.config.motion.body_height_curve_tolerance_rad,
            )
            body_height_motion = replace(
                self.config.motion,
                preset_restore_backend=BODY_HEIGHT_PRESET_RESTORE_BACKEND,
            )
            runtime_preset = _body_height_runtime_preset(plan, current)
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self._execute_manual_joint_preset(
                    runtime_preset,
                    backend=backend,
                    include_head=False,
                    legacy_motion=body_height_motion,
                    allow_unsafe_fallback=command.allow_unsafe_fallback,
                )
                control_response["body_height_execution"] = (
                    "wireless_terminal_motion_plan_control"
                    if backend == MANUAL_JOINT_BACKEND_WIRELESS
                    else "planner_joint_position_control"
                )
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else BODY_HEIGHT_PRESET_RESTORE_BACKEND
                )
                control_response["configured_manual_joint_backend"] = self._preferences.manual_joint_backend
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["collision_protection"] = manual_joint_collision_protection(backend)
                control_response["controlled_joint_names"] = list(BODY_HEIGHT_JOINT_NAMES)
                control_response["held_joint_names"] = list(WAIST_JOINT_NAMES[3:])
                control_response["held_joint_positions"] = {name: current[name] for name in WAIST_JOINT_NAMES[3:]}
                control_response["target_joint_positions"] = dict(plan.target_joint_positions)
                control_response["target_waist_positions"] = _body_height_waist_positions(
                    plan.target_joint_positions,
                    current,
                )
                executed = True
                message = "executed"
            else:
                control_response = self._manual_joint_dry_run_response(
                    backend=backend,
                    execution=(
                        "wireless_terminal_motion_plan_control"
                        if backend == MANUAL_JOINT_BACKEND_WIRELESS
                        else "planner_joint_position_control"
                    ),
                )
                control_response["body_height_execution"] = control_response["manual_joint_execution"]
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else BODY_HEIGHT_PRESET_RESTORE_BACKEND
                )
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["plan"] = plan.as_dict()
                control_response["runtime_preset"] = runtime_preset.as_dict()
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return BodyHeightResult(
                value=float(command.value),
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                current_height_m=plan.current_height_m,
                target_height_m=plan.target_height_m,
                min_height_m=plan.min_height_m,
                max_height_m=plan.max_height_m,
                current_joint_positions=plan.current_state.current_joint_positions,
                target_joint_positions=plan.target_joint_positions,
                waypoint_count=len(plan.waypoints),
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )

    def body_shift_jog(self, command: BodyShiftCommand) -> BodyShiftResult:
        if command.unit != "mm":
            raise ValueError("body shift jog expects unit=mm")
        value_m = float(command.value) / 1000.0
        with self._lock:
            backend = self._manual_joint_backend(command.backend)
            current = self.robot.current_joint_positions(list(WAIST_JOINT_NAMES))
            missing = [name for name in WAIST_JOINT_NAMES if name not in current]
            if missing:
                raise ValueError(f"missing current waist joint positions: {missing}")
            planner = BodyShiftPlanner()
            max_height_drift_m = self._effective_body_shift_max_height_drift_m(command.max_height_drift_m)
            plan = planner.plan_delta(
                current,
                value_m,
                max_single_step_m=self.config.motion.body_shift_max_single_step_m,
                waypoint_x_step_m=self.config.motion.body_shift_waypoint_x_step_m,
                max_waypoint_joint_delta_rad=self.config.motion.body_shift_max_waypoint_joint_delta_rad,
                upright_tolerance_rad=self.config.motion.body_shift_upright_tolerance_rad,
                max_height_drift_m=max_height_drift_m,
            )
            body_shift_motion = replace(
                self.config.motion,
                preset_restore_backend=BODY_SHIFT_PRESET_RESTORE_BACKEND,
            )
            runtime_preset = _body_shift_runtime_preset(plan, current)
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self._execute_manual_joint_preset(
                    runtime_preset,
                    backend=backend,
                    include_head=False,
                    legacy_motion=body_shift_motion,
                    enable_com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                    allow_unsafe_fallback=command.allow_unsafe_fallback,
                )
                control_response["body_shift_execution"] = (
                    "wireless_terminal_motion_plan_control"
                    if backend == MANUAL_JOINT_BACKEND_WIRELESS
                    else "planner_joint_position_control_with_com_check"
                )
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else BODY_SHIFT_PRESET_RESTORE_BACKEND
                )
                control_response["configured_manual_joint_backend"] = self._preferences.manual_joint_backend
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["collision_protection"] = manual_joint_collision_protection(
                    backend,
                    com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                )
                control_response["com_check"] = bool(control_response["collision_protection"].get("com_check", False))
                control_response["controlled_joint_names"] = list(BODY_HEIGHT_JOINT_NAMES)
                control_response["held_joint_names"] = list(WAIST_JOINT_NAMES[3:])
                control_response["held_joint_positions"] = {name: current[name] for name in WAIST_JOINT_NAMES[3:]}
                control_response["target_joint_positions"] = dict(plan.target_joint_positions)
                control_response["target_waist_positions"] = _body_shift_waist_positions(
                    plan.target_joint_positions,
                    current,
                )
                control_response["height_delta_m"] = plan.height_delta_m
                control_response["max_height_drift_m"] = max_height_drift_m
                executed = True
                message = "executed"
            else:
                control_response = self._manual_joint_dry_run_response(
                    backend=backend,
                    execution=(
                        "wireless_terminal_motion_plan_control"
                        if backend == MANUAL_JOINT_BACKEND_WIRELESS
                        else "planner_joint_position_control_with_com_check"
                    ),
                    enable_com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                )
                control_response["body_shift_execution"] = control_response["manual_joint_execution"]
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else BODY_SHIFT_PRESET_RESTORE_BACKEND
                )
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["com_check"] = bool(control_response["collision_protection"].get("com_check", False))
                control_response["plan"] = plan.as_dict()
                control_response["runtime_preset"] = runtime_preset.as_dict()
                control_response["max_height_drift_m"] = max_height_drift_m
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return BodyShiftResult(
                value=float(command.value),
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                current_x_m=plan.current_x_m,
                target_x_m=plan.target_x_m,
                current_height_m=plan.current_height_m,
                target_height_m=plan.target_height_m,
                height_delta_m=plan.height_delta_m,
                max_height_drift_m=max_height_drift_m,
                current_joint_positions=plan.current_state.current_joint_positions,
                target_joint_positions=plan.target_joint_positions,
                waypoint_count=len(plan.waypoints),
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )

    def waist_turn_jog(self, command: WaistTurnCommand) -> WaistTurnResult:
        if command.unit != "deg":
            raise ValueError("waist turn jog expects unit=deg")
        value_rad = math.radians(float(command.value))
        if not math.isfinite(value_rad):
            raise ValueError("waist turn value must be finite")
        limit_rad = self.config.motion.waist_turn_max_single_rotation_rad
        if abs(value_rad) > limit_rad + 1e-12:
            raise ValueError(
                f"single waist turn {abs(math.degrees(value_rad)):.4f} deg exceeds {math.degrees(limit_rad):.4f} deg"
            )
        required_names = WAIST_JOINT_NAMES + WAIST_TURN_ARM_JOINT_NAMES
        with self._lock:
            backend = self._manual_joint_backend(command.backend)
            current = self.robot.current_joint_positions(list(required_names))
            missing = [name for name in required_names if name not in current]
            if missing:
                raise ValueError(f"missing current waist turn joint positions: {missing}")
            target = {name: float(current[name]) for name in required_names}
            requested_target = target[WAIST_TURN_JOINT_NAME] + value_rad
            target[WAIST_TURN_JOINT_NAME], clip_info = clip_joint_target_to_limits(
                WAIST_TURN_JOINT_NAME,
                requested_target,
            )
            runtime_preset = (
                _waist_turn_waist_runtime_preset(target)
                if backend == MANUAL_JOINT_BACKEND_WIRELESS
                else _waist_turn_runtime_preset(target)
            )
            waist_turn_motion = replace(
                self.config.motion,
                preset_restore_backend=WAIST_TURN_PRESET_RESTORE_BACKEND,
            )
            restored_arm_positions = {name: current[name] for name in WAIST_TURN_ARM_JOINT_NAMES}
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self._execute_manual_joint_preset(
                    runtime_preset,
                    backend=backend,
                    include_head=False,
                    legacy_motion=waist_turn_motion,
                    enable_com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                    allow_unsafe_fallback=command.allow_unsafe_fallback,
                )
                control_response["waist_turn_execution"] = (
                    "wireless_terminal_motion_plan_control"
                    if backend == MANUAL_JOINT_BACKEND_WIRELESS
                    else "planner_joint_position_control_with_arm_restore"
                )
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else WAIST_TURN_PRESET_RESTORE_BACKEND
                )
                control_response["configured_manual_joint_backend"] = self._preferences.manual_joint_backend
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["collision_protection"] = manual_joint_collision_protection(
                    backend,
                    com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                )
                control_response["com_check"] = bool(control_response["collision_protection"].get("com_check", False))
                control_response["controlled_joint_names"] = [WAIST_TURN_JOINT_NAME]
                control_response["held_waist_joint_names"] = list(WAIST_JOINT_NAMES[:4])
                control_response["restored_arm_joint_names"] = (
                    [] if backend == MANUAL_JOINT_BACKEND_WIRELESS else list(WAIST_TURN_ARM_JOINT_NAMES)
                )
                control_response["not_commanded_arm_joint_names"] = (
                    list(WAIST_TURN_ARM_JOINT_NAMES) if backend == MANUAL_JOINT_BACKEND_WIRELESS else []
                )
                control_response["current_joint_positions"] = dict(current)
                control_response["target_joint_positions"] = dict(target)
                control_response["restored_arm_joint_positions"] = dict(restored_arm_positions)
                control_response["joint_limit_clip"] = clip_info
                executed = True
                message = "executed"
            else:
                control_response = self._manual_joint_dry_run_response(
                    backend=backend,
                    execution=(
                        "wireless_terminal_motion_plan_control"
                        if backend == MANUAL_JOINT_BACKEND_WIRELESS
                        else "planner_joint_position_control_with_arm_restore"
                    ),
                    enable_com_check=backend == MANUAL_JOINT_BACKEND_LEGACY,
                )
                control_response["waist_turn_execution"] = control_response["manual_joint_execution"]
                control_response["preset_restore_backend"] = (
                    backend if backend == MANUAL_JOINT_BACKEND_WIRELESS else WAIST_TURN_PRESET_RESTORE_BACKEND
                )
                control_response["configured_preset_restore_backend"] = self.config.motion.preset_restore_backend
                control_response["runtime_preset"] = runtime_preset.as_dict()
                control_response["com_check"] = bool(control_response["collision_protection"].get("com_check", False))
                control_response["controlled_joint_names"] = [WAIST_TURN_JOINT_NAME]
                control_response["held_waist_joint_names"] = list(WAIST_JOINT_NAMES[:4])
                control_response["restored_arm_joint_names"] = (
                    [] if backend == MANUAL_JOINT_BACKEND_WIRELESS else list(WAIST_TURN_ARM_JOINT_NAMES)
                )
                control_response["not_commanded_arm_joint_names"] = (
                    list(WAIST_TURN_ARM_JOINT_NAMES) if backend == MANUAL_JOINT_BACKEND_WIRELESS else []
                )
                control_response["restored_arm_joint_positions"] = dict(restored_arm_positions)
                control_response["joint_limit_clip"] = clip_info
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return WaistTurnResult(
                value=float(command.value),
                unit=command.unit,
                executed=executed,
                motion_enabled=self.motion_enabled,
                current_angle_rad=float(current[WAIST_TURN_JOINT_NAME]),
                target_angle_rad=float(target[WAIST_TURN_JOINT_NAME]),
                current_joint_positions=dict(current),
                target_joint_positions=dict(target),
                restored_arm_joint_positions=restored_arm_positions,
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )

    def _body_height_curve(self) -> BodyHeightCurve:
        return BodyHeightCurve.from_preset_library(self.joint_preset_library)

    def _save_preferences(self, preferences: JogPreferences) -> JogPreferences:
        if self.preferences_store is None:
            return preferences
        return self.preferences_store.save(preferences)

    def _saved_joint_presets_for_backup(self) -> list[JointPreset]:
        presets = self.joint_preset_library.list_presets()
        if isinstance(self.joint_preset_library, JointPresetLibrary) and self.joint_preset_library.saved_dir is not None:
            saved_dir = self.joint_preset_library.saved_dir
            return [preset for preset in presets if _preset_source_is_under(preset, saved_dir)]
        return [preset for preset in presets if preset.name.startswith("saved_pose.")]

    def joint_presets(self) -> dict[str, Any]:
        presets = self.joint_preset_library.list_presets()
        return {
            "sources": self.joint_preset_library.source_paths,
            "saved_dir": str(self.joint_preset_library.saved_dir)
            if isinstance(self.joint_preset_library, JointPresetLibrary) and self.joint_preset_library.saved_dir is not None
            else None,
            "errors": self.joint_preset_library.errors,
            "presets": [preset.as_dict() for preset in presets],
        }

    def save_current_joint_preset(self, label: str) -> JointPresetSaveResult:
        label = label.strip()
        if not label:
            raise ValueError("preset name is required")
        with self._lock:
            current = self.robot.current_joint_positions(list(UPPER_BODY_JOINT_NAMES))
            if not current:
                raise ValueError("no upper-body joint positions available")
            preset = self.joint_preset_library.save_preset(label, current)
            missing = [name for name in UPPER_BODY_JOINT_NAMES if name not in current]
            return JointPresetSaveResult(
                preset_name=preset.name,
                label=preset.label,
                source_path=preset.source_path,
                joint_count=len(preset.joint_positions),
                missing_joint_names=missing,
                message="saved",
            )

    def delete_joint_preset(self, preset_name: str) -> JointPresetDeleteResult:
        with self._lock:
            delete_preset = getattr(self.joint_preset_library, "delete_saved_preset", None)
            if not callable(delete_preset):
                raise ValueError("joint preset library cannot delete saved presets")
            preset = delete_preset(preset_name)
            return JointPresetDeleteResult(
                preset_name=preset.name,
                label=preset.label,
                source_path=preset.source_path,
                message="deleted",
            )

    def restore_joint_preset(self, command: JointPresetRestoreCommand) -> JointPresetRestoreResult:
        preset = self.joint_preset_library.get(command.preset_name)
        target_names = preset.target_joint_names(include_head=command.include_head)
        if not target_names:
            raise ValueError(f"joint preset has no upper-body joints: {preset.name}")
        with self._lock:
            current = self.robot.current_joint_positions(target_names)
            target = {name: preset.joint_positions[name] for name in target_names}
            max_delta = max((abs(target[name] - current[name]) for name in target if name in current), default=0.0)
            if self.motion_enabled and command.confirm_motion:
                self.robot.check_healthy()
                control_response = self.robot.restore_joint_preset(
                    preset,
                    self.config.motion,
                    include_head=command.include_head,
                    allow_unsafe_fallback=command.allow_unsafe_fallback,
                )
                executed = True
                message = "executed"
            else:
                control_response = {
                    "backend": self.robot.control_backend,
                    "dry_run": True,
                    "collision_protection": self.robot.collision_protection,
                }
                executed = False
                message = "dry_run: start with --enable-motion and unlock motion in UI to execute"
            return JointPresetRestoreResult(
                preset_name=preset.name,
                executed=executed,
                motion_enabled=self.motion_enabled,
                include_head=command.include_head,
                target_joint_positions=target,
                current_joint_positions=current,
                max_abs_delta_rad=max_delta,
                message=message,
                control_backend=self.robot.control_backend,
                control_response=control_response,
            )


def apply_base_frame_jog(current: Transform3D, command: JogCommand) -> Transform3D:
    axis = command.axis
    if axis in {"dx", "dy", "dz"}:
        if command.unit != "mm":
            raise ValueError(f"{axis} expects unit=mm")
        offset = np.zeros(3, dtype=float)
        offset[{"dx": 0, "dy": 1, "dz": 2}[axis]] = command.value / 1000.0
        return Transform3D(current.translation + offset, current.rotation)

    if command.unit != "deg":
        raise ValueError(f"{axis} expects unit=deg")
    angle = math.radians(command.value)
    rpy = _matrix_to_rpy(current.rotation)
    if axis == "dr":
        rpy[0] += angle
    elif axis == "dp":
        rpy[1] += angle
    elif axis == "dyaw":
        rpy[2] += angle
    else:
        raise ValueError(f"unsupported jog axis: {axis}")
    if abs(float(rpy[1])) >= (math.pi / 2.0 - 1e-6):
        raise ValueError("target pitch is too close to +/-90deg RPY singularity")
    return Transform3D(current.translation, _rpy_to_matrix(float(rpy[0]), float(rpy[1]), float(rpy[2])))


def planner_action_for_arm(arm: ArmSpec, target: Transform3D) -> dict[str, dict[str, Any]]:
    key = "left_arm" if arm.name == "left" else "right_arm"
    return {
        key: {
            "control_type": "ABS_POSE",
            "action_data": pose_action_data(target),
        }
    }


def _motion_control_group_id(arm: ArmSpec, retarget_type: Any) -> int:
    if arm.name == "left":
        return int(getattr(retarget_type, "GROUP_LEFT_ARM", 2))
    return int(getattr(retarget_type, "GROUP_RIGHT_ARM", 3))


def _pose_pb_from_transform(pose_type: Any, pose: Transform3D) -> Any:
    msg = pose_type()
    quat = pose.as_quat_xyzw()
    msg.position.x = float(pose.translation[0])
    msg.position.y = float(pose.translation[1])
    msg.position.z = float(pose.translation[2])
    msg.orientation.x = float(quat[0])
    msg.orientation.y = float(quat[1])
    msg.orientation.z = float(quat[2])
    msg.orientation.w = float(quat[3])
    return msg


def _strict_motion_control_request_summary(arm: ArmSpec, target: Transform3D, motion: JogMotionConfig) -> dict[str, Any]:
    return {
        "topic": MOTION_CONTROL_SERVICE_REQUEST_TOPIC,
        "response_topic": MOTION_CONTROL_SERVICE_RESPONSE_TOPIC,
        "frame": STRICT_MOTION_CONTROL_FRAME,
        "group": arm.name,
        "target_frame_name": arm.ee_frame,
        "control_type": STRICT_MOTION_CONTROL_TYPE_LINEAR,
        "target_pose": target.to_dict(),
        "speed_scale": float(motion.strict_motion_plan_speed_scale),
        "response_timeout_s": max(0.1, float(motion.strict_motion_plan_response_timeout_s)),
    }


def strict_motion_plan_verification(
    current: Transform3D,
    target: Transform3D,
    final: Transform3D,
    motion: JogMotionConfig,
) -> dict[str, Any]:
    position_tolerance_m = float(motion.strict_motion_plan_position_tolerance_m)
    rotation_tolerance_rad = float(motion.strict_motion_plan_rotation_tolerance_rad)
    current_rpy = _matrix_to_rpy(current.rotation)
    target_rpy = _matrix_to_rpy(target.rotation)
    final_rpy = _matrix_to_rpy(final.rotation)
    translation_delta = target.translation - current.translation
    rpy_delta = np.array(
        [_angle_diff_rad(target_value, current_value) for current_value, target_value in zip(current_rpy, target_rpy)],
        dtype=float,
    )
    locked_translation_axes: dict[str, float] = {}
    locked_rpy_axes: dict[str, float] = {}
    exceeded: list[dict[str, Any]] = []
    for index, axis in enumerate(("x", "y", "z")):
        if abs(float(translation_delta[index])) <= 1e-9:
            drift = abs(float(final.translation[index] - current.translation[index]))
            locked_translation_axes[axis] = drift
            if drift > position_tolerance_m:
                exceeded.append(
                    {
                        "component": axis,
                        "kind": "translation",
                        "drift_m": drift,
                        "tolerance_m": position_tolerance_m,
                    }
                )
    for index, axis in enumerate(("roll", "pitch", "yaw")):
        if abs(float(rpy_delta[index])) <= 1e-9:
            drift = abs(_angle_diff_rad(float(final_rpy[index]), float(current_rpy[index])))
            locked_rpy_axes[axis] = drift
            if drift > rotation_tolerance_rad:
                exceeded.append(
                    {
                        "component": axis,
                        "kind": "rotation",
                        "drift_rad": drift,
                        "tolerance_rad": rotation_tolerance_rad,
                    }
                )
    target_translation_error_m = float(np.linalg.norm(final.translation - target.translation))
    target_rotation_error_rad = final.angle_to(target)
    return {
        "ok": not exceeded,
        "position_tolerance_m": position_tolerance_m,
        "rotation_tolerance_rad": rotation_tolerance_rad,
        "locked_translation_axis_drift_m": locked_translation_axes,
        "locked_rpy_axis_drift_rad": locked_rpy_axes,
        "target_translation_error_m": target_translation_error_m,
        "target_rotation_error_rad": target_rotation_error_rad,
        "current_rpy_rad": current_rpy.tolist(),
        "target_rpy_rad": target_rpy.tolist(),
        "final_rpy_rad": final_rpy.tolist(),
        "exceeded": exceeded,
    }


def _matrix_to_rpy(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=float)
    roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    sinp = -float(r[2, 0])
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return np.array([roll, pitch, yaw], dtype=float)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _angle_diff_rad(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def pose_action_data(pose: Transform3D) -> list[float]:
    quat = pose.as_quat_xyzw()
    return [
        float(pose.translation[0]),
        float(pose.translation[1]),
        float(pose.translation[2]),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
    ]


def validate_single_jog(current: Transform3D, target: Transform3D, motion: JogMotionConfig) -> None:
    distance = current.distance_to(target)
    angle = current.angle_to(target)
    if distance > motion.max_single_translation_m + 1e-12:
        raise ValueError(
            f"single jog translation {distance:.4f}m exceeds {motion.max_single_translation_m:.4f}m"
        )
    if angle > motion.max_single_rotation_rad + 1e-12:
        raise ValueError(f"single jog rotation {angle:.4f}rad exceeds {motion.max_single_rotation_rad:.4f}rad")


def joint_group_names(joint_name: str) -> tuple[str, ...]:
    if joint_name in WAIST_JOINT_NAMES:
        return WAIST_JOINT_NAMES
    if joint_name in HEAD_JOINT_NAMES:
        return HEAD_JOINT_NAMES
    if joint_name in LEFT_ARM_JOINT_NAMES:
        return LEFT_ARM_JOINT_NAMES
    if joint_name in RIGHT_ARM_JOINT_NAMES:
        return RIGHT_ARM_JOINT_NAMES
    raise ValueError(f"unsupported joint: {joint_name}")


def validate_joint_target(joint_name: str, target_rad: float) -> None:
    try:
        lo, hi = JOINT_LIMITS_RAD[joint_name]
    except KeyError:
        raise ValueError(f"unsupported joint: {joint_name}") from None
    if not (lo <= target_rad <= hi):
        raise ValueError(f"{joint_name} target {target_rad:.6f}rad outside [{lo:.6f}, {hi:.6f}]")


def clip_joint_target_to_limits(
    joint_name: str,
    target_rad: float,
    *,
    margin_rad: float = JOINT_LIMIT_CLIP_MARGIN_RAD,
) -> tuple[float, dict[str, Any]]:
    try:
        lo, hi = JOINT_LIMITS_RAD[joint_name]
    except KeyError:
        raise ValueError(f"unsupported joint: {joint_name}") from None
    if not math.isfinite(target_rad):
        raise ValueError(f"{joint_name} target must be finite")
    margin = max(0.0, min(float(margin_rad), (hi - lo) / 4.0))
    inner_lo = lo + margin
    inner_hi = hi - margin
    clipped = min(max(float(target_rad), inner_lo), inner_hi)
    clip_info = {
        "joint_name": joint_name,
        "clipped": not math.isclose(clipped, float(target_rad), rel_tol=0.0, abs_tol=1e-12),
        "requested_target_rad": float(target_rad),
        "target_rad": clipped,
        "requested_target_deg": math.degrees(float(target_rad)),
        "target_deg": math.degrees(clipped),
        "lower_limit_rad": lo,
        "upper_limit_rad": hi,
        "lower_limit_deg": math.degrees(lo),
        "upper_limit_deg": math.degrees(hi),
        "margin_rad": margin,
        "margin_deg": math.degrees(margin),
    }
    if clipped <= inner_lo + 1e-12 and float(target_rad) < inner_lo:
        clip_info["clip_boundary"] = "lower"
    elif clipped >= inner_hi - 1e-12 and float(target_rad) > inner_hi:
        clip_info["clip_boundary"] = "upper"
    else:
        clip_info["clip_boundary"] = None
    return clipped, clip_info


def _body_height_waist_positions(
    body_height_positions: dict[str, float],
    current_waist_positions: dict[str, float],
) -> list[float]:
    missing = [name for name in WAIST_JOINT_NAMES[3:] if name not in current_waist_positions]
    if missing:
        raise ValueError(f"missing held waist joint positions: {missing}")
    values: list[float] = []
    for name in WAIST_JOINT_NAMES:
        value = body_height_positions[name] if name in body_height_positions else current_waist_positions[name]
        validate_joint_target(name, float(value))
        values.append(float(value))
    return values


def _body_height_runtime_preset(plan: BodyHeightPlan, current_waist_positions: dict[str, float]) -> JointPreset:
    waist_positions = _body_height_waist_positions(plan.target_joint_positions, current_waist_positions)
    return JointPreset(
        name="body_height_jog",
        label="body height jog",
        source_path="runtime",
        joint_positions={name: value for name, value in zip(WAIST_JOINT_NAMES, waist_positions)},
    )


def _body_shift_waist_positions(
    body_shift_positions: dict[str, float],
    current_waist_positions: dict[str, float],
) -> list[float]:
    return _body_height_waist_positions(body_shift_positions, current_waist_positions)


def _body_shift_runtime_preset(plan: BodyShiftPlan, current_waist_positions: dict[str, float]) -> JointPreset:
    waist_positions = _body_shift_waist_positions(plan.target_joint_positions, current_waist_positions)
    return JointPreset(
        name="body_shift_jog",
        label="body shift jog",
        source_path="runtime",
        joint_positions={name: value for name, value in zip(WAIST_JOINT_NAMES, waist_positions)},
    )


def _waist_turn_runtime_preset(target_joint_positions: dict[str, float]) -> JointPreset:
    return JointPreset(
        name="waist_turn_jog",
        label="waist turn jog",
        source_path="runtime",
        joint_positions={name: float(target_joint_positions[name]) for name in WAIST_JOINT_NAMES + WAIST_TURN_ARM_JOINT_NAMES},
    )


def _waist_turn_waist_runtime_preset(target_joint_positions: dict[str, float]) -> JointPreset:
    return JointPreset(
        name="waist_turn_jog",
        label="waist turn jog",
        source_path="runtime",
        joint_positions={name: float(target_joint_positions[name]) for name in WAIST_JOINT_NAMES},
    )


def manual_joint_collision_protection(
    backend: ManualJointBackend,
    *,
    com_check: bool = False,
) -> dict[str, Any]:
    if backend == MANUAL_JOINT_BACKEND_LEGACY:
        return {
            "source": "legacy restore_joint_preset path",
            "env_collision": True,
            "self_collision": True,
            "com_check": bool(com_check),
            "direct_fallback": False,
        }
    return {
        "source": (
            "wireless terminal MotionPlan path is tried first with env/self/COM/joint-limit checks; "
            "direct fallbacks do not expose planner collision or COM checks"
        ),
        "env_collision": True,
        "self_collision": True,
        "com_check": True,
        "joint_limit": True,
        "direct_fallback": True,
        "primary_backend": TERMINAL_JOINT_MOTION_PLAN_BACKEND,
        "fallback_env_collision": False,
        "fallback_self_collision": False,
        "fallback_com_check": False,
    }


def _unsafe_fallback_confirmation_required(
    *,
    preset: JointPreset,
    names: list[str],
    initial_positions: dict[str, float],
    attempts: list[dict[str, Any]],
    backend_order: tuple[str, ...],
    operation: str | None = None,
    safe_backends: tuple[str, ...] = (TERMINAL_JOINT_MOTION_PLAN_BACKEND,),
) -> MotionControlError:
    fallback_backends = [backend for backend in backend_order if backend not in safe_backends]
    return MotionControlError(
        "Unsafe direct joint fallback requires user confirmation",
        kind="unsafe_fallback_confirmation_required",
        context={
            "operation": operation or _manual_joint_operation_from_preset_name(preset.name),
            "preset_name": preset.name,
            "primary_backend": " -> ".join(safe_backends),
            "fallback_backends": fallback_backends,
            "attempts": list(attempts),
            "backend_order": list(backend_order),
            "joint_names": list(names),
            "target_joint_positions": {name: float(preset.joint_positions[name]) for name in names},
            "initial_joint_positions": dict(initial_positions),
            "collision_protection": manual_joint_collision_protection(MANUAL_JOINT_BACKEND_WIRELESS),
            "warning": (
                "The terminal MotionPlan path failed. Direct fallback backends do not expose planner "
                "environment collision, self collision, or COM checks."
            ),
        },
    )


def _manual_joint_operation_from_preset_name(name: str) -> str:
    if name.startswith("joint_jog."):
        return "joint_jog"
    if name == "body_height_jog":
        return "body_height_jog"
    if name == "body_shift_jog":
        return "body_shift_jog"
    if name == "waist_turn_jog":
        return "waist_turn_jog"
    return "manual_joint_motion"


def gripper_joint_name(arm: ArmName) -> str:
    try:
        return GRIPPER_JOINT_BY_ARM[arm]
    except KeyError:
        raise ValueError(f"unsupported gripper arm: {arm}") from None


def opening_percent_to_gripper_rad(opening_percent: float) -> float:
    value = float(opening_percent)
    if not math.isfinite(value):
        raise ValueError("gripper opening must be finite")
    if not (0.0 <= value <= 100.0):
        raise ValueError("gripper opening must be within [0, 100] percent")
    return GRIPPER_CLOSED_RAD + (value / 100.0) * (GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD)


def gripper_rad_to_opening_percent(position_rad: float) -> float:
    value = float(position_rad)
    span = GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD
    if abs(span) < 1e-12:
        return 0.0
    percent = (value - GRIPPER_CLOSED_RAD) / span * 100.0
    return min(100.0, max(0.0, percent))


def build_chassis_relative_target(
    command: ChassisJogCommand,
    motion: JogMotionConfig | None = None,
) -> dict[str, dict[str, float]]:
    motion = motion or JogMotionConfig()
    if not math.isfinite(command.value):
        raise ValueError("chassis jog value must be finite")
    target = zero_chassis_relative_target()
    if command.mode == "ackermann":
        if command.axis == "x":
            _validate_chassis_translation(command)
            _validate_chassis_limit(abs(command.value), motion.max_chassis_translation_m, "translation")
            target["position"]["x"] = float(command.value)
        elif command.axis == "yaw":
            yaw_rad = _chassis_yaw_value_rad(command)
            _validate_chassis_limit(abs(yaw_rad), motion.max_chassis_yaw_rad, "yaw")
            target["orientation_xyzw"] = yaw_quat_xyzw(yaw_rad)
        else:
            raise ValueError("ackermann mode supports axis=x or axis=yaw")
        return target
    if command.mode == "crab":
        if command.axis == "x":
            _validate_chassis_translation(command)
            _validate_chassis_limit(abs(command.value), motion.max_chassis_translation_m, "translation")
            target["position"]["x"] = float(command.value)
        elif command.axis == "y":
            _validate_chassis_translation(command)
            _validate_chassis_limit(abs(command.value), motion.max_chassis_translation_m, "translation")
            target["position"]["y"] = float(command.value)
        else:
            raise ValueError("crab mode supports axis=x or axis=y")
        return target
    raise ValueError(f"unsupported chassis mode: {command.mode}")


def zero_chassis_relative_target() -> dict[str, dict[str, float]]:
    return {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "orientation_xyzw": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
    }


def zero_chassis_twist() -> dict[str, dict[str, float]]:
    return {
        "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
        "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
    }


def build_chassis_twist_pulse(target: dict[str, dict[str, float]], motion: JogMotionConfig) -> dict[str, Any]:
    _validate_positive(motion.chassis_linear_speed_mps, "chassis_linear_speed_mps")
    _validate_positive(motion.chassis_angular_speed_radps, "chassis_angular_speed_radps")
    _validate_positive(motion.chassis_twist_rate_hz, "chassis_twist_rate_hz")
    position = target["position"]
    yaw = yaw_from_quat_xyzw(target["orientation_xyzw"])
    twist = zero_chassis_twist()
    duration_s = 0.0
    linear_x = float(position["x"])
    linear_y = float(position["y"])
    if abs(linear_x) > 1e-12:
        twist["linear"]["x"] = math.copysign(motion.chassis_linear_speed_mps, linear_x)
        duration_s = max(duration_s, abs(linear_x) / motion.chassis_linear_speed_mps)
    if abs(linear_y) > 1e-12:
        twist["linear"]["y"] = math.copysign(motion.chassis_linear_speed_mps, linear_y)
        duration_s = max(duration_s, abs(linear_y) / motion.chassis_linear_speed_mps)
    if abs(yaw) > 1e-12:
        twist["angular"]["z"] = math.copysign(motion.chassis_angular_speed_radps, yaw)
        duration_s = max(duration_s, abs(yaw) / motion.chassis_angular_speed_radps)
    interval_s = 1.0 / motion.chassis_twist_rate_hz
    return {
        "twist": twist,
        "duration_s": duration_s,
        "interval_s": interval_s,
        "target_yaw_rad": yaw,
    }


def yaw_quat_xyzw(yaw_rad: float) -> dict[str, float]:
    half = yaw_rad / 2.0
    return {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)}


def yaw_from_quat_xyzw(quat: dict[str, float]) -> float:
    x = float(quat["x"])
    y = float(quat["y"])
    z = float(quat["z"])
    w = float(quat["w"])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _validate_chassis_translation(command: ChassisJogCommand) -> None:
    if command.unit != "m":
        raise ValueError(f"{command.axis} chassis jog expects unit=m")


def _validate_chassis_yaw(command: ChassisJogCommand) -> None:
    if command.unit not in {"rad", "deg"}:
        raise ValueError("yaw chassis jog expects unit=deg or unit=rad")


def _chassis_yaw_value_rad(command: ChassisJogCommand) -> float:
    _validate_chassis_yaw(command)
    if command.unit == "deg":
        return math.radians(float(command.value))
    return float(command.value)


def _validate_chassis_limit(value: float, limit: float, label: str) -> None:
    if value > limit + 1e-12:
        raise ValueError(f"single chassis {label} {value:.4f} exceeds {limit:.4f}")


def _validate_positive(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")


def step_config_for_motion(motion: JogMotionConfig) -> dict[str, Any]:
    max_linear_mm = motion.max_single_translation_m * 1000.0
    max_angular_deg = math.degrees(motion.max_single_rotation_rad)
    max_body_height_mm = motion.body_height_max_single_step_m * 1000.0
    max_body_shift_mm = motion.body_shift_max_single_step_m * 1000.0
    max_waist_turn_deg = math.degrees(motion.waist_turn_max_single_rotation_rad)
    max_chassis_yaw_deg = math.degrees(motion.max_chassis_yaw_rad)
    return {
        "max_preset_count": MAX_PRESET_COUNT,
        "linear": _step_config_entry(
            "linear",
            "mm",
            max_linear_mm,
            motion.default_linear_presets_mm,
        ),
        "angular": _step_config_entry(
            "angular",
            "deg",
            max_angular_deg,
            motion.default_angular_presets_deg,
        ),
        "body_height": _step_config_entry(
            "body_height",
            "mm",
            max_body_height_mm,
            motion.default_body_height_presets_mm,
        ),
        "body_shift": _step_config_entry(
            "body_shift",
            "mm",
            max_body_shift_mm,
            motion.default_body_shift_presets_mm,
        ),
        "waist_turn": _step_config_entry(
            "waist_turn",
            "deg",
            max_waist_turn_deg,
            motion.default_waist_turn_presets_deg,
        ),
        "chassis_distance": _step_config_entry(
            "chassis_distance",
            "m",
            motion.max_chassis_translation_m,
            motion.default_chassis_distance_presets_m,
        ),
        "chassis_yaw": _step_config_entry(
            "chassis_yaw",
            "deg",
            max_chassis_yaw_deg,
            motion.default_chassis_yaw_presets_deg,
            integer=True,
        ),
    }


def default_preferences_for_motion(motion: JogMotionConfig) -> JogPreferences:
    config = step_config_for_motion(motion)
    linear = tuple(config["linear"]["default_presets"])
    angular = tuple(config["angular"]["default_presets"])
    body_height = tuple(config["body_height"]["default_presets"])
    body_shift = tuple(config["body_shift"]["default_presets"])
    waist_turn = tuple(config["waist_turn"]["default_presets"])
    chassis_distance = tuple(config["chassis_distance"]["default_presets"])
    chassis_yaw = tuple(config["chassis_yaw"]["default_presets"])
    return JogPreferences(
        linear_presets_mm=linear,
        angular_presets_deg=angular,
        body_height_presets_mm=body_height,
        body_shift_presets_mm=body_shift,
        waist_turn_presets_deg=waist_turn,
        chassis_distance_presets_m=chassis_distance,
        chassis_yaw_presets_deg=chassis_yaw,
        selected_linear_step_mm=linear[0],
        selected_angular_step_deg=angular[0],
        selected_body_height_step_mm=body_height[0],
        selected_body_shift_step_mm=body_shift[0],
        selected_waist_turn_step_deg=waist_turn[0],
        selected_chassis_distance_m=chassis_distance[0],
        selected_chassis_yaw_deg=chassis_yaw[0],
        chassis_wheel_align_delay_s=motion.chassis_wheel_align_delay_s,
    )


def sanitize_step_preferences(preferences: JogPreferences, motion: JogMotionConfig) -> tuple[JogPreferences, list[str]]:
    config = step_config_for_motion(motion)
    warnings: list[str] = []
    linear = _sanitize_step_values(
        preferences.linear_presets_mm,
        tuple(config["linear"]["default_presets"]),
        float(config["linear"]["max"]),
        "linear_presets_mm",
        warnings,
    )
    angular = _sanitize_step_values(
        preferences.angular_presets_deg,
        tuple(config["angular"]["default_presets"]),
        float(config["angular"]["max"]),
        "angular_presets_deg",
        warnings,
    )
    body_height = _sanitize_step_values(
        preferences.body_height_presets_mm,
        tuple(config["body_height"]["default_presets"]),
        float(config["body_height"]["max"]),
        "body_height_presets_mm",
        warnings,
    )
    body_shift = _sanitize_step_values(
        preferences.body_shift_presets_mm,
        tuple(config["body_shift"]["default_presets"]),
        float(config["body_shift"]["max"]),
        "body_shift_presets_mm",
        warnings,
    )
    waist_turn = _sanitize_step_values(
        preferences.waist_turn_presets_deg,
        tuple(config["waist_turn"]["default_presets"]),
        float(config["waist_turn"]["max"]),
        "waist_turn_presets_deg",
        warnings,
    )
    chassis_distance = _sanitize_step_values(
        preferences.chassis_distance_presets_m,
        tuple(config["chassis_distance"]["default_presets"]),
        float(config["chassis_distance"]["max"]),
        "chassis_distance_presets_m",
        warnings,
    )
    chassis_yaw = _sanitize_step_values(
        preferences.chassis_yaw_presets_deg,
        tuple(config["chassis_yaw"]["default_presets"]),
        float(config["chassis_yaw"]["max"]),
        "chassis_yaw_presets_deg",
        warnings,
        integer=True,
    )
    selected_linear = _sanitize_selected_step(preferences.selected_linear_step_mm, linear, "selected_linear_step_mm", warnings)
    selected_angular = _sanitize_selected_step(preferences.selected_angular_step_deg, angular, "selected_angular_step_deg", warnings)
    selected_body_height = _sanitize_selected_step(
        preferences.selected_body_height_step_mm,
        body_height,
        "selected_body_height_step_mm",
        warnings,
    )
    selected_body_shift = _sanitize_selected_step(
        preferences.selected_body_shift_step_mm,
        body_shift,
        "selected_body_shift_step_mm",
        warnings,
    )
    selected_waist_turn = _sanitize_selected_step(
        preferences.selected_waist_turn_step_deg,
        waist_turn,
        "selected_waist_turn_step_deg",
        warnings,
    )
    selected_chassis_distance = _sanitize_selected_step(
        preferences.selected_chassis_distance_m,
        chassis_distance,
        "selected_chassis_distance_m",
        warnings,
    )
    selected_chassis_yaw = _sanitize_selected_step(
        preferences.selected_chassis_yaw_deg,
        chassis_yaw,
        "selected_chassis_yaw_deg",
        warnings,
    )
    body_shift_max_height_drift_m = _sanitize_limited_non_negative(
        preferences.body_shift_max_height_drift_m,
        float(motion.body_shift_max_height_drift_m),
        "body_shift_max_height_drift_m",
        warnings,
    )
    sanitized = replace(
        preferences,
        linear_presets_mm=linear,
        angular_presets_deg=angular,
        body_height_presets_mm=body_height,
        body_shift_presets_mm=body_shift,
        waist_turn_presets_deg=waist_turn,
        chassis_distance_presets_m=chassis_distance,
        chassis_yaw_presets_deg=chassis_yaw,
        selected_linear_step_mm=selected_linear,
        selected_angular_step_deg=selected_angular,
        selected_body_height_step_mm=selected_body_height,
        selected_body_shift_step_mm=selected_body_shift,
        selected_waist_turn_step_deg=selected_waist_turn,
        selected_chassis_distance_m=selected_chassis_distance,
        selected_chassis_yaw_deg=selected_chassis_yaw,
        body_shift_max_height_drift_m=body_shift_max_height_drift_m,
    )
    return sanitized, warnings


def _step_config_entry(
    label: str,
    unit: str,
    limit: float,
    default_presets: tuple[float, ...],
    *,
    integer: bool = False,
) -> dict[str, Any]:
    _validate_positive(float(limit), f"{label}_max")
    presets = _normalize_runtime_step_values(
        default_presets,
        float(limit),
        f"default_{label}_presets",
        integer=integer,
    )
    return {
        "unit": unit,
        "max": float(limit),
        "default_presets": list(presets),
        "integer": bool(integer),
    }


def _normalize_runtime_step_values(
    values: tuple[float, ...],
    limit: float,
    label: str,
    *,
    integer: bool = False,
) -> tuple[float, ...]:
    normalized: list[float] = []
    for raw in values:
        value = _numeric_step_value(raw, integer=integer)
        if value is None:
            raise ValueError(f"{label} values must be finite and positive")
        if value > limit + 1e-9:
            raise ValueError(f"{label} value {value:.6g} exceeds {limit:.6g}")
        if not any(math.isclose(item, value, rel_tol=0.0, abs_tol=1e-9) for item in normalized):
            normalized.append(value)
    if not normalized:
        raise ValueError(f"{label} must contain at least one value")
    if len(normalized) > MAX_PRESET_COUNT:
        raise ValueError(f"{label} cannot contain more than {MAX_PRESET_COUNT} values")
    return tuple(normalized)


def _sanitize_step_values(
    values: tuple[float, ...],
    defaults: tuple[float, ...],
    limit: float,
    label: str,
    warnings: list[str],
    *,
    integer: bool = False,
) -> tuple[float, ...]:
    sanitized: list[float] = []
    for raw in values:
        value = _numeric_step_value(raw, integer=integer)
        if value is None or value > limit + 1e-9:
            continue
        if not any(math.isclose(item, value, rel_tol=0.0, abs_tol=1e-9) for item in sanitized):
            sanitized.append(value)
    if not sanitized:
        sanitized = list(defaults)
    result = tuple(sanitized[:MAX_PRESET_COUNT])
    original = tuple(
        value
        for value in (_numeric_step_value(raw, integer=integer) for raw in values)
        if value is not None
    )
    if not _step_tuple_close(result, original):
        warnings.append(f"{label} adjusted to fit runtime step limits")
    return result


def _sanitize_selected_step(value: float, options: tuple[float, ...], label: str, warnings: list[str]) -> float:
    for option in options:
        if math.isclose(float(option), float(value), rel_tol=0.0, abs_tol=1e-9):
            return float(option)
    warnings.append(f"{label} adjusted to fit runtime step options")
    return float(options[0])


def _sanitize_limited_non_negative(value: float, limit: float, label: str, warnings: list[str]) -> float:
    fallback = min(0.08, max(0.0, float(limit))) if math.isfinite(float(limit)) else 0.08
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        warnings.append(f"{label} adjusted to fit runtime limits")
        return fallback
    if not math.isfinite(numeric) or numeric < 0.0:
        warnings.append(f"{label} adjusted to fit runtime limits")
        return fallback
    if numeric > limit + 1e-12:
        warnings.append(f"{label} adjusted to fit runtime limits")
        return max(0.0, float(limit))
    return numeric


def _numeric_step_value(value: object, *, integer: bool = False) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric <= 0:
        return None
    if integer:
        numeric = float(round(numeric))
        if numeric <= 0:
            return None
    return numeric


def _step_tuple_close(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    if len(left) != len(right):
        return False
    return all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9) for a, b in zip(left, right))


def _validate_step_preferences(preferences: JogPreferences, motion: JogMotionConfig) -> None:
    max_linear_mm = motion.max_single_translation_m * 1000.0
    max_angular_deg = math.degrees(motion.max_single_rotation_rad)
    max_chassis_yaw_deg = math.degrees(motion.max_chassis_yaw_rad)
    max_body_height_mm = motion.body_height_max_single_step_m * 1000.0
    max_body_shift_mm = motion.body_shift_max_single_step_m * 1000.0
    max_waist_turn_deg = math.degrees(motion.waist_turn_max_single_rotation_rad)
    _validate_step_options(preferences.linear_presets_mm, max_linear_mm, "linear_presets_mm")
    _validate_step_options(preferences.angular_presets_deg, max_angular_deg, "angular_presets_deg")
    _validate_step_options(preferences.chassis_distance_presets_m, motion.max_chassis_translation_m, "chassis_distance_presets_m")
    _validate_step_options(preferences.chassis_yaw_presets_deg, max_chassis_yaw_deg, "chassis_yaw_presets_deg")
    _validate_step_options(preferences.body_height_presets_mm, max_body_height_mm, "body_height_presets_mm")
    _validate_step_options(preferences.body_shift_presets_mm, max_body_shift_mm, "body_shift_presets_mm")
    _validate_step_options(preferences.waist_turn_presets_deg, max_waist_turn_deg, "waist_turn_presets_deg")
    delay = preferences.chassis_wheel_align_delay_s
    if not math.isfinite(delay) or delay < 0.0 or delay > MAX_CHASSIS_WHEEL_ALIGN_DELAY_S:
        raise ValueError(
            f"chassis_wheel_align_delay_s must be within [0, {MAX_CHASSIS_WHEEL_ALIGN_DELAY_S}] seconds"
        )
    body_shift_max_height_drift_m = preferences.body_shift_max_height_drift_m
    body_shift_max_height_drift_limit_m = motion.body_shift_max_height_drift_m
    if (
        not math.isfinite(body_shift_max_height_drift_m)
        or body_shift_max_height_drift_m < 0.0
        or body_shift_max_height_drift_m > body_shift_max_height_drift_limit_m + 1e-12
    ):
        raise ValueError(
            "body_shift_max_height_drift_m must be within "
            f"[0, {body_shift_max_height_drift_limit_m}] meters"
        )


def _validate_step_options(values: tuple[float, ...], limit: float, label: str) -> None:
    for value in values:
        if value > limit + 1e-9:
            raise ValueError(f"{label} value {value:.6g} exceeds {limit:.6g}")


def interpolate_trajectory(
    start: Transform3D,
    target: Transform3D,
    max_step_m: float,
    max_step_rad: float,
) -> list[Transform3D]:
    distance = start.distance_to(target)
    angle = start.angle_to(target)
    linear_steps = int(math.ceil(distance / max_step_m)) + 1 if max_step_m > 0 else 2
    angular_steps = int(math.ceil(angle / max_step_rad)) + 1 if max_step_rad > 0 else 2
    steps = max(2, linear_steps, angular_steps)
    return [start.interpolate(target, i / (steps - 1)) for i in range(steps)]


def _assign_pose(gdk_pose: object, pose: Transform3D) -> None:
    quat = pose.as_quat_xyzw()
    gdk_pose.position.x = float(pose.translation[0])
    gdk_pose.position.y = float(pose.translation[1])
    gdk_pose.position.z = float(pose.translation[2])
    gdk_pose.orientation.x = float(quat[0])
    gdk_pose.orientation.y = float(quat[1])
    gdk_pose.orientation.z = float(quat[2])
    gdk_pose.orientation.w = float(quat[3])


def _chassis_twist_to_gdk(gdk: Any, twist: dict[str, dict[str, float]]) -> Any:
    req = gdk.Twist()
    if hasattr(gdk, "Vector3"):
        req.linear = gdk.Vector3()
        req.angular = gdk.Vector3()
    req.linear.x = float(twist["linear"]["x"])
    req.linear.y = float(twist["linear"]["y"])
    req.linear.z = float(twist["linear"]["z"])
    req.angular.x = float(twist["angular"]["x"])
    req.angular.y = float(twist["angular"]["y"])
    req.angular.z = float(twist["angular"]["z"])
    return req


def _relative_target_to_gdk(gdk: Any, target: dict[str, dict[str, float]]) -> Any:
    req = gdk.NaviReq()
    position = target["position"]
    orientation = target["orientation_xyzw"]
    req.target.position.x = float(position["x"])
    req.target.position.y = float(position["y"])
    req.target.position.z = float(position["z"])
    req.target.orientation.x = float(orientation["x"])
    req.target.orientation.y = float(orientation["y"])
    req.target.orientation.z = float(orientation["z"])
    req.target.orientation.w = float(orientation["w"])
    return req


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
