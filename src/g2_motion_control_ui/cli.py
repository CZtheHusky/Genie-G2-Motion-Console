from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import uvicorn

from g2_common.gdk_io import GDKContext

from .config import DEFAULT_EMERGENCY_RESTART_SERVICE, MotionControlConfig, ArmSpec, JogMotionConfig
from .controller import (
    MotionControlService,
    GDKDeltaEndEffectorPlannerRobotInterface,
    GDKMotionPlanRobotInterface,
    GDKStrictMotionPlanRobotInterface,
    MockMotionRobotInterface,
)
from .preferences import PreferencesStore
from .server import create_app

AUTH_TOKEN_ENV = "ROBOT_MOTION_CONSOLE_AUTH_TOKEN"


def _float_tuple_arg(value: str) -> tuple[float, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(part == "" for part in parts):
        raise argparse.ArgumentTypeError("expected comma-separated numbers")
    try:
        return tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc


def _load_auth_token(auth_token: str | None, auth_token_file: str | None) -> str | None:
    if auth_token is not None:
        token = auth_token.strip()
    elif auth_token_file is not None:
        path = Path(auth_token_file).expanduser()
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"failed to read auth token file {path}: {exc}") from exc
        if not token:
            raise ValueError(f"auth token file is empty: {path}")
    else:
        token = os.environ.get(AUTH_TOKEN_ENV, "").strip()
    return token or None


def main() -> None:
    parser = argparse.ArgumentParser(description="AgiBot Genie G2 motion control UI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--initial-arm", choices=["left", "right"], default=None)
    parser.add_argument("--enable-motion", action="store_true", help="Allow real motion commands after UI unlock")
    parser.add_argument("--mock", action="store_true", help="Do not connect the AgiBot Genie G2 SDK; useful for UI/testing")
    parser.add_argument("--skip-lifecycle", action="store_true", help="Skip AgiBot Genie G2 SDK lifecycle init/release")
    parser.add_argument("--preferences-path", default=None, help="Persistent UI preferences JSON path")
    auth_group = parser.add_mutually_exclusive_group()
    auth_group.add_argument("--auth-token", default=None, help="Require this token for browser/API access")
    auth_group.add_argument("--auth-token-file", default=None, help="Read the browser/API auth token from this file")
    parser.add_argument(
        "--emergency-restart-service",
        default=DEFAULT_EMERGENCY_RESTART_SERVICE,
        help=f"Systemd service restarted by the online emergency button (default: {DEFAULT_EMERGENCY_RESTART_SERVICE})",
    )
    parser.add_argument(
        "--robot-identity-path",
        default=MotionControlConfig().robot_identity_path,
        help="Path to robot identity YAML containing a serial number for the UI title",
    )
    parser.add_argument(
        "--control-backend",
        choices=["eef-delta", "planner", "strict-motion-plan"],
        default="eef-delta",
    )
    parser.add_argument("--left-ee-frame", default="arm_l_end_link")
    parser.add_argument("--right-ee-frame", default="arm_r_end_link")
    parser.add_argument("--head-camera", default="kHeadColor")
    parser.add_argument("--left-camera", default="kHandLeftColor")
    parser.add_argument("--right-camera", default="kHandRightColor")
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--life-time-s", type=float, default=0.02)
    parser.add_argument("--max-step-m", type=float, default=0.002)
    parser.add_argument("--max-step-rad", type=float, default=0.035)
    parser.add_argument("--max-single-translation-m", type=float, default=0.20)
    parser.add_argument("--max-single-rotation-deg", type=float, default=30.0)
    parser.add_argument("--linear-presets-mm", type=_float_tuple_arg, default=None)
    parser.add_argument("--angular-presets-deg", type=_float_tuple_arg, default=None)
    parser.add_argument("--planner-move-type", default="INTERP_CARTESIAN_SPACE")
    parser.add_argument("--planner-trajectory-reference-time-s", type=float, default=0.5)
    parser.add_argument("--planner-speed", type=float, default=0.5)
    parser.add_argument("--planner-timeout-s", type=float, default=10.0)
    parser.add_argument("--planner-acceleration-limit", type=float, default=1.0)
    parser.add_argument("--strict-motion-plan-speed-scale", type=float, default=0.5)
    parser.add_argument("--strict-motion-plan-response-timeout-s", type=float, default=10.0)
    parser.add_argument("--strict-motion-plan-position-tolerance-mm", type=float, default=1.0)
    parser.add_argument("--strict-motion-plan-rotation-tolerance-deg", type=float, default=0.5)
    parser.add_argument("--joint-preset-path", action="append", default=None)
    parser.add_argument("--saved-preset-dir", default=MotionControlConfig().saved_joint_preset_dir)
    parser.add_argument("--joint-preset-move-type", default="INTERP_JOINT_SPACE")
    parser.add_argument("--joint-preset-trajectory-reference-time-s", type=float, default=1.0)
    parser.add_argument("--joint-preset-speed", type=float, default=0.3)
    parser.add_argument("--joint-preset-timeout-s", type=float, default=20.0)
    parser.add_argument("--joint-preset-acceleration-limit", type=float, default=0.6)
    parser.add_argument("--joint-preset-head-velocity", type=float, default=0.2)
    parser.add_argument(
        "--preset-restore-backend",
        choices=["auto", "planner", "terminal-motion-plan", "joint-position-service", "joint-control-request"],
        default="auto",
    )
    parser.add_argument("--preset-restore-response-timeout-s", type=float, default=25.0)
    parser.add_argument("--manual-joint-velocity-radps", type=float, default=0.10)
    parser.add_argument("--manual-joint-lifetime-margin-s", type=float, default=1.0)
    parser.add_argument("--manual-joint-min-lifetime-s", type=float, default=1.0)
    parser.add_argument("--head-backend", choices=["auto", "move-head-joint", "dds-joint-servo"], default="auto")
    parser.add_argument("--head-control-period-s", type=float, default=0.02)
    parser.add_argument("--head-dds-command-duration-s", type=float, default=1.2)
    parser.add_argument("--head-dds-topic", default="/gdk/joint_control")
    parser.add_argument("--max-chassis-translation-m", type=float, default=1.0)
    parser.add_argument("--max-chassis-yaw-deg", type=float, default=45.0)
    parser.add_argument("--chassis-distance-presets-m", type=_float_tuple_arg, default=None)
    parser.add_argument("--chassis-yaw-presets-deg", type=_float_tuple_arg, default=None)
    parser.add_argument(
        "--chassis-backend",
        choices=["auto", "twist-pulse", "relative-move-gdk", "relative-move-dds"],
        default="auto",
    )
    parser.add_argument("--chassis-linear-speed-mps", type=float, default=0.10)
    parser.add_argument("--chassis-angular-speed-radps", type=float, default=0.20)
    parser.add_argument("--chassis-twist-rate-hz", type=float, default=50.0)
    parser.add_argument("--chassis-stop-repeat", type=int, default=3)
    parser.add_argument("--chassis-wheel-align-delay-s", type=float, default=0.0)
    parser.add_argument("--body-height-max-single-step-m", type=float, default=0.10)
    parser.add_argument("--body-height-presets-mm", type=_float_tuple_arg, default=None)
    parser.add_argument("--body-height-waypoint-height-step-m", type=float, default=0.005)
    parser.add_argument("--body-height-max-waypoint-joint-delta-rad", type=float, default=0.003)
    parser.add_argument("--body-height-curve-tolerance-rad", type=float, default=0.08)
    parser.add_argument("--body-shift-max-single-step-m", type=float, default=0.10)
    parser.add_argument("--body-shift-presets-mm", type=_float_tuple_arg, default=None)
    parser.add_argument("--body-shift-waypoint-x-step-m", type=float, default=0.005)
    parser.add_argument("--body-shift-max-waypoint-joint-delta-rad", type=float, default=0.003)
    parser.add_argument("--body-shift-upright-tolerance-rad", type=float, default=0.08)
    parser.add_argument("--body-shift-max-height-drift-m", type=float, default=1.0)
    parser.add_argument("--waist-turn-max-single-rotation-deg", type=float, default=90.0)
    parser.add_argument("--waist-turn-presets-deg", type=_float_tuple_arg, default=None)
    parser.add_argument(
        "--gripper-backend",
        choices=["auto", "move-end-effector-joint", "joint-servo", "move-ee-pos", "dds-ee-command", "dds-joint-servo"],
        default="auto",
    )
    parser.add_argument("--gripper-velocity-radps", type=float, default=0.0)
    parser.add_argument("--gripper-control-period-s", type=float, default=0.02)
    parser.add_argument("--gripper-dds-command-duration-s", type=float, default=1.0)
    parser.add_argument("--recording-dir", default=MotionControlConfig().recording_dir)
    parser.add_argument("--recording-fps", type=float, default=12.5)
    parser.add_argument(
        "--battery-capacity-wh",
        type=float,
        default=MotionControlConfig().battery_capacity_wh_per_battery,
        help="Nominal capacity of one robot battery pack in Wh, used only for estimated full-charge time",
    )
    parser.add_argument("--chassis-command-duration-s", type=float, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        auth_token = _load_auth_token(args.auth_token, args.auth_token_file)
    except ValueError as exc:
        parser.error(str(exc))
    default_motion = JogMotionConfig()

    config = MotionControlConfig(
        left=ArmSpec(
            name="left",
            ee_frame=args.left_ee_frame,
            camera_type=args.left_camera,
            control_group="kLeftArm",
            pose_field="left_end_effector_pose",
        ),
        right=ArmSpec(
            name="right",
            ee_frame=args.right_ee_frame,
            camera_type=args.right_camera,
            control_group="kRightArm",
            pose_field="right_end_effector_pose",
        ),
        motion=JogMotionConfig(
            rate_hz=args.rate_hz,
            life_time_s=args.life_time_s,
            max_step_m=args.max_step_m,
            max_step_rad=args.max_step_rad,
            max_single_translation_m=args.max_single_translation_m,
            max_single_rotation_rad=math.radians(args.max_single_rotation_deg),
            default_linear_presets_mm=args.linear_presets_mm or default_motion.default_linear_presets_mm,
            default_angular_presets_deg=args.angular_presets_deg or default_motion.default_angular_presets_deg,
            planner_move_type=args.planner_move_type,
            planner_trajectory_reference_time_s=args.planner_trajectory_reference_time_s,
            planner_speed=args.planner_speed,
            planner_timeout_s=args.planner_timeout_s,
            planner_acceleration_limit=args.planner_acceleration_limit,
            strict_motion_plan_speed_scale=args.strict_motion_plan_speed_scale,
            strict_motion_plan_response_timeout_s=args.strict_motion_plan_response_timeout_s,
            strict_motion_plan_position_tolerance_m=args.strict_motion_plan_position_tolerance_mm / 1000.0,
            strict_motion_plan_rotation_tolerance_rad=math.radians(args.strict_motion_plan_rotation_tolerance_deg),
            joint_preset_move_type=args.joint_preset_move_type,
            joint_preset_trajectory_reference_time_s=args.joint_preset_trajectory_reference_time_s,
            joint_preset_speed=args.joint_preset_speed,
            joint_preset_timeout_s=args.joint_preset_timeout_s,
            joint_preset_acceleration_limit=args.joint_preset_acceleration_limit,
            joint_preset_head_velocity=args.joint_preset_head_velocity,
            preset_restore_backend=args.preset_restore_backend,
            preset_restore_response_timeout_s=args.preset_restore_response_timeout_s,
            manual_joint_velocity_radps=args.manual_joint_velocity_radps,
            manual_joint_lifetime_margin_s=args.manual_joint_lifetime_margin_s,
            manual_joint_min_lifetime_s=args.manual_joint_min_lifetime_s,
            head_backend=args.head_backend,
            head_control_period_s=args.head_control_period_s,
            head_dds_command_duration_s=args.head_dds_command_duration_s,
            head_dds_topic=args.head_dds_topic,
            max_chassis_translation_m=args.max_chassis_translation_m,
            max_chassis_yaw_rad=math.radians(args.max_chassis_yaw_deg),
            default_chassis_distance_presets_m=args.chassis_distance_presets_m
            or default_motion.default_chassis_distance_presets_m,
            default_chassis_yaw_presets_deg=args.chassis_yaw_presets_deg
            or default_motion.default_chassis_yaw_presets_deg,
            chassis_backend=args.chassis_backend,
            chassis_linear_speed_mps=args.chassis_linear_speed_mps,
            chassis_angular_speed_radps=args.chassis_angular_speed_radps,
            chassis_twist_rate_hz=args.chassis_twist_rate_hz,
            chassis_stop_repeat=args.chassis_stop_repeat,
            chassis_wheel_align_delay_s=args.chassis_wheel_align_delay_s,
            body_height_max_single_step_m=args.body_height_max_single_step_m,
            default_body_height_presets_mm=args.body_height_presets_mm or default_motion.default_body_height_presets_mm,
            body_height_waypoint_height_step_m=args.body_height_waypoint_height_step_m,
            body_height_max_waypoint_joint_delta_rad=args.body_height_max_waypoint_joint_delta_rad,
            body_height_curve_tolerance_rad=args.body_height_curve_tolerance_rad,
            body_shift_max_single_step_m=args.body_shift_max_single_step_m,
            default_body_shift_presets_mm=args.body_shift_presets_mm or default_motion.default_body_shift_presets_mm,
            body_shift_waypoint_x_step_m=args.body_shift_waypoint_x_step_m,
            body_shift_max_waypoint_joint_delta_rad=args.body_shift_max_waypoint_joint_delta_rad,
            body_shift_upright_tolerance_rad=args.body_shift_upright_tolerance_rad,
            body_shift_max_height_drift_m=args.body_shift_max_height_drift_m,
            waist_turn_max_single_rotation_rad=math.radians(args.waist_turn_max_single_rotation_deg),
            default_waist_turn_presets_deg=args.waist_turn_presets_deg
            or default_motion.default_waist_turn_presets_deg,
            gripper_backend=args.gripper_backend,
            gripper_velocity_radps=args.gripper_velocity_radps,
            gripper_control_period_s=args.gripper_control_period_s,
            gripper_dds_command_duration_s=args.gripper_dds_command_duration_s,
            recording_fps=args.recording_fps,
        ),
        head_camera_type=args.head_camera,
        joint_preset_paths=tuple(args.joint_preset_path) if args.joint_preset_path else MotionControlConfig().joint_preset_paths,
        saved_joint_preset_dir=args.saved_preset_dir,
        recording_dir=args.recording_dir,
        auth_token=auth_token,
        emergency_restart_service=args.emergency_restart_service,
        robot_identity_path=args.robot_identity_path,
        battery_capacity_wh_per_battery=args.battery_capacity_wh,
    )

    context = None
    eef_backends = None
    if args.mock:
        robot = MockMotionRobotInterface()
    else:
        context = GDKContext(skip_lifecycle=args.skip_lifecycle)
        context.connect()
        eef_backends = {
            "eef-delta": GDKDeltaEndEffectorPlannerRobotInterface(context),
            "planner": GDKMotionPlanRobotInterface(context),
            "strict-motion-plan": GDKStrictMotionPlanRobotInterface(context),
        }
        robot = eef_backends[args.control_backend]

    service = MotionControlService(
        robot,
        config,
        motion_enabled=args.enable_motion,
        initial_arm=args.initial_arm,
        preferences_store=PreferencesStore(args.preferences_path),
        eef_backends=eef_backends,
        default_eef_control_backend=args.control_backend,
    )
    app = create_app(service)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if context is not None:
            context.disconnect()


if __name__ == "__main__":
    main()
