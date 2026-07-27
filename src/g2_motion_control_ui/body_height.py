from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .joint_presets import JOINT_LIMITS_RAD, JointPresetLibrary, WAIST_JOINT_NAMES


BODY_HEIGHT_JOINT_NAMES = WAIST_JOINT_NAMES[:3]
BODY_HEIGHT_ANCHOR_NAMES = (
    "initial_pose.stand",
    "initial_pose.standard",
    "initial_pose.kneel",
)

BODY_J1_ORIGIN_X_M = 0.102
BODY_J1_ORIGIN_Z_M = 0.144
BODY_LINK1_TO_J2_Z_M = 0.36
BODY_LINK2_TO_J3_Z_M = 0.38
BODY_LINK3_TO_BODY5_Z_M = 0.149
BODY5_TO_ARM_BASE_Z_M = 0.3085
BODY_HEIGHT_TOP_OFFSET_Z_M = BODY_LINK3_TO_BODY5_Z_M + BODY5_TO_ARM_BASE_Z_M


class BodyHeightCurveUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class BodyHeightAnchor:
    name: str
    joint_positions: dict[str, float]
    height_m: float
    x_m: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint_positions": dict(self.joint_positions),
            "height_m": self.height_m,
            "x_m": self.x_m,
        }


@dataclass(frozen=True)
class BodyHeightWaypoint:
    height_m: float
    x_m: float
    joint_positions: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "height_m": self.height_m,
            "x_m": self.x_m,
            "joint_positions": dict(self.joint_positions),
        }


@dataclass(frozen=True)
class BodyHeightCurveState:
    height_m: float
    x_m: float
    curve_joint_positions: dict[str, float]
    current_joint_positions: dict[str, float]
    max_abs_curve_error_rad: float
    on_curve: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "height_m": self.height_m,
            "x_m": self.x_m,
            "curve_joint_positions": dict(self.curve_joint_positions),
            "current_joint_positions": dict(self.current_joint_positions),
            "max_abs_curve_error_rad": self.max_abs_curve_error_rad,
            "max_abs_curve_error_deg": math.degrees(self.max_abs_curve_error_rad),
            "on_curve": self.on_curve,
        }


@dataclass(frozen=True)
class BodyHeightPlan:
    value_m: float
    current_height_m: float
    target_height_m: float
    min_height_m: float
    max_height_m: float
    current_state: BodyHeightCurveState
    target_joint_positions: dict[str, float]
    waypoints: list[BodyHeightWaypoint]

    def as_dict(self) -> dict[str, Any]:
        return {
            "value_m": self.value_m,
            "current_height_m": self.current_height_m,
            "target_height_m": self.target_height_m,
            "min_height_m": self.min_height_m,
            "max_height_m": self.max_height_m,
            "current_state": self.current_state.as_dict(),
            "target_joint_positions": dict(self.target_joint_positions),
            "waypoint_count": len(self.waypoints),
            "waypoints": [waypoint.as_dict() for waypoint in self.waypoints],
        }


class BodyHeightCurve:
    def __init__(self, anchors: list[BodyHeightAnchor]):
        if len(anchors) != len(BODY_HEIGHT_ANCHOR_NAMES):
            raise ValueError(f"body height curve expects {len(BODY_HEIGHT_ANCHOR_NAMES)} anchors")
        heights = [anchor.height_m for anchor in anchors]
        if not all(heights[index] > heights[index + 1] for index in range(len(heights) - 1)):
            raise ValueError("body height anchors must be ordered from high to low")
        self.anchors = tuple(anchors)
        self.max_height_m = max(heights)
        self.min_height_m = min(heights)

    @classmethod
    def from_preset_library(cls, library: JointPresetLibrary) -> "BodyHeightCurve":
        anchors: list[BodyHeightAnchor] = []
        for name in BODY_HEIGHT_ANCHOR_NAMES:
            try:
                preset = library.get(name)
            except Exception as exc:
                raise BodyHeightCurveUnavailable(f"body height anchor missing: {name}") from exc
            joints = _body_height_joints_from_positions(preset.joint_positions, label=name)
            height_m = body_height_from_joints(joints)
            anchors.append(
                BodyHeightAnchor(
                    name=name,
                    joint_positions=joints,
                    height_m=height_m,
                    x_m=body_height_x_from_joints(joints),
                )
            )
        try:
            return cls(anchors)
        except ValueError as exc:
            raise BodyHeightCurveUnavailable(str(exc)) from exc

    def status(
        self,
        current_positions: dict[str, float],
        *,
        curve_tolerance_rad: float,
    ) -> dict[str, Any]:
        try:
            state = self.curve_state(current_positions, curve_tolerance_rad=curve_tolerance_rad)
        except Exception as exc:
            return self._base_status(available=False, error=str(exc))
        payload = self._base_status(available=True)
        state_payload = state.as_dict()
        payload.update(state_payload)
        payload["current_height_m"] = state.height_m
        payload["current_x_m"] = state.x_m
        payload["curve_state"] = state_payload
        return payload

    def plan_delta(
        self,
        current_positions: dict[str, float],
        delta_m: float,
        *,
        max_single_step_m: float,
        waypoint_height_step_m: float,
        max_waypoint_joint_delta_rad: float,
        curve_tolerance_rad: float,
    ) -> BodyHeightPlan:
        delta_m = float(delta_m)
        if not math.isfinite(delta_m):
            raise ValueError("body height value must be finite")
        if abs(delta_m) > max_single_step_m + 1e-12:
            raise ValueError(f"single body height step {abs(delta_m):.4f}m exceeds {max_single_step_m:.4f}m")
        _validate_positive(waypoint_height_step_m, "body_height_waypoint_height_step_m")
        _validate_positive(max_waypoint_joint_delta_rad, "body_height_max_waypoint_joint_delta_rad")
        state = self.curve_state(current_positions, curve_tolerance_rad=curve_tolerance_rad)
        if not state.on_curve:
            raise ValueError(
                "current body J1-J3 is not on the height curve; "
                f"max error {state.max_abs_curve_error_rad:.4f}rad exceeds {curve_tolerance_rad:.4f}rad"
            )
        target_height = self._clamped_height(state.height_m + delta_m)
        waypoints = self._waypoints_between(
            state.height_m,
            target_height,
            start_joints=state.current_joint_positions,
            waypoint_height_step_m=waypoint_height_step_m,
            max_waypoint_joint_delta_rad=max_waypoint_joint_delta_rad,
        )
        target_joints = waypoints[-1].joint_positions if waypoints else dict(state.current_joint_positions)
        return BodyHeightPlan(
            value_m=delta_m,
            current_height_m=state.height_m,
            target_height_m=target_height,
            min_height_m=self.min_height_m,
            max_height_m=self.max_height_m,
            current_state=state,
            target_joint_positions=dict(target_joints),
            waypoints=waypoints,
        )

    def curve_state(self, current_positions: dict[str, float], *, curve_tolerance_rad: float) -> BodyHeightCurveState:
        current = _body_height_joints_from_positions(current_positions, label="current")
        height_m = body_height_from_joints(current)
        curve_joints = self.joints_for_height(height_m)
        max_error = max(abs(current[name] - curve_joints[name]) for name in BODY_HEIGHT_JOINT_NAMES)
        return BodyHeightCurveState(
            height_m=height_m,
            x_m=body_height_x_from_joints(current),
            curve_joint_positions=curve_joints,
            current_joint_positions=current,
            max_abs_curve_error_rad=max_error,
            on_curve=max_error <= curve_tolerance_rad + 1e-12,
        )

    def joints_for_height(self, height_m: float) -> dict[str, float]:
        height_m = self._clamped_height(float(height_m))
        for start, end in zip(self.anchors, self.anchors[1:]):
            low = min(start.height_m, end.height_m)
            high = max(start.height_m, end.height_m)
            if low - 1e-9 <= height_m <= high + 1e-9:
                return self._interpolate_segment_for_height(start, end, height_m)
        if math.isclose(height_m, self.max_height_m, rel_tol=0.0, abs_tol=1e-9):
            return dict(self.anchors[0].joint_positions)
        if math.isclose(height_m, self.min_height_m, rel_tol=0.0, abs_tol=1e-9):
            return dict(self.anchors[-1].joint_positions)
        raise ValueError(f"body height {height_m:.4f}m outside curve range")

    def _base_status(self, *, available: bool, error: str | None = None) -> dict[str, Any]:
        return {
            "available": available,
            "error": error,
            "reference_frame": "base_link",
            "height_frame": "arm_base_link",
            "controlled_joint_names": list(BODY_HEIGHT_JOINT_NAMES),
            "held_joint_names": list(WAIST_JOINT_NAMES[3:]),
            "min_height_m": self.min_height_m,
            "max_height_m": self.max_height_m,
            "anchors": [anchor.as_dict() for anchor in self.anchors],
        }

    def _clamped_height(self, height_m: float) -> float:
        if height_m > self.max_height_m:
            return self.max_height_m
        if height_m < self.min_height_m:
            return self.min_height_m
        return height_m

    def _interpolate_segment_for_height(
        self,
        start: BodyHeightAnchor,
        end: BodyHeightAnchor,
        height_m: float,
    ) -> dict[str, float]:
        start_h = start.height_m
        end_h = end.height_m
        lo = 0.0
        hi = 1.0
        for _ in range(80):
            mid = (lo + hi) * 0.5
            joints = _interpolate_joints(start.joint_positions, end.joint_positions, mid)
            mid_h = body_height_from_joints(joints)
            if start_h >= end_h:
                if mid_h > height_m:
                    lo = mid
                else:
                    hi = mid
            else:
                if mid_h < height_m:
                    lo = mid
                else:
                    hi = mid
        return _interpolate_joints(start.joint_positions, end.joint_positions, (lo + hi) * 0.5)

    def _waypoints_between(
        self,
        start_height_m: float,
        target_height_m: float,
        *,
        start_joints: dict[str, float],
        waypoint_height_step_m: float,
        max_waypoint_joint_delta_rad: float,
    ) -> list[BodyHeightWaypoint]:
        delta = target_height_m - start_height_m
        if abs(delta) < 1e-12:
            return []
        base_count = max(1, int(math.ceil(abs(delta) / waypoint_height_step_m)))
        coarse_heights = [start_height_m + delta * (index / base_count) for index in range(1, base_count + 1)]
        waypoints: list[BodyHeightWaypoint] = []
        previous_height = start_height_m
        previous_joints = dict(start_joints)
        for coarse_height in coarse_heights:
            coarse_joints = self.joints_for_height(coarse_height)
            joint_delta = max(abs(coarse_joints[name] - previous_joints[name]) for name in BODY_HEIGHT_JOINT_NAMES)
            sub_count = max(1, int(math.ceil(joint_delta / max_waypoint_joint_delta_rad)))
            for sub_index in range(1, sub_count + 1):
                height = previous_height + (coarse_height - previous_height) * (sub_index / sub_count)
                joints = self.joints_for_height(height)
                waypoints.append(
                    BodyHeightWaypoint(
                        height_m=height,
                        x_m=body_height_x_from_joints(joints),
                        joint_positions=joints,
                    )
                )
            previous_height = coarse_height
            previous_joints = coarse_joints
        return waypoints


def body_height_from_joints(joint_positions: dict[str, float]) -> float:
    q1, q2, q3 = _ordered_body_height_values(joint_positions)
    return (
        BODY_J1_ORIGIN_Z_M
        + BODY_LINK1_TO_J2_Z_M * math.cos(q1)
        + BODY_LINK2_TO_J3_Z_M * math.cos(q1 + q2)
        + BODY_HEIGHT_TOP_OFFSET_Z_M * math.cos(q1 + q2 + q3)
    )


def body_height_x_from_joints(joint_positions: dict[str, float]) -> float:
    q1, q2, q3 = _ordered_body_height_values(joint_positions)
    return (
        BODY_J1_ORIGIN_X_M
        + BODY_LINK1_TO_J2_Z_M * math.sin(q1)
        + BODY_LINK2_TO_J3_Z_M * math.sin(q1 + q2)
        + BODY_HEIGHT_TOP_OFFSET_Z_M * math.sin(q1 + q2 + q3)
    )


def _body_height_joints_from_positions(positions: dict[str, float], *, label: str) -> dict[str, float]:
    missing = [name for name in BODY_HEIGHT_JOINT_NAMES if name not in positions]
    if missing:
        raise ValueError(f"{label} missing body height joints: {missing}")
    joints = {name: float(positions[name]) for name in BODY_HEIGHT_JOINT_NAMES}
    for name, value in joints.items():
        if not math.isfinite(value):
            raise ValueError(f"{label} {name} must be finite")
        lower, upper = JOINT_LIMITS_RAD[name]
        if value < lower - 1e-9 or value > upper + 1e-9:
            raise ValueError(f"{label} {name}={value:.6f} outside [{lower:.6f}, {upper:.6f}]")
    return joints


def _ordered_body_height_values(joint_positions: dict[str, float]) -> tuple[float, float, float]:
    joints = _body_height_joints_from_positions(joint_positions, label="body_height")
    return tuple(joints[name] for name in BODY_HEIGHT_JOINT_NAMES)  # type: ignore[return-value]


def _interpolate_joints(start: dict[str, float], end: dict[str, float], ratio: float) -> dict[str, float]:
    return {
        name: float(start[name] + (end[name] - start[name]) * ratio)
        for name in BODY_HEIGHT_JOINT_NAMES
    }


def _validate_positive(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
