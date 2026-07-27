from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .body_height import (
    BODY_HEIGHT_JOINT_NAMES,
    BODY_HEIGHT_TOP_OFFSET_Z_M,
    BODY_J1_ORIGIN_X_M,
    BODY_J1_ORIGIN_Z_M,
    BODY_LINK1_TO_J2_Z_M,
    BODY_LINK2_TO_J3_Z_M,
    body_height_from_joints,
    body_height_x_from_joints,
)
from .joint_presets import JOINT_LIMITS_RAD, WAIST_JOINT_NAMES


BODY_SHIFT_HEIGHT_SEARCH_STEP_M = 0.0005


@dataclass(frozen=True)
class BodyShiftState:
    current_x_m: float
    current_height_m: float
    current_joint_positions: dict[str, float]
    upright_error_rad: float
    upright: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "current_x_m": self.current_x_m,
            "current_height_m": self.current_height_m,
            "current_joint_positions": dict(self.current_joint_positions),
            "upright_error_rad": self.upright_error_rad,
            "upright_error_deg": math.degrees(self.upright_error_rad),
            "upright": self.upright,
        }


@dataclass(frozen=True)
class BodyShiftWaypoint:
    x_m: float
    height_m: float
    height_delta_m: float
    joint_positions: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "x_m": self.x_m,
            "height_m": self.height_m,
            "height_delta_m": self.height_delta_m,
            "joint_positions": dict(self.joint_positions),
        }


@dataclass(frozen=True)
class BodyShiftPlan:
    value_m: float
    current_x_m: float
    target_x_m: float
    current_height_m: float
    target_height_m: float
    height_delta_m: float
    max_height_drift_m: float
    current_state: BodyShiftState
    target_joint_positions: dict[str, float]
    waypoints: list[BodyShiftWaypoint]

    def as_dict(self) -> dict[str, Any]:
        return {
            "value_m": self.value_m,
            "current_x_m": self.current_x_m,
            "target_x_m": self.target_x_m,
            "current_height_m": self.current_height_m,
            "target_height_m": self.target_height_m,
            "height_delta_m": self.height_delta_m,
            "max_height_drift_m": self.max_height_drift_m,
            "current_state": self.current_state.as_dict(),
            "target_joint_positions": dict(self.target_joint_positions),
            "waypoint_count": len(self.waypoints),
            "waypoints": [waypoint.as_dict() for waypoint in self.waypoints],
        }


class BodyShiftPlanner:
    def status(self, current_positions: dict[str, float], *, upright_tolerance_rad: float) -> dict[str, Any]:
        try:
            state = self.state(current_positions, upright_tolerance_rad=upright_tolerance_rad)
        except Exception as exc:
            return self._base_status(available=False, error=str(exc))
        payload = self._base_status(available=True)
        state_payload = state.as_dict()
        payload.update(state_payload)
        payload["shift_state"] = state_payload
        return payload

    def plan_delta(
        self,
        current_positions: dict[str, float],
        delta_m: float,
        *,
        max_single_step_m: float,
        waypoint_x_step_m: float,
        max_waypoint_joint_delta_rad: float,
        upright_tolerance_rad: float,
        max_height_drift_m: float,
    ) -> BodyShiftPlan:
        delta_m = float(delta_m)
        if not math.isfinite(delta_m):
            raise ValueError("body shift value must be finite")
        if abs(delta_m) > max_single_step_m + 1e-12:
            raise ValueError(f"single body shift step {abs(delta_m):.4f}m exceeds {max_single_step_m:.4f}m")
        _validate_positive(waypoint_x_step_m, "body_shift_waypoint_x_step_m")
        _validate_positive(max_waypoint_joint_delta_rad, "body_shift_max_waypoint_joint_delta_rad")
        _validate_non_negative(max_height_drift_m, "body_shift_max_height_drift_m")
        state = self.state(current_positions, upright_tolerance_rad=upright_tolerance_rad)
        if not state.upright:
            raise ValueError(
                "current body J1-J3 is not upright; "
                f"sum error {state.upright_error_rad:.4f}rad exceeds {upright_tolerance_rad:.4f}rad"
            )
        target_x = state.current_x_m + delta_m
        waypoints = self._waypoints_between(
            state.current_x_m,
            target_x,
            desired_height_m=state.current_height_m,
            start_joints=state.current_joint_positions,
            waypoint_x_step_m=waypoint_x_step_m,
            max_waypoint_joint_delta_rad=max_waypoint_joint_delta_rad,
            max_height_drift_m=max_height_drift_m,
        )
        target_joints = waypoints[-1].joint_positions if waypoints else dict(state.current_joint_positions)
        target_height = body_height_from_joints(target_joints)
        return BodyShiftPlan(
            value_m=delta_m,
            current_x_m=state.current_x_m,
            target_x_m=target_x,
            current_height_m=state.current_height_m,
            target_height_m=target_height,
            height_delta_m=target_height - state.current_height_m,
            max_height_drift_m=max_height_drift_m,
            current_state=state,
            target_joint_positions=dict(target_joints),
            waypoints=waypoints,
        )

    def state(self, current_positions: dict[str, float], *, upright_tolerance_rad: float) -> BodyShiftState:
        current = _body_shift_joints_from_positions(current_positions, label="current")
        upright_error = abs(sum(current[name] for name in BODY_HEIGHT_JOINT_NAMES))
        return BodyShiftState(
            current_x_m=body_height_x_from_joints(current),
            current_height_m=body_height_from_joints(current),
            current_joint_positions=current,
            upright_error_rad=upright_error,
            upright=upright_error <= upright_tolerance_rad + 1e-12,
        )

    def _base_status(self, *, available: bool, error: str | None = None) -> dict[str, Any]:
        return {
            "available": available,
            "error": error,
            "reference_frame": "base_link",
            "horizontal_axis": "base_link +X",
            "height_frame": "arm_base_link",
            "controlled_joint_names": list(BODY_HEIGHT_JOINT_NAMES),
            "held_joint_names": list(WAIST_JOINT_NAMES[3:]),
        }

    def _waypoints_between(
        self,
        start_x_m: float,
        target_x_m: float,
        *,
        desired_height_m: float,
        start_joints: dict[str, float],
        waypoint_x_step_m: float,
        max_waypoint_joint_delta_rad: float,
        max_height_drift_m: float,
    ) -> list[BodyShiftWaypoint]:
        delta = target_x_m - start_x_m
        if abs(delta) < 1e-12:
            return []
        base_count = max(1, int(math.ceil(abs(delta) / waypoint_x_step_m)))
        coarse_x_values = [start_x_m + delta * (index / base_count) for index in range(1, base_count + 1)]
        waypoints: list[BodyShiftWaypoint] = []
        previous_x = start_x_m
        previous_joints = dict(start_joints)
        for coarse_x in coarse_x_values:
            coarse_joints = _closest_upright_joints_for_x(
                coarse_x,
                desired_height_m=desired_height_m,
                reference_joints=previous_joints,
                max_height_drift_m=max_height_drift_m,
            )
            joint_delta = max(abs(coarse_joints[name] - previous_joints[name]) for name in BODY_HEIGHT_JOINT_NAMES)
            sub_count = max(1, int(math.ceil(joint_delta / max_waypoint_joint_delta_rad)))
            for sub_index in range(1, sub_count + 1):
                x_m = previous_x + (coarse_x - previous_x) * (sub_index / sub_count)
                joints = _closest_upright_joints_for_x(
                    x_m,
                    desired_height_m=desired_height_m,
                    reference_joints=previous_joints,
                    max_height_drift_m=max_height_drift_m,
                )
                height_m = body_height_from_joints(joints)
                waypoints.append(
                    BodyShiftWaypoint(
                        x_m=body_height_x_from_joints(joints),
                        height_m=height_m,
                        height_delta_m=height_m - desired_height_m,
                        joint_positions=joints,
                    )
                )
            previous_x = coarse_x
            previous_joints = coarse_joints
        return waypoints


def _closest_upright_joints_for_x(
    x_m: float,
    *,
    desired_height_m: float,
    reference_joints: dict[str, float],
    max_height_drift_m: float,
) -> dict[str, float]:
    best: tuple[float, float, dict[str, float]] | None = None
    for height_m in _height_candidates(desired_height_m, max_height_drift_m):
        candidates = _upright_ik_candidates(x_m, height_m)
        for joints in candidates:
            drift = abs(body_height_from_joints(joints) - desired_height_m)
            joint_cost = sum((joints[name] - reference_joints[name]) ** 2 for name in BODY_HEIGHT_JOINT_NAMES)
            cost = (drift, joint_cost)
            if best is None or cost < (best[0], best[1]):
                best = (drift, joint_cost, joints)
    if best is None:
        raise ValueError(
            f"body shift target x={x_m:.4f}m is unreachable within {max_height_drift_m:.4f}m vertical drift"
        )
    return dict(best[2])


def _upright_ik_candidates(x_m: float, height_m: float) -> list[dict[str, float]]:
    px = float(x_m) - BODY_J1_ORIGIN_X_M
    pz = float(height_m) - BODY_J1_ORIGIN_Z_M - BODY_HEIGHT_TOP_OFFSET_Z_M
    l1 = BODY_LINK1_TO_J2_Z_M
    l2 = BODY_LINK2_TO_J3_Z_M
    distance_sq = px * px + pz * pz
    cos_q2 = (distance_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if cos_q2 < -1.0 - 1e-9 or cos_q2 > 1.0 + 1e-9:
        return []
    cos_q2 = min(1.0, max(-1.0, cos_q2))
    candidates: list[dict[str, float]] = []
    for sign in (1.0, -1.0):
        q2 = sign * math.acos(cos_q2)
        q1 = math.atan2(px, pz) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
        q3 = -q1 - q2
        joints = dict(zip(BODY_HEIGHT_JOINT_NAMES, (q1, q2, q3)))
        if _joints_within_limits(joints):
            candidates.append(joints)
    return candidates


def _height_candidates(desired_height_m: float, max_height_drift_m: float) -> list[float]:
    max_index = int(math.ceil(max_height_drift_m / BODY_SHIFT_HEIGHT_SEARCH_STEP_M))
    values = [float(desired_height_m)]
    for index in range(1, max_index + 1):
        offset = index * BODY_SHIFT_HEIGHT_SEARCH_STEP_M
        if offset > max_height_drift_m + 1e-12:
            break
        values.append(float(desired_height_m - offset))
        values.append(float(desired_height_m + offset))
    return values


def _body_shift_joints_from_positions(positions: dict[str, float], *, label: str) -> dict[str, float]:
    missing = [name for name in BODY_HEIGHT_JOINT_NAMES if name not in positions]
    if missing:
        raise ValueError(f"{label} missing body shift joints: {missing}")
    joints = {name: float(positions[name]) for name in BODY_HEIGHT_JOINT_NAMES}
    for name, value in joints.items():
        if not math.isfinite(value):
            raise ValueError(f"{label} {name} must be finite")
    if not _joints_within_limits(joints):
        raise ValueError(f"{label} body shift joints outside configured joint limits")
    return joints


def _joints_within_limits(joints: dict[str, float]) -> bool:
    for name, value in joints.items():
        lower, upper = JOINT_LIMITS_RAD[name]
        if value < lower - 1e-9 or value > upper + 1e-9:
            return False
    return True


def _validate_positive(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")


def _validate_non_negative(value: float, label: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")
