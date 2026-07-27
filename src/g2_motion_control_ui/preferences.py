from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal

from .time_utils import now_iso

from .paths import default_preferences_path

ArmName = Literal["left", "right"]
ManualJointBackend = Literal["wireless-joint-position", "legacy-planner"]
EefControlBackend = Literal["eef-delta", "planner", "strict-motion-plan"]

DEFAULT_LINEAR_PRESETS_MM = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0)
DEFAULT_ANGULAR_PRESETS_DEG = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0)
DEFAULT_CHASSIS_DISTANCE_PRESETS_M = (0.02, 0.05, 0.1, 0.2, 0.5)
DEFAULT_CHASSIS_YAW_PRESETS_DEG = (1.0, 3.0, 5.0, 10.0)
DEFAULT_BODY_HEIGHT_PRESETS_MM = (10.0, 20.0, 50.0)
DEFAULT_BODY_SHIFT_PRESETS_MM = (10.0, 20.0, 50.0)
DEFAULT_WAIST_TURN_PRESETS_DEG = (5.0, 15.0, 30.0, 45.0, 90.0)
DEFAULT_SELECTED_LINEAR_STEP_MM = DEFAULT_LINEAR_PRESETS_MM[0]
DEFAULT_SELECTED_ANGULAR_STEP_DEG = DEFAULT_ANGULAR_PRESETS_DEG[0]
DEFAULT_SELECTED_CHASSIS_DISTANCE_M = DEFAULT_CHASSIS_DISTANCE_PRESETS_M[1]
DEFAULT_SELECTED_CHASSIS_YAW_DEG = DEFAULT_CHASSIS_YAW_PRESETS_DEG[1]
DEFAULT_SELECTED_BODY_HEIGHT_STEP_MM = DEFAULT_BODY_HEIGHT_PRESETS_MM[0]
DEFAULT_SELECTED_BODY_SHIFT_STEP_MM = DEFAULT_BODY_SHIFT_PRESETS_MM[0]
DEFAULT_SELECTED_WAIST_TURN_STEP_DEG = DEFAULT_WAIST_TURN_PRESETS_DEG[0]
DEFAULT_MANUAL_JOINT_BACKEND: ManualJointBackend = "wireless-joint-position"
DEFAULT_EEF_CONTROL_BACKEND: EefControlBackend = "eef-delta"
DEFAULT_CHASSIS_WHEEL_ALIGN_DELAY_S = 0.0
MAX_CHASSIS_WHEEL_ALIGN_DELAY_S = 2.0
DEFAULT_BODY_SHIFT_MAX_HEIGHT_DRIFT_M = 0.08
EEF_CONTROL_BACKENDS: tuple[EefControlBackend, ...] = ("eef-delta", "planner", "strict-motion-plan")
MAX_PRESET_COUNT = 10
STEP_MATCH_TOLERANCE = 1e-9


@dataclass(frozen=True)
class JogPreferences:
    active_arm: ArmName = "left"
    linear_presets_mm: tuple[float, ...] = DEFAULT_LINEAR_PRESETS_MM
    angular_presets_deg: tuple[float, ...] = DEFAULT_ANGULAR_PRESETS_DEG
    chassis_distance_presets_m: tuple[float, ...] = DEFAULT_CHASSIS_DISTANCE_PRESETS_M
    chassis_yaw_presets_deg: tuple[float, ...] = DEFAULT_CHASSIS_YAW_PRESETS_DEG
    body_height_presets_mm: tuple[float, ...] = DEFAULT_BODY_HEIGHT_PRESETS_MM
    body_shift_presets_mm: tuple[float, ...] = DEFAULT_BODY_SHIFT_PRESETS_MM
    waist_turn_presets_deg: tuple[float, ...] = DEFAULT_WAIST_TURN_PRESETS_DEG
    selected_linear_step_mm: float = DEFAULT_SELECTED_LINEAR_STEP_MM
    selected_angular_step_deg: float = DEFAULT_SELECTED_ANGULAR_STEP_DEG
    selected_chassis_distance_m: float = DEFAULT_SELECTED_CHASSIS_DISTANCE_M
    selected_chassis_yaw_deg: float = DEFAULT_SELECTED_CHASSIS_YAW_DEG
    selected_body_height_step_mm: float = DEFAULT_SELECTED_BODY_HEIGHT_STEP_MM
    selected_body_shift_step_mm: float = DEFAULT_SELECTED_BODY_SHIFT_STEP_MM
    selected_waist_turn_step_deg: float = DEFAULT_SELECTED_WAIST_TURN_STEP_DEG
    manual_joint_backend: ManualJointBackend = DEFAULT_MANUAL_JOINT_BACKEND
    eef_control_backend: EefControlBackend = DEFAULT_EEF_CONTROL_BACKEND
    chassis_wheel_align_delay_s: float = DEFAULT_CHASSIS_WHEEL_ALIGN_DELAY_S
    body_shift_max_height_drift_m: float = DEFAULT_BODY_SHIFT_MAX_HEIGHT_DRIFT_M
    updated_at: str | None = None

    @property
    def chassis_yaw_presets_rad(self) -> tuple[float, ...]:
        return tuple(math.radians(value) for value in self.chassis_yaw_presets_deg)

    @property
    def selected_chassis_yaw_rad(self) -> float:
        return math.radians(self.selected_chassis_yaw_deg)

    def as_dict(self) -> dict[str, Any]:
        return {
            "active_arm": self.active_arm,
            "linear_presets_mm": list(self.linear_presets_mm),
            "angular_presets_deg": list(self.angular_presets_deg),
            "chassis_distance_presets_m": list(self.chassis_distance_presets_m),
            "chassis_yaw_presets_deg": list(self.chassis_yaw_presets_deg),
            "chassis_yaw_presets_rad": list(self.chassis_yaw_presets_rad),
            "body_height_presets_mm": list(self.body_height_presets_mm),
            "body_shift_presets_mm": list(self.body_shift_presets_mm),
            "waist_turn_presets_deg": list(self.waist_turn_presets_deg),
            "selected_linear_step_mm": self.selected_linear_step_mm,
            "selected_angular_step_deg": self.selected_angular_step_deg,
            "selected_chassis_distance_m": self.selected_chassis_distance_m,
            "selected_chassis_yaw_deg": self.selected_chassis_yaw_deg,
            "selected_chassis_yaw_rad": self.selected_chassis_yaw_rad,
            "selected_body_height_step_mm": self.selected_body_height_step_mm,
            "selected_body_shift_step_mm": self.selected_body_shift_step_mm,
            "selected_waist_turn_step_deg": self.selected_waist_turn_step_deg,
            "manual_joint_backend": self.manual_joint_backend,
            "eef_control_backend": self.eef_control_backend,
            "chassis_wheel_align_delay_s": self.chassis_wheel_align_delay_s,
            "body_shift_max_height_drift_m": self.body_shift_max_height_drift_m,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any] | None,
        *,
        strict: bool = False,
        defaults: "JogPreferences | None" = None,
    ) -> "JogPreferences":
        payload = payload or {}
        defaults = defaults or cls()
        arm = _normalize_arm(payload.get("active_arm", "left"), strict=strict)
        linear = normalize_presets(
            payload.get("linear_presets_mm"),
            default=defaults.linear_presets_mm,
            label="linear_presets_mm",
            strict=strict,
        )
        angular = normalize_presets(
            payload.get("angular_presets_deg"),
            default=defaults.angular_presets_deg,
            label="angular_presets_deg",
            strict=strict,
        )
        chassis_distance = normalize_presets(
            payload.get("chassis_distance_presets_m"),
            default=defaults.chassis_distance_presets_m,
            label="chassis_distance_presets_m",
            strict=strict,
        )
        chassis_yaw = _normalize_chassis_yaw_presets(payload, default=defaults.chassis_yaw_presets_deg, strict=strict)
        body_height = normalize_presets(
            payload.get("body_height_presets_mm"),
            default=defaults.body_height_presets_mm,
            label="body_height_presets_mm",
            strict=strict,
        )
        body_shift = normalize_presets(
            payload.get("body_shift_presets_mm"),
            default=defaults.body_shift_presets_mm,
            label="body_shift_presets_mm",
            strict=strict,
        )
        waist_turn = normalize_presets(
            payload.get("waist_turn_presets_deg"),
            default=defaults.waist_turn_presets_deg,
            label="waist_turn_presets_deg",
            strict=strict,
        )
        selected_linear = normalize_selected_step(
            payload.get("selected_linear_step_mm"),
            options=linear,
            default=defaults.selected_linear_step_mm,
            label="selected_linear_step_mm",
            strict=strict,
        )
        selected_angular = normalize_selected_step(
            payload.get("selected_angular_step_deg"),
            options=angular,
            default=defaults.selected_angular_step_deg,
            label="selected_angular_step_deg",
            strict=strict,
        )
        selected_chassis_distance = normalize_selected_step(
            payload.get("selected_chassis_distance_m"),
            options=chassis_distance,
            default=defaults.selected_chassis_distance_m,
            label="selected_chassis_distance_m",
            strict=strict,
        )
        selected_chassis_yaw = normalize_selected_step(
            _raw_chassis_yaw_selected_deg(payload),
            options=chassis_yaw,
            default=defaults.selected_chassis_yaw_deg,
            label="selected_chassis_yaw_deg",
            strict=strict,
        )
        selected_body_height = normalize_selected_step(
            payload.get("selected_body_height_step_mm"),
            options=body_height,
            default=defaults.selected_body_height_step_mm,
            label="selected_body_height_step_mm",
            strict=strict,
        )
        selected_body_shift = normalize_selected_step(
            payload.get("selected_body_shift_step_mm"),
            options=body_shift,
            default=defaults.selected_body_shift_step_mm,
            label="selected_body_shift_step_mm",
            strict=strict,
        )
        selected_waist_turn = normalize_selected_step(
            payload.get("selected_waist_turn_step_deg"),
            options=waist_turn,
            default=defaults.selected_waist_turn_step_deg,
            label="selected_waist_turn_step_deg",
            strict=strict,
        )
        manual_joint_backend = _normalize_manual_joint_backend(
            payload.get("manual_joint_backend", defaults.manual_joint_backend),
            strict=strict,
        )
        eef_control_backend = _normalize_eef_control_backend(
            payload.get("eef_control_backend", defaults.eef_control_backend),
            strict=strict,
        )
        chassis_wheel_align_delay_s = _normalize_chassis_wheel_align_delay(
            payload.get("chassis_wheel_align_delay_s", defaults.chassis_wheel_align_delay_s),
            strict=strict,
        )
        body_shift_max_height_drift_m = _normalize_body_shift_max_height_drift(
            payload.get("body_shift_max_height_drift_m", defaults.body_shift_max_height_drift_m),
            strict=strict,
        )
        updated_at = payload.get("updated_at")
        return cls(
            active_arm=arm,
            linear_presets_mm=linear,
            angular_presets_deg=angular,
            chassis_distance_presets_m=chassis_distance,
            chassis_yaw_presets_deg=chassis_yaw,
            body_height_presets_mm=body_height,
            body_shift_presets_mm=body_shift,
            waist_turn_presets_deg=waist_turn,
            selected_linear_step_mm=selected_linear,
            selected_angular_step_deg=selected_angular,
            selected_chassis_distance_m=selected_chassis_distance,
            selected_chassis_yaw_deg=selected_chassis_yaw,
            selected_body_height_step_mm=selected_body_height,
            selected_body_shift_step_mm=selected_body_shift,
            selected_waist_turn_step_deg=selected_waist_turn,
            manual_joint_backend=manual_joint_backend,
            eef_control_backend=eef_control_backend,
            chassis_wheel_align_delay_s=chassis_wheel_align_delay_s,
            body_shift_max_height_drift_m=body_shift_max_height_drift_m,
            updated_at=str(updated_at) if updated_at else None,
        )

    def with_updates(
        self,
        *,
        active_arm: str | None = None,
        linear_presets_mm: Iterable[float] | None = None,
        angular_presets_deg: Iterable[float] | None = None,
        chassis_distance_presets_m: Iterable[float] | None = None,
        chassis_yaw_presets_deg: Iterable[float] | None = None,
        chassis_yaw_presets_rad: Iterable[float] | None = None,
        body_height_presets_mm: Iterable[float] | None = None,
        body_shift_presets_mm: Iterable[float] | None = None,
        waist_turn_presets_deg: Iterable[float] | None = None,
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
    ) -> "JogPreferences":
        linear = normalize_presets(
            self.linear_presets_mm if linear_presets_mm is None else linear_presets_mm,
            default=DEFAULT_LINEAR_PRESETS_MM,
            label="linear_presets_mm",
            strict=True,
        )
        angular = normalize_presets(
            self.angular_presets_deg if angular_presets_deg is None else angular_presets_deg,
            default=DEFAULT_ANGULAR_PRESETS_DEG,
            label="angular_presets_deg",
            strict=True,
        )
        chassis_distance = normalize_presets(
            self.chassis_distance_presets_m if chassis_distance_presets_m is None else chassis_distance_presets_m,
            default=DEFAULT_CHASSIS_DISTANCE_PRESETS_M,
            label="chassis_distance_presets_m",
            strict=True,
        )
        if chassis_yaw_presets_deg is not None:
            raw_chassis_yaw = chassis_yaw_presets_deg
            chassis_yaw_label = "chassis_yaw_presets_deg"
        elif chassis_yaw_presets_rad is not None:
            raw_chassis_yaw = [math.degrees(value) for value in chassis_yaw_presets_rad]
            chassis_yaw_label = "chassis_yaw_presets_rad"
        else:
            raw_chassis_yaw = self.chassis_yaw_presets_deg
            chassis_yaw_label = "chassis_yaw_presets_deg"
        chassis_yaw = normalize_chassis_yaw_presets(
            raw_chassis_yaw,
            default=DEFAULT_CHASSIS_YAW_PRESETS_DEG,
            label=chassis_yaw_label,
            strict=True,
        )
        body_height = normalize_presets(
            self.body_height_presets_mm if body_height_presets_mm is None else body_height_presets_mm,
            default=DEFAULT_BODY_HEIGHT_PRESETS_MM,
            label="body_height_presets_mm",
            strict=True,
        )
        body_shift = normalize_presets(
            self.body_shift_presets_mm if body_shift_presets_mm is None else body_shift_presets_mm,
            default=DEFAULT_BODY_SHIFT_PRESETS_MM,
            label="body_shift_presets_mm",
            strict=True,
        )
        waist_turn = normalize_presets(
            self.waist_turn_presets_deg if waist_turn_presets_deg is None else waist_turn_presets_deg,
            default=DEFAULT_WAIST_TURN_PRESETS_DEG,
            label="waist_turn_presets_deg",
            strict=True,
        )
        selected_linear = normalize_selected_step(
            self.selected_linear_step_mm if selected_linear_step_mm is None else selected_linear_step_mm,
            options=linear,
            default=DEFAULT_SELECTED_LINEAR_STEP_MM,
            label="selected_linear_step_mm",
            strict=selected_linear_step_mm is not None,
        )
        selected_angular = normalize_selected_step(
            self.selected_angular_step_deg if selected_angular_step_deg is None else selected_angular_step_deg,
            options=angular,
            default=DEFAULT_SELECTED_ANGULAR_STEP_DEG,
            label="selected_angular_step_deg",
            strict=selected_angular_step_deg is not None,
        )
        selected_chassis_distance = normalize_selected_step(
            self.selected_chassis_distance_m if selected_chassis_distance_m is None else selected_chassis_distance_m,
            options=chassis_distance,
            default=DEFAULT_SELECTED_CHASSIS_DISTANCE_M,
            label="selected_chassis_distance_m",
            strict=selected_chassis_distance_m is not None,
        )
        if selected_chassis_yaw_deg is not None:
            raw_selected_chassis_yaw = selected_chassis_yaw_deg
            selected_chassis_yaw_strict = True
        elif selected_chassis_yaw_rad is not None:
            raw_selected_chassis_yaw = math.degrees(selected_chassis_yaw_rad)
            selected_chassis_yaw_strict = True
        else:
            raw_selected_chassis_yaw = self.selected_chassis_yaw_deg
            selected_chassis_yaw_strict = False
        selected_chassis_yaw = normalize_selected_step(
            rounded_chassis_yaw_deg(raw_selected_chassis_yaw),
            options=chassis_yaw,
            default=DEFAULT_SELECTED_CHASSIS_YAW_DEG,
            label="selected_chassis_yaw_deg",
            strict=selected_chassis_yaw_strict,
        )
        selected_body_height = normalize_selected_step(
            self.selected_body_height_step_mm
            if selected_body_height_step_mm is None
            else selected_body_height_step_mm,
            options=body_height,
            default=DEFAULT_SELECTED_BODY_HEIGHT_STEP_MM,
            label="selected_body_height_step_mm",
            strict=selected_body_height_step_mm is not None,
        )
        selected_body_shift = normalize_selected_step(
            self.selected_body_shift_step_mm
            if selected_body_shift_step_mm is None
            else selected_body_shift_step_mm,
            options=body_shift,
            default=DEFAULT_SELECTED_BODY_SHIFT_STEP_MM,
            label="selected_body_shift_step_mm",
            strict=selected_body_shift_step_mm is not None,
        )
        selected_waist_turn = normalize_selected_step(
            self.selected_waist_turn_step_deg
            if selected_waist_turn_step_deg is None
            else selected_waist_turn_step_deg,
            options=waist_turn,
            default=DEFAULT_SELECTED_WAIST_TURN_STEP_DEG,
            label="selected_waist_turn_step_deg",
            strict=selected_waist_turn_step_deg is not None,
        )
        return JogPreferences(
            active_arm=_normalize_arm(active_arm or self.active_arm, strict=True),
            linear_presets_mm=linear,
            angular_presets_deg=angular,
            chassis_distance_presets_m=chassis_distance,
            chassis_yaw_presets_deg=chassis_yaw,
            body_height_presets_mm=body_height,
            body_shift_presets_mm=body_shift,
            waist_turn_presets_deg=waist_turn,
            selected_linear_step_mm=selected_linear,
            selected_angular_step_deg=selected_angular,
            selected_chassis_distance_m=selected_chassis_distance,
            selected_chassis_yaw_deg=selected_chassis_yaw,
            selected_body_height_step_mm=selected_body_height,
            selected_body_shift_step_mm=selected_body_shift,
            selected_waist_turn_step_deg=selected_waist_turn,
            manual_joint_backend=_normalize_manual_joint_backend(
                self.manual_joint_backend if manual_joint_backend is None else manual_joint_backend,
                strict=True,
            ),
            eef_control_backend=_normalize_eef_control_backend(
                self.eef_control_backend if eef_control_backend is None else eef_control_backend,
                strict=True,
            ),
            chassis_wheel_align_delay_s=_normalize_chassis_wheel_align_delay(
                self.chassis_wheel_align_delay_s
                if chassis_wheel_align_delay_s is None
                else chassis_wheel_align_delay_s,
                strict=True,
            ),
            body_shift_max_height_drift_m=_normalize_body_shift_max_height_drift(
                self.body_shift_max_height_drift_m
                if body_shift_max_height_drift_m is None
                else body_shift_max_height_drift_m,
                strict=True,
            ),
            updated_at=now_iso(),
        )


class PreferencesStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser() if path else default_preferences_path()

    def load(self, *, defaults: JogPreferences | None = None) -> JogPreferences:
        if not self.path.exists():
            return defaults or JogPreferences()
        try:
            payload = json.loads(self.path.read_text())
            return JogPreferences.from_dict(payload, defaults=defaults)
        except Exception:
            return defaults or JogPreferences()

    def save(self, preferences: JogPreferences) -> JogPreferences:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp")
        tmp.write_text(json.dumps(preferences.as_dict(), indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)
        return preferences


def _normalize_chassis_yaw_presets(
    payload: dict[str, Any],
    *,
    default: tuple[float, ...],
    strict: bool,
) -> tuple[float, ...]:
    if "chassis_yaw_presets_deg" in payload:
        return normalize_chassis_yaw_presets(
            payload.get("chassis_yaw_presets_deg"),
            default=default,
            label="chassis_yaw_presets_deg",
            strict=strict,
        )
    if "chassis_yaw_presets_rad" in payload:
        raw_values = payload.get("chassis_yaw_presets_rad")
        if raw_values is not None:
            try:
                raw_values = [math.degrees(float(value)) for value in raw_values]
            except (TypeError, ValueError):
                if strict:
                    raise ValueError("chassis_yaw_presets_rad contains non-numeric value") from None
        return normalize_chassis_yaw_presets(
            raw_values,
            default=default,
            label="chassis_yaw_presets_rad",
            strict=strict,
        )
    return default


def _raw_chassis_yaw_selected_deg(payload: dict[str, Any]) -> object:
    if "selected_chassis_yaw_deg" in payload:
        return rounded_chassis_yaw_deg(payload.get("selected_chassis_yaw_deg"))
    if "selected_chassis_yaw_rad" in payload:
        raw_value = payload.get("selected_chassis_yaw_rad")
        try:
            return rounded_chassis_yaw_deg(math.degrees(float(raw_value)))
        except (TypeError, ValueError):
            return raw_value
    return None


def normalize_chassis_yaw_presets(
    values: Iterable[float] | None,
    *,
    default: tuple[float, ...],
    label: str,
    strict: bool,
) -> tuple[float, ...]:
    normalized = normalize_presets(values, default=default, label=label, strict=strict)
    rounded: list[float] = []
    for value in normalized:
        yaw_deg = rounded_chassis_yaw_deg(value)
        if not isinstance(yaw_deg, (int, float)) or not math.isfinite(float(yaw_deg)) or float(yaw_deg) <= 0:
            if strict:
                raise ValueError(f"{label} values must round to positive integer degrees")
            continue
        yaw_float = float(yaw_deg)
        if yaw_float not in rounded:
            rounded.append(yaw_float)
    if not rounded:
        if strict:
            raise ValueError(f"{label} must contain at least one positive integer degree value")
        return default
    return tuple(rounded)


def rounded_chassis_yaw_deg(value: object) -> object:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(numeric):
        return value
    return float(round(numeric))


def _normalize_chassis_wheel_align_delay(value: object, *, strict: bool) -> float:
    try:
        delay = float(value)
    except (TypeError, ValueError):
        if strict:
            raise ValueError("chassis_wheel_align_delay_s must be numeric") from None
        return DEFAULT_CHASSIS_WHEEL_ALIGN_DELAY_S
    if not math.isfinite(delay) or delay < 0.0 or delay > MAX_CHASSIS_WHEEL_ALIGN_DELAY_S:
        if strict:
            raise ValueError(
                f"chassis_wheel_align_delay_s must be within [0, {MAX_CHASSIS_WHEEL_ALIGN_DELAY_S}] seconds"
            )
        return DEFAULT_CHASSIS_WHEEL_ALIGN_DELAY_S
    return delay


def _normalize_body_shift_max_height_drift(value: object, *, strict: bool) -> float:
    try:
        drift = float(value)
    except (TypeError, ValueError):
        if strict:
            raise ValueError("body_shift_max_height_drift_m must be numeric") from None
        return DEFAULT_BODY_SHIFT_MAX_HEIGHT_DRIFT_M
    if not math.isfinite(drift) or drift < 0.0:
        if strict:
            raise ValueError("body_shift_max_height_drift_m must be finite and non-negative")
        return DEFAULT_BODY_SHIFT_MAX_HEIGHT_DRIFT_M
    return drift


def normalize_presets(
    values: Iterable[float] | None,
    *,
    default: tuple[float, ...],
    label: str,
    strict: bool,
) -> tuple[float, ...]:
    if values is None:
        return default
    normalized: list[float] = []
    for raw in values:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            if strict:
                raise ValueError(f"{label} contains non-numeric value: {raw!r}") from None
            continue
        if not math.isfinite(value) or value <= 0:
            if strict:
                raise ValueError(f"{label} values must be finite and positive")
            continue
        normalized.append(value)
    if not normalized:
        if strict:
            raise ValueError(f"{label} must contain at least one positive value")
        return default
    if len(normalized) > MAX_PRESET_COUNT:
        if strict:
            raise ValueError(f"{label} cannot contain more than {MAX_PRESET_COUNT} values")
        normalized = normalized[:MAX_PRESET_COUNT]
    return tuple(normalized)


def normalize_selected_step(
    value: object,
    *,
    options: tuple[float, ...],
    default: float,
    label: str,
    strict: bool,
) -> float:
    fallback = float(options[0]) if options else float(default)
    if value is None:
        return fallback
    try:
        selected = float(value)
    except (TypeError, ValueError):
        if strict:
            raise ValueError(f"{label} must be numeric") from None
        return fallback
    if not math.isfinite(selected) or selected <= 0:
        if strict:
            raise ValueError(f"{label} must be finite and positive")
        return fallback
    for option in options:
        if math.isclose(float(option), selected, rel_tol=0.0, abs_tol=STEP_MATCH_TOLERANCE):
            return float(option)
    if strict:
        values = ", ".join(str(option) for option in options)
        raise ValueError(f"{label} must match one of: {values}")
    return fallback


def _normalize_arm(value: object, *, strict: bool) -> ArmName:
    arm = str(value).lower()
    if arm in {"left", "right"}:
        return arm  # type: ignore[return-value]
    if strict:
        raise ValueError(f"unsupported arm: {value}")
    return "left"


def _normalize_manual_joint_backend(value: object, *, strict: bool) -> ManualJointBackend:
    backend = str(value).strip().lower()
    if backend in {"wireless-joint-position", "legacy-planner"}:
        return backend  # type: ignore[return-value]
    if strict:
        raise ValueError(f"unsupported manual joint backend: {value}")
    return DEFAULT_MANUAL_JOINT_BACKEND


def _normalize_eef_control_backend(value: object, *, strict: bool) -> EefControlBackend:
    backend = str(value).strip().lower()
    if backend in EEF_CONTROL_BACKENDS:
        return backend  # type: ignore[return-value]
    if strict:
        raise ValueError(f"unsupported EEF control backend: {value}")
    return DEFAULT_EEF_CONTROL_BACKEND
