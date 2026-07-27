from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable
from uuid import uuid4

from .paths import default_saved_preset_dir


WAIST_JOINT_NAMES = (
    "idx01_body_joint1",
    "idx02_body_joint2",
    "idx03_body_joint3",
    "idx04_body_joint4",
    "idx05_body_joint5",
)
HEAD_JOINT_NAMES = (
    "idx11_head_joint1",
    "idx12_head_joint2",
    "idx13_head_joint3",
)
LEFT_ARM_JOINT_NAMES = (
    "idx21_arm_l_joint1",
    "idx22_arm_l_joint2",
    "idx23_arm_l_joint3",
    "idx24_arm_l_joint4",
    "idx25_arm_l_joint5",
    "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
)
RIGHT_ARM_JOINT_NAMES = (
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
)
UPPER_BODY_JOINT_NAMES = WAIST_JOINT_NAMES + HEAD_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES

DEFAULT_JOINT_PRESET_PATHS: tuple[str, ...] = ()
SAVED_JOINT_PRESET_FORMAT = "robot_motion_console_saved_joint_preset.v1"

JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "idx01_body_joint1": (-1.082104, 0.000174),
    "idx02_body_joint2": (-0.000174, 2.652900),
    "idx03_body_joint3": (-1.919862, 1.570970),
    "idx04_body_joint4": (-0.436332, 0.436332),
    "idx05_body_joint5": (-3.045599, 3.045599),
    "idx11_head_joint1": (-1.570970, 1.570970),
    "idx12_head_joint2": (-0.349240, 0.349240),
    "idx13_head_joint3": (-0.534773, 0.534773),
    "idx21_arm_l_joint1": (-3.071796, 3.071796),
    "idx22_arm_l_joint2": (-2.059505, 2.059505),
    "idx23_arm_l_joint3": (-3.071796, 3.071796),
    "idx24_arm_l_joint4": (-2.495838, 1.012308),
    "idx25_arm_l_joint5": (-3.071796, 3.071796),
    "idx26_arm_l_joint6": (-1.012308, 1.012308),
    "idx27_arm_l_joint7": (-1.535907, 1.535907),
    "idx61_arm_r_joint1": (-3.071796, 3.071796),
    "idx62_arm_r_joint2": (-2.059505, 2.059505),
    "idx63_arm_r_joint3": (-3.071796, 3.071796),
    "idx64_arm_r_joint4": (-2.495838, 1.012308),
    "idx65_arm_r_joint5": (-3.071796, 3.071796),
    "idx66_arm_r_joint6": (-1.012308, 1.012308),
    "idx67_arm_r_joint7": (-1.535907, 1.535907),
}


@dataclass(frozen=True)
class JointPreset:
    name: str
    label: str
    source_path: str
    joint_positions: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        groups = self.grouped_positions()
        return {
            "name": self.name,
            "label": self.label,
            "source_path": self.source_path,
            "joint_count": len(self.joint_positions),
            "groups": {name: len(values) for name, values in groups.items() if values},
            "joint_positions": {name: self.joint_positions[name] for name in sorted(self.joint_positions)},
        }

    def grouped_positions(self) -> dict[str, list[float]]:
        return {
            "waist": _ordered_values(self.joint_positions, WAIST_JOINT_NAMES),
            "head": _ordered_values(self.joint_positions, HEAD_JOINT_NAMES),
            "left_arm": _ordered_values(self.joint_positions, LEFT_ARM_JOINT_NAMES),
            "right_arm": _ordered_values(self.joint_positions, RIGHT_ARM_JOINT_NAMES),
        }

    def target_joint_names(self, *, include_head: bool = True) -> list[str]:
        names: list[str] = []
        for group in (WAIST_JOINT_NAMES, HEAD_JOINT_NAMES if include_head else (), LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES):
            for name in group:
                if name in self.joint_positions:
                    names.append(name)
        return names


class JointPresetLibrary:
    def __init__(
        self,
        paths: Iterable[str | Path] = DEFAULT_JOINT_PRESET_PATHS,
        *,
        saved_dir: str | Path | None = None,
    ):
        self.paths = tuple(Path(path).expanduser() for path in paths)
        self.saved_dir = Path(saved_dir).expanduser() if saved_dir else None
        self._presets: dict[str, JointPreset] | None = None
        self._errors: dict[str, str] = {}

    @property
    def errors(self) -> dict[str, str]:
        self._ensure_loaded()
        return dict(self._errors)

    @property
    def source_paths(self) -> list[str]:
        paths = [str(path) for path in self.paths]
        if self.saved_dir is not None:
            paths.append(str(self.saved_dir))
        return paths

    def list_presets(self) -> list[JointPreset]:
        self._ensure_loaded()
        assert self._presets is not None
        return list(self._presets.values())

    def get(self, name: str) -> JointPreset:
        self._ensure_loaded()
        assert self._presets is not None
        try:
            return self._presets[name]
        except KeyError:
            raise ValueError(f"unknown joint preset: {name}") from None

    def _ensure_loaded(self) -> None:
        if self._presets is not None:
            return
        self.reload()

    def reload(self) -> None:
        presets: dict[str, JointPreset] = {}
        errors: dict[str, str] = {}
        for path in self.paths:
            _load_path(path, presets, errors)
        if self.saved_dir is not None:
            _load_path(self.saved_dir, presets, errors)
        self._presets = dict(sorted(presets.items()))
        self._errors = errors

    def save_preset(self, label: str, joint_positions: dict[str, float]) -> JointPreset:
        label = label.strip()
        if not label:
            raise ValueError("preset name is required")
        if self.saved_dir is None:
            raise ValueError("saved preset directory is not configured")
        positions = _validate_positions({name: value for name, value in joint_positions.items() if name in UPPER_BODY_JOINT_NAMES})
        if not positions:
            raise ValueError("no upper-body joint positions to save")
        self.saved_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        name = f"saved_pose.{stamp}_{uuid4().hex[:8]}"
        slug = _filename_slug(label)
        filename = f"{stamp}_{slug}_{uuid4().hex[:8]}.json" if slug else f"{stamp}_{uuid4().hex[:8]}.json"
        path = self.saved_dir / filename
        payload = {
            "format": SAVED_JOINT_PRESET_FORMAT,
            "name": name,
            "label": label,
            "created_at": now.isoformat().replace("+00:00", "Z"),
            "joint_positions": {joint_name: positions[joint_name] for joint_name in sorted(positions)},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.reload()
        return self.get(name)

    def delete_saved_preset(self, name: str) -> JointPreset:
        if self.saved_dir is None:
            raise ValueError("saved preset directory is not configured")
        if not name.startswith("saved_pose."):
            raise ValueError("only saved custom presets can be deleted")
        preset = self.get(name)
        source_path = Path(preset.source_path).expanduser()
        saved_root = self.saved_dir.expanduser()
        try:
            resolved_source = source_path.resolve()
            resolved_saved_root = saved_root.resolve()
        except Exception as exc:
            raise ValueError(f"cannot resolve saved preset path: {exc}") from exc
        if not resolved_source.is_file():
            raise ValueError(f"saved preset source is not a file: {source_path}")
        if resolved_source.parent != resolved_saved_root and resolved_saved_root not in resolved_source.parents:
            raise ValueError("preset is not under the saved preset directory")
        resolved_source.unlink()
        self.reload()
        return preset


def _load_path(path: Path, presets: dict[str, JointPreset], errors: dict[str, str]) -> None:
    if not path.exists():
        return
    if path.is_dir():
        for child in sorted(path.glob("*.json")):
            _load_path(child, presets, errors)
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded, load_errors = _load_presets_from_payload(path, payload)
        errors.update(load_errors)
        for preset in loaded:
            presets[preset.name] = preset
    except Exception as exc:
        errors[str(path)] = str(exc)


def _load_presets_from_payload(path: Path, payload: dict[str, Any]) -> tuple[list[JointPreset], dict[str, str]]:
    if payload.get("format") == SAVED_JOINT_PRESET_FORMAT:
        return _load_saved_preset(path, payload)
    if "recorded_commands" in payload:
        return _load_recorded_command_presets(path, payload)
    if "joint_names" in payload:
        return _load_narwhal_presets(path, payload)
    if {"head", "waist", "left_arm", "right_arm"}.issubset(payload.keys()):
        return _load_initial_pose_presets(path, payload)
    return [], {}


def _load_saved_preset(path: Path, payload: dict[str, Any]) -> tuple[list[JointPreset], dict[str, str]]:
    positions = payload.get("joint_positions")
    if not isinstance(positions, dict):
        return [], {str(path): "saved preset missing joint_positions object"}
    try:
        preset = JointPreset(
            name=str(payload.get("name") or f"saved_pose.{path.stem}"),
            label=str(payload.get("label") or payload.get("name") or path.stem),
            source_path=str(path),
            joint_positions=_validate_positions(
                {str(name): float(value) for name, value in positions.items() if isinstance(value, (int, float))}
            ),
        )
    except ValueError as exc:
        return [], {str(path): str(exc)}
    if not preset.joint_positions:
        return [], {str(path): "saved preset has no valid upper-body joints"}
    return [preset], {}


def _load_recorded_command_presets(path: Path, payload: dict[str, Any]) -> tuple[list[JointPreset], dict[str, str]]:
    commands = payload.get("recorded_commands")
    if not isinstance(commands, list):
        return [], {str(path): "recorded command preset missing recorded_commands list"}
    presets: list[JointPreset] = []
    errors: dict[str, str] = {}
    for fallback_index, command in enumerate(commands, start=1):
        if command is None:
            continue
        if not isinstance(command, dict):
            errors[f"{path}:recorded_commands[{fallback_index}]"] = "recorded command must be an object or null"
            continue
        joint_names = command.get("joint_names")
        joint_positions = command.get("joint_positions")
        index = command.get("index", fallback_index)
        try:
            numeric_index = int(index)
        except (TypeError, ValueError):
            numeric_index = fallback_index
        if not isinstance(joint_names, list) or not _is_number_list(joint_positions):
            errors[f"{path}:recorded_commands[{numeric_index}]"] = "recorded command missing joint_names or joint_positions"
            continue
        try:
            name = f"{path.stem}.{numeric_index}"
            presets.append(_make_preset(path, name, name, [str(name) for name in joint_names], joint_positions))
        except ValueError as exc:
            errors[f"{path}:{path.stem}.{numeric_index}"] = str(exc)
    return presets, errors


def _load_narwhal_presets(path: Path, payload: dict[str, Any]) -> tuple[list[JointPreset], dict[str, str]]:
    joint_names = [str(name) for name in payload["joint_names"]]
    presets: list[JointPreset] = []
    errors: dict[str, str] = {}
    for key, value in payload.items():
        if key.endswith("_joint_positions") and _is_number_list(value) and len(value) == len(joint_names):
            name = f"narwhal.{key[:-16]}"
            try:
                presets.append(_make_preset(path, name, key, joint_names, value))
            except ValueError as exc:
                errors[f"{path}:{name}"] = str(exc)
    for index, value in enumerate(payload.get("body_poses", [])):
        if _is_number_list(value) and len(value) == len(joint_names):
            name = f"narwhal.body_poses.{index}"
            try:
                presets.append(_make_preset(path, name, f"body_poses[{index}]", joint_names, value))
            except ValueError as exc:
                errors[f"{path}:{name}"] = str(exc)
    return presets, errors


def _load_initial_pose_presets(path: Path, payload: dict[str, Any]) -> tuple[list[JointPreset], dict[str, str]]:
    suffixes = sorted(
        {
            key.split("_", 2)[-1]
            for section in ("head", "waist", "left_arm", "right_arm")
            for key in payload.get(section, {})
        }
    )
    presets: list[JointPreset] = []
    errors: dict[str, str] = {}
    for suffix in suffixes:
        positions: dict[str, float] = {}
        _merge_section(positions, payload["waist"], f"waist_{suffix}", WAIST_JOINT_NAMES)
        _merge_section(positions, payload["head"], f"head_{suffix}", HEAD_JOINT_NAMES)
        _merge_section(positions, payload["left_arm"], f"left_arm_{suffix}", LEFT_ARM_JOINT_NAMES)
        _merge_section(positions, payload["right_arm"], f"right_arm_{suffix}", RIGHT_ARM_JOINT_NAMES)
        if positions:
            label = f"initial_pose.{suffix}"
            try:
                presets.append(JointPreset(name=label, label=label, source_path=str(path), joint_positions=_validate_positions(positions)))
            except ValueError as exc:
                errors[f"{path}:{label}"] = str(exc)
    return presets, errors


def _merge_section(
    out: dict[str, float],
    section: dict[str, Any],
    key: str,
    joint_names: tuple[str, ...],
) -> None:
    values = section.get(key)
    if not _is_number_list(values):
        return
    if len(values) != len(joint_names):
        return
    for name, value in zip(joint_names, values):
        out[name] = float(value)


def _make_preset(path: Path, name: str, label: str, joint_names: list[str], values: list[float]) -> JointPreset:
    positions = {name: float(value) for name, value in zip(joint_names, values) if name in UPPER_BODY_JOINT_NAMES}
    return JointPreset(name=name, label=label, source_path=str(path), joint_positions=_validate_positions(positions))


def _validate_positions(positions: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, value in positions.items():
        if name not in JOINT_LIMITS_RAD:
            continue
        lo, hi = JOINT_LIMITS_RAD[name]
        if not (lo <= float(value) <= hi):
            raise ValueError(f"{name}={value:.6f} outside [{lo:.6f}, {hi:.6f}]")
        out[name] = float(value)
    return out


def _ordered_values(positions: dict[str, float], joint_names: tuple[str, ...]) -> list[float]:
    if not all(name in positions for name in joint_names):
        return []
    return [positions[name] for name in joint_names]


def _is_number_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, (int, float)) for item in value)


def _filename_slug(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", label.strip()).strip("._-")
    return slug[:48]
