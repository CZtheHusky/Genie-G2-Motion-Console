from __future__ import annotations

from pathlib import Path

CONFIG_ROOT = Path.home() / ".config" / "robot-motion-console"

PREFERENCES_PATH = CONFIG_ROOT / "robot_motion_console.json"
SAVED_PRESET_DIR = CONFIG_ROOT / "robot_motion_console_saved_poses"


def default_preferences_path() -> Path:
    return PREFERENCES_PATH


def default_saved_preset_dir() -> Path:
    return SAVED_PRESET_DIR
