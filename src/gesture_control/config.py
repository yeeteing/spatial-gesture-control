"""Configuration loading.

Defaults live in the dataclasses below and in config/default.toml.
config/local.toml (optional, git ignored) overrides them for personal tuning.
"""
from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:  # Python 3.11+
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover, Python 3.9/3.10
    import tomli as tomllib  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.toml"
CALIBRATION_CONFIG = PROJECT_ROOT / "config" / "calibration.toml"   # written by --calibrate
LOCAL_CONFIG = PROJECT_ROOT / "config" / "local.toml"


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass
class TrackerConfig:
    model_path: str = "models/hand_landmarker.task"
    max_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    match_max_distance: float = 0.25
    lost_grace_s: float = 0.30
    input_width: int = 640
    delegate: str = "gpu"
    invert_handedness: bool = False


@dataclass
class SmoothingConfig:
    min_cutoff: float = 1.0
    beta: float = 4.0
    d_cutoff: float = 1.0
    velocity_alpha: float = 0.35


@dataclass
class PoseConfig:
    finger_extended_max_pip_deg: float = 45.0
    finger_curled_min_pip_deg: float = 65.0
    thumb_extended_max_bend_deg: float = 45.0
    pinch_on_ratio: float = 0.30
    pinch_off_ratio: float = 0.42
    pinch_middle_on_ratio: float = 0.30
    pinch_middle_off_ratio: float = 0.42
    pinch_two_max_gap: float = 0.35
    pinch_min_index_reach: float = 1.1
    stable_frames: int = 3
    confidence_window: int = 15
    palm_facing_threshold: float = 0.5
    invert_palm_facing: bool = False


@dataclass
class DebugConfig:
    show_window: bool = True
    jitter_window: int = 30
    window_name: str = "Spatial Gesture Control | Phase 1"
    display_width: int = 960


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)

    def resolve(self, path: str) -> Path:
        """Resolve a path from the config relative to the project root."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else PROJECT_ROOT / p


def _apply(section_obj: Any, values: dict, section: str) -> None:
    known = {f.name: f for f in dataclasses.fields(section_obj)}
    for key, value in values.items():
        if key not in known:
            print(f"[config] warning: unknown key [{section}].{key} ignored", file=sys.stderr)
            continue
        current = getattr(section_obj, key)
        # Keep types stable: ints written as 1.0 etc.
        if isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        setattr(section_obj, key, value)


def load_config(path: Optional[Path] = None, include_calibration: bool = True) -> AppConfig:
    """Load defaults, then default.toml, calibration.toml, local.toml, then an explicit file.

    Calibration itself passes include_calibration=False so a previous calibration result
    never becomes the baseline for the next one.
    """
    cfg = AppConfig()
    files = [DEFAULT_CONFIG] + ([CALIBRATION_CONFIG] if include_calibration else []) + [LOCAL_CONFIG]
    if path is not None:
        files.append(Path(path))
    for f in files:
        if not f.exists():
            if path is not None and f == Path(path):
                raise FileNotFoundError(f"config file not found: {f}")
            continue
        with open(f, "rb") as fh:
            data = tomllib.load(fh)
        for section, values in data.items():
            if not hasattr(cfg, section) or not isinstance(values, dict):
                print(f"[config] warning: unknown section [{section}] in {f}", file=sys.stderr)
                continue
            _apply(getattr(cfg, section), values, section)
    return cfg
