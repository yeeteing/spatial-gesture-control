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
    window_name: str = "Spatial Gesture Control"
    display_width: int = 960


@dataclass
class ControlConfig:
    mode: str = "dry_run"               # off | dry_run | live (live moves the real mouse)
    cursor_mode: str = "absolute"       # absolute (hand position = cursor position) | relative
    cursor_point: str = "fingertip"     # absolute: fingertip | palm
    cursor_box: str = "fixed"      # absolute: "activation" = area placed around the hand when
                                        # activating; "fixed" = use `box`
    box_size: tuple = (0.4, 0.35)       # absolute, activation: area size (frame widths, heights)
    box_margin: tuple = (0.08, 0.12)    # keep the area this far inside the frame (x, y)
    box: tuple = (0.06, 0.06, 0.94, 0.7)  # absolute, fixed: camera area (x0, y0, x1, y1) mapped to the screen
    cursor_min_cutoff: float = 0.7      # absolute: extra smoothing (lower = steadier, more lag)
    cursor_beta: float = 8.0
    absolute_deadzone_px: float = 1.5
    pinch_debounce_frames: int = 2
    release_min_s: float = 0.06              # a pinch release must last this long (noise spikes)
    release_rise: float = 0.15          # pinch released when the fingers open this much from their closest
    press_drop: float = 0.12            # within a multi pinch: closing this much again is the next press
    click_lookback_s: float = 0.3       # a click lands where the cursor was this long before the press
    precision_min_gain: float = 0.8         # slow hand: the cursor moves this share of the finger (1 = off)
    precision_slow: float = 0.3             # ... at or below this speed (screen widths per second)
    precision_fast: float = 1.2             # full speed from this hand speed up
    precision_realign: float = 0.5          # moving fast: close this share of the movement of the gap
    precision_max_gap: float = 24.0         # px: the cursor never lags the finger by more than this
    precision_catch_up: float = 0.3         # a bigger gap left by a click closes by this share of each movement
    distance_ref_palm: float = 0.17         # apparent palm length (image widths) the box is made for (0 = off)
    distance_min_scale: float = 0.35        # far away the box shrinks to at most this share
    too_close_palm: float = 0.5             # hand looks this big or bigger: too close, control pauses (0 = off)
    too_close_window_s: float = 0.3         # ... judged by the median over this time
    too_close_hold_s: float = 0.5           # ... and only once it lasts this long
    approach_drop: float = 0.12             # cursor holds while the pinch ratio falls this much (0 = off)
    approach_window_s: float = 0.4          # ... from its maximum within this time
    approach_fast_drop: float = 0.15        # ... or falls this much (0 = off)
    approach_fast_s: float = 0.1            # ... within this time, from any height
    exit_drop: float = 0.1                  # hand dropped this much (frame heights) before leaving:
    exit_window_s: float = 0.6              # ... within this time: cursor goes back to before the drop
    tip_learn_min_ratio: float = 0.45   # fingertip offset is learned only with thumb and index this far apart
    tip_reopen_s: float = 0.3           # ... and not for this long after a pinch (the fingers reopen)
    tip_relearn_ratio: float = 0.7      # ... unless they are already this far apart
    activate_hold_s: float = 0.7
    activate_max_speed: float = 0.15    # palm speed, frame widths per second
    lower_hand: str = "pause"               # pause: lowering pauses, raising resumes | off: turns off
    deactivate_after_s: float = 1.5
    pause_grace_s: float = 0.6          # pause mode: no raised hand this long before pausing
    lowered_y: float = 0.92             # a palm below this image height counts as lowered
    gain_min: float = 1.2               # screen widths per frame width of hand motion, slow
    gain_max: float = 3.5               # ... fast
    accel_speed: float = 0.8            # palm speed at which gain_max is reached
    deadzone: float = 0.002             # ignore palm motion below this (frame widths)
    click_freeze_s: float = 0.25
    quick_close_s: float = 0.6
    pinch_open_ratio: float = 0.6       # "fingers apart" for the quick close check
    grab_mode: str = "move"             # move: pinch and move to drag | hold: hold hold_to_grab_s
    drag_start_distance: float = 0.025 # move: palm or fingertip travel after the rest that starts a drag
    drag_hold_s: float = 0.2                # move mode: the pinch rests this long before a drag can start
    drag_still_travel: float = 0.02         # ... resting = palm within this distance (frame widths)
    hold_to_grab_s: float = 1.0
    double_click_s: float = 1.0
    double_click_max_move_px: float = 40.0
    emergency_hotkey: str = "ctrl+alt+cmd"
    secondary_click: str = "triple_pinch"   # triple_pinch | three_finger | off
    snap: bool = False                      # magnetic snapping onto clickable targets (macOS, live)
    snap_radius: float = 28.0               # points: snap when this close to a target
    snap_release: float = 44.0              # points: stay snapped until this far away
    snap_max_size: tuple = (240.0, 120.0)   # snap an axis only if the target is smaller than this
    snap_crowd: int = 2                     # this many separate targets in reach: highlight only (0 = off)
    glow: bool = True                       # macOS on screen glow at the cursor (replaces the window)


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    control: ControlConfig = field(default_factory=ControlConfig)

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
        elif isinstance(current, tuple):
            value = tuple(float(v) for v in value)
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
