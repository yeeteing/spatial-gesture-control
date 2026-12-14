"""Static hand pose classification with hysteresis and temporal stabilization.

Phase 1 only *recognizes* poses. Nothing here triggers system actions.
"""
from __future__ import annotations

from collections import Counter, deque
from enum import Enum
from typing import Deque, Tuple

from .config import PoseConfig
from .features import CURLED, EXTENDED, HandFeatures


class Pose(str, Enum):
    NONE = "none"            # hand visible, no known pose
    POINT = "point"          # index extended, others folded  -> cursor control (Phase 2)
    PINCH = "pinch"          # thumb + index touching         -> click / grab (Phase 2)
    PINCH_TWO = "pinch_two"  # thumb + index + middle         -> secondary click (Phase 2)
    OPEN_PALM = "open_palm"  # four fingers extended          -> swipes (Phase 3/4)
    FIST = "fist"

    @property
    def label(self) -> str:
        return {
            "none": "-", "point": "POINT", "pinch": "PINCH", "pinch_two": "PINCH x2 (secondary)",
            "open_palm": "OPEN PALM", "fist": "FIST",
        }[self.value]


class PinchLatch:
    """Hysteresis latch: closes below on_ratio, opens above off_ratio."""

    def __init__(self, on_ratio: float, off_ratio: float):
        self.on_ratio, self.off_ratio = on_ratio, off_ratio
        self.closed = False

    def update(self, ratio: float) -> bool:
        if self.closed and ratio > self.off_ratio:
            self.closed = False
        elif not self.closed and ratio < self.on_ratio:
            self.closed = True
        return self.closed

    def reset(self) -> None:
        self.closed = False


def classify(features: HandFeatures, index_pinched: bool, middle_pinched: bool,
             cfg: PoseConfig) -> Pose:
    """Map features of one frame to a pose. Priority order resolves conflicts.

    Conflict rules (each found in testing):
    * A pinch needs the index finger reached out from the palm; in a fist the curled
      index tip also touches the thumb, but its reach is far shorter.
    * PINCH_TWO also needs the index and middle tips together; otherwise a normal pinch
      with the middle finger curled against the thumb would qualify.
    """
    reached = features.index_reach >= cfg.pinch_min_index_reach
    if reached and index_pinched and middle_pinched and features.index_middle_gap <= cfg.pinch_two_max_gap:
        return Pose.PINCH_TWO
    if reached and index_pinched:
        return Pose.PINCH
    f = features.fingers
    four = ("index", "middle", "ring", "pinky")
    # Pointing: the index out, the middle folded, and ring and pinky not both out. Live test
    # 8 (phase2h): a relaxed point holds ring and pinky only half curled (PIP about 57 to
    # 60 degrees, short of "curled"), and a hand turned sideways reads the ring finger as
    # out; demanding a curled ring or pinky lost 26% of the pointing frames.
    if f["index"] == EXTENDED and f["middle"] != EXTENDED \
            and not (f["ring"] == EXTENDED and f["pinky"] == EXTENDED):
        return Pose.POINT
    if all(f[x] == EXTENDED for x in four):
        return Pose.OPEN_PALM
    if all(f[x] == CURLED for x in four):
        return Pose.FIST
    return Pose.NONE


class PoseStabilizer:
    """Reports a pose only after it has persisted for `stable_frames` frames.

    Confidence = share of the recent window that agrees with the reported pose,
    times the detector's handedness score (a proxy for tracking quality).
    """

    def __init__(self, stable_frames: int, window: int):
        self.stable_frames = max(1, stable_frames)
        self.history: Deque[Pose] = deque(maxlen=max(window, self.stable_frames))
        self.current = Pose.NONE

    def update(self, raw: Pose, quality: float = 1.0) -> Tuple[Pose, float]:
        self.history.append(raw)
        recent = list(self.history)[-self.stable_frames:]
        if len(recent) == self.stable_frames and all(p == raw for p in recent):
            self.current = raw
        agree = Counter(self.history)[self.current] / len(self.history)
        return self.current, float(agree * quality)

    def reset(self) -> None:
        self.history.clear()
        self.current = Pose.NONE
