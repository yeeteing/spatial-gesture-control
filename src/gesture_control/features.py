"""Geometric hand features computed from 3D world landmarks.

Everything here is scale invariant (angles, or distances divided by palm size),
so the same thresholds work near and far from the camera.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .config import PoseConfig
from .hand import (FINGER_ORDER, FINGERS, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP,
                   PALM_POINTS, PINKY_MCP, THUMB_TIP, WRIST, RawHand)

EXTENDED, PARTIAL, CURLED = "extended", "partial", "curled"


def bend_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Bend at joint b in degrees: 0 when a, b, c are collinear (straight)."""
    v1, v2 = b - a, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def finger_bend(world: np.ndarray, finger: str) -> float:
    """Total bend of a finger in degrees (sum over its joints)."""
    j = FINGERS[finger]
    if finger == "thumb":
        # CMC -> MCP -> IP -> TIP: bends at MCP and IP.
        return bend_deg(world[j[0]], world[j[1]], world[j[2]]) + bend_deg(world[j[1]], world[j[2]], world[j[3]])
    # WRIST -> MCP -> PIP -> DIP -> TIP: bends at MCP, PIP and DIP.
    return (bend_deg(world[WRIST], world[j[0]], world[j[1]])
            + bend_deg(world[j[0]], world[j[1]], world[j[2]])
            + bend_deg(world[j[1]], world[j[2]], world[j[3]]))


def pip_bend(world: np.ndarray, finger: str) -> float:
    """Bend at the middle joint (PIP) of a finger, the most reliable curl signal.

    Measured on real images: straight fingers 2 to 36 degrees, curled fingers 72 to 107.
    The knuckle (MCP) bends 30 to 40 degrees on a relaxed open hand and the fingertip
    joint (DIP) estimate is noisy, so neither is used to decide extended versus curled.
    """
    j = FINGERS[finger]
    return bend_deg(world[j[0]], world[j[1]], world[j[2]])


def palm_size(world: np.ndarray) -> float:
    return float(max(np.linalg.norm(world[MIDDLE_MCP] - world[WRIST]), 1e-6))


def tip_distance_ratio(world: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(world[a] - world[b]) / palm_size(world))


PALM_SEGMENTS = ((WRIST, MIDDLE_MCP), (WRIST, INDEX_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP))


def image_distance_ratio(landmarks: np.ndarray, image_size, a: int, b: int,
                         world: np.ndarray = None) -> float:
    """Same ratio measured in the 2D image (aspect corrected).

    With `world`, the image scale (pixels per meter) comes from the palm segment that is
    least foreshortened, so the ratio stays right when the hand points at the camera.
    Dividing by the 2D wrist to knuckle length alone (the old way) inflated the ratio
    about threefold at that angle and lost every pinch (hand angle test, 2026-12-12).
    """
    p = landmarks[:, :2] * np.asarray(image_size, dtype=float)
    d = float(np.linalg.norm(p[a] - p[b]))
    if world is None:
        return d / max(float(np.linalg.norm(p[MIDDLE_MCP] - p[WRIST])), 1e-6)
    scale = max(float(np.linalg.norm(p[i] - p[j])) / max(float(np.linalg.norm(world[i] - world[j])), 1e-6)
                for i, j in PALM_SEGMENTS)
    return d / max(scale * palm_size(world), 1e-6)


def apparent_palm_length(landmarks: np.ndarray, world: np.ndarray, image_size) -> float:
    """Palm length (wrist to middle knuckle) as it would appear facing the camera, as a share
    of the image width: about 0.17 at a MacBook at arm's length, smaller further away.
    Uses the least foreshortened palm segment, so tilting the hand does not change it."""
    p = landmarks[:, :2] * np.asarray(image_size, dtype=float)
    scale = max(float(np.linalg.norm(p[i] - p[j])) / max(float(np.linalg.norm(world[i] - world[j])), 1e-6)
                for i, j in PALM_SEGMENTS)
    return scale * palm_size(world) / max(float(image_size[0]), 1.0)


def robust_pinch_ratio(hand: RawHand, a: int, b: int) -> float:
    """A real pinch is close both in the 3D estimate and in the image.

    The 3D depth estimate sometimes collapses a folded thumb onto the index tip, and
    the 2D view collapses points that are only aligned in depth; taking the larger
    of the two ratios rejects both kinds of false pinch.
    """
    r3 = tip_distance_ratio(hand.world, a, b)
    if tuple(hand.image_size) == (1, 1):
        return r3
    return max(r3, image_distance_ratio(hand.landmarks, hand.image_size, a, b, hand.world))


def palm_normal(world: np.ndarray, handedness: str) -> np.ndarray:
    """Unit vector out of the palm side of the hand.

    Axes: x right, y down, z away from the camera (frame is mirrored, MediaPipe convention).
    So normal z < 0 means the palm faces the camera.
    """
    n = np.cross(world[INDEX_MCP] - world[WRIST], world[PINKY_MCP] - world[WRIST])
    if handedness == "Right":
        n = -n
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-9 else np.array([0.0, 0.0, -1.0])


def palm_center(landmarks: np.ndarray) -> np.ndarray:
    """Palm center in normalized image coordinates (x, y)."""
    return landmarks[list(PALM_POINTS), :2].mean(axis=0)


def pointing_direction(landmarks: np.ndarray) -> str:
    """Coarse direction the hand points in the image plane (wrist to middle knuckle)."""
    v = landmarks[MIDDLE_MCP, :2] - landmarks[WRIST, :2]
    if abs(v[1]) >= abs(v[0]):
        return "up" if v[1] < 0 else "down"
    return "right" if v[0] > 0 else "left"


@dataclass
class HandFeatures:
    bends: Dict[str, float]
    fingers: Dict[str, str]          # finger -> extended / partial / curled
    pinch_index: float               # thumb tip to index tip / palm size
    pinch_middle: float              # thumb tip to middle tip / palm size
    index_middle_gap: float          # index tip to middle tip / palm size
    index_reach: float               # index tip to wrist / palm size (fist ~0.85, pinch ~1.4)
    normal: np.ndarray
    facing: str                      # "palm", "back" or "side" (towards the camera)
    direction: str                   # up / down / left / right

    @property
    def extended(self) -> set:
        return {f for f, s in self.fingers.items() if s == EXTENDED}


def classify_finger(bend: float, finger: str, cfg: PoseConfig) -> str:
    """bend: total thumb bend for the thumb, PIP bend for the other fingers."""
    if finger == "thumb":
        if bend <= cfg.thumb_extended_max_bend_deg:
            return EXTENDED
        return CURLED if bend >= cfg.thumb_extended_max_bend_deg * 2 else PARTIAL
    if bend <= cfg.finger_extended_max_pip_deg:
        return EXTENDED
    if bend >= cfg.finger_curled_min_pip_deg:
        return CURLED
    return PARTIAL


def compute_features(hand: RawHand, cfg: PoseConfig) -> HandFeatures:
    w = hand.world
    # Thumb: total bend. Other fingers: PIP joint bend (see pip_bend).
    bends = {f: (finger_bend(w, f) if f == "thumb" else pip_bend(w, f)) for f in FINGER_ORDER}
    fingers = {f: classify_finger(bends[f], f, cfg) for f in FINGER_ORDER}
    normal = palm_normal(w, hand.handedness)
    if cfg.invert_palm_facing:  # calibrated: palm and back come out swapped
        normal = -normal
    if normal[2] <= -cfg.palm_facing_threshold:
        facing = "palm"
    elif normal[2] >= cfg.palm_facing_threshold:
        facing = "back"
    else:
        facing = "side"
    return HandFeatures(
        bends=bends,
        fingers=fingers,
        pinch_index=robust_pinch_ratio(hand, THUMB_TIP, INDEX_TIP),
        pinch_middle=robust_pinch_ratio(hand, THUMB_TIP, MIDDLE_TIP),
        index_middle_gap=tip_distance_ratio(w, INDEX_TIP, MIDDLE_TIP),
        index_reach=tip_distance_ratio(w, INDEX_TIP, WRIST),
        normal=normal,
        facing=facing,
        direction=pointing_direction(hand.landmarks),
    )
