"""Synthetic hand generator for deterministic tests (no camera, no model)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from gesture_control.hand import RawHand

IMAGE_SIZE = (1280, 720)
PIXELS_PER_METER = 3000.0

# Right hand, palm facing the camera, fingers up, mirrored view.
# Axes: x right, y down, z away from the camera (meters).
_MCP = {"index": (-0.022, -0.085), "middle": (0.0, -0.088), "ring": (0.019, -0.083), "pinky": (0.035, -0.074)}
_SEG = {"index": (0.040, 0.024, 0.020), "middle": (0.044, 0.028, 0.021),
        "ring": (0.041, 0.026, 0.020), "pinky": (0.032, 0.019, 0.018)}
_BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def _finger(mcp: np.ndarray, segs: Sequence[float], angles: Sequence[float]) -> list:
    """Chain of joints; each angle (deg) curls the finger towards the palm side (-z)."""
    pts, p, a = [], mcp.copy(), 0.0
    for seg, ang in zip(segs, angles):
        a += np.radians(ang)
        p = p + seg * np.array([0.0, -np.cos(a), -np.sin(a)])
        pts.append(p.copy())
    return pts


def make_hand(curl: Optional[Dict[str, float]] = None, *, pinch: Optional[str] = None,
              handedness: str = "Right", facing: str = "palm", offset=(0.0, 0.0),
              score: float = 0.98, noise: float = 0.0, rng=None, scale: float = 1.0,
              joints: Optional[Dict[str, Sequence[float]]] = None) -> RawHand:
    """Build a RawHand.

    curl: finger -> fraction 0 (straight) .. 1 (fully curled). Default all straight.
    pinch: None, "index" (thumb meets index tip) or "two" (thumb meets index and middle).
    facing: "palm" or "back" towards the camera.
    offset: shift in normalized image coordinates.
    joints: optional finger -> (mcp, pip, dip) bend angles in degrees, overriding curl.
    """
    curl = {"index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "thumb": 0.0, **(curl or {})}
    w = np.zeros((21, 3))
    for name, base in _BASE.items():
        mcp = np.array([*_MCP[name], 0.0])
        c = curl[name]
        w[base] = mcp
        angles = (joints or {}).get(name, (75 * c, 100 * c, 70 * c))
        w[base + 1:base + 4] = _finger(mcp, _SEG[name], angles)

    if pinch in ("index", "two"):
        # Index (and middle) bend forward; the thumb tip meets the fingertip(s).
        w[6:9] = _finger(w[5], _SEG["index"], (45, 55, 25))
        if pinch == "two":
            mid = w[9].copy()
            mid[0] = w[5][0] + 0.012  # middle tucks next to the index
            w[10:13] = _finger(mid, _SEG["middle"], (45, 55, 25))
            target = (w[8] + w[12]) / 2
        else:
            target = w[8]
        cmc = np.array([-0.028, -0.022, -0.005])
        mcpt = np.array([-0.045, -0.045, -0.015])
        w[1], w[2] = cmc, mcpt
        w[4] = target + np.array([-0.004, 0.003, 0.0])
        w[3] = (mcpt + w[4]) / 2 + np.array([-0.008, 0.0, -0.004])
    else:
        c = curl["thumb"]
        cmc = np.array([-0.028, -0.022, -0.005])
        mcpt = np.array([-0.045, -0.042, -0.012])
        d1 = np.array([-0.35, -0.94, 0.0])
        d2 = d1 * np.cos(np.radians(60 * c)) + np.array([0.9, 0, -0.4]) * np.sin(np.radians(60 * c))
        ip = mcpt + 0.032 * d1 / np.linalg.norm(d1)
        d3 = d2 * np.cos(np.radians(50 * c)) + np.array([0.9, 0.3, -0.3]) * np.sin(np.radians(50 * c))
        tip = ip + 0.028 * d3 / np.linalg.norm(d3)
        w[1], w[2], w[3], w[4] = cmc, mcpt, ip, tip

    w *= scale
    if facing == "back":            # rotate 180 degrees about the vertical axis
        w[:, 0] *= -1
        w[:, 2] *= -1
    if handedness == "Left":        # a left hand is the mirror image of a right hand
        w[:, 0] *= -1
    if noise and rng is not None:
        w = w + rng.normal(0, noise, w.shape)

    world = w - w[[0, 5, 9, 13, 17]].mean(axis=0)
    px = IMAGE_SIZE[0] / 2 + w[:, 0] * PIXELS_PER_METER + offset[0] * IMAGE_SIZE[0]
    py = IMAGE_SIZE[1] * 0.75 + w[:, 1] * PIXELS_PER_METER + offset[1] * IMAGE_SIZE[1]
    lm = np.stack([px / IMAGE_SIZE[0], py / IMAGE_SIZE[1], w[:, 2]], axis=1)
    return RawHand(landmarks=lm, world=world, handedness=handedness, handedness_score=score,
                   image_size=IMAGE_SIZE)


OPEN = {}
FIST = {"index": 1, "middle": 1, "ring": 1, "pinky": 1, "thumb": 1}
POINT = {"middle": 1, "ring": 1, "pinky": 1, "thumb": 1}
