"""Hand data types and landmark indices (MediaPipe 21 point hand model)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS: Dict[str, Tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")

# Skeleton for drawing: (from, to) pairs.
CONNECTIONS = (
    [(WRIST, THUMB_CMC), (WRIST, INDEX_MCP), (WRIST, PINKY_MCP),
     (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP)]
    + [(f[i], f[i + 1]) for f in FINGERS.values() for i in range(3)]
)

PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)


@dataclass
class RawHand:
    """One hand as reported by the detector for one frame.

    landmarks: (21, 3) normalized image coordinates. x, y in [0, 1] of the
               (mirrored) frame, z is relative depth (smaller = closer to camera).
    world:     (21, 3) metric 3D coordinates in meters, origin near the hand center.
    handedness: "Left" or "Right" (from the user's point of view when mirrored).
    """

    landmarks: np.ndarray
    world: np.ndarray
    handedness: str
    handedness_score: float
    image_size: Tuple[int, int] = (1, 1)   # (width, height) of the analysed frame

    def to_dict(self) -> dict:
        return {
            "handedness": self.handedness,
            "score": round(float(self.handedness_score), 4),
            "lm": np.round(self.landmarks, 5).tolist(),
            "world": np.round(self.world, 5).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict, image_size: Tuple[int, int] = (1, 1)) -> "RawHand":
        return cls(
            landmarks=np.asarray(d["lm"], dtype=float),
            world=np.asarray(d["world"], dtype=float),
            handedness=d["handedness"],
            handedness_score=float(d["score"]),
            image_size=tuple(image_size),
        )
