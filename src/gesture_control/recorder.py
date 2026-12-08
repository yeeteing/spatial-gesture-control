"""Landmark recording and replay.

Records only hand landmark coordinates (numbers), never images, so sessions can be
kept for threshold tuning and regression tests without storing camera footage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Tuple

from .hand import RawHand


class LandmarkRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.frames = 0

    def write(self, t: float, hands: List[RawHand], frame_size: Tuple[int, int]) -> None:
        rec = {"t": round(t, 4), "size": list(frame_size), "hands": [h.to_dict() for h in hands]}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.frames += 1

    def close(self) -> None:
        self._fh.close()


def read_recording(path: Path) -> Iterator[Tuple[float, Tuple[int, int], List[RawHand]]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            size = tuple(rec.get("size", (1280, 720)))
            yield float(rec["t"]), size, [RawHand.from_dict(h, size) for h in rec["hands"]]
