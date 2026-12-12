"""Landmark recording and replay.

Records only hand landmark coordinates (numbers), never images, so sessions can be
kept for threshold tuning and regression tests without storing camera footage.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import IO, Iterator, List, Tuple

from .hand import RawHand


def open_text(path: Path, mode: str = "r") -> IO[str]:
    """Open a recording for text reading or writing; gzip compressed when it ends in .gz."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


class LandmarkRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open_text(self.path, "w")
        self.frames = 0

    def write(self, t: float, hands: List[RawHand], frame_size: Tuple[int, int]) -> None:
        rec = {"t": round(t, 4), "size": list(frame_size), "hands": [h.to_dict() for h in hands]}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.frames += 1

    def close(self) -> None:
        self._fh.close()


def read_recording(path: Path) -> Iterator[Tuple[float, Tuple[int, int], List[RawHand]]]:
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            size = tuple(rec.get("size", (1280, 720)))
            yield float(rec["t"]), size, [RawHand.from_dict(h, size) for h in rec["hands"]]
