"""Frame sources. Kept behind one small interface so external cameras, network
streams or multiple cameras can be added later without touching the pipeline."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

Frame = Tuple[bool, Optional[np.ndarray], float]

CAMERA_PERMISSION_HELP = """
Could not read from the camera.
On macOS the app that launches Python (Terminal, iTerm, VS Code, ...) needs camera access:
  System Settings > Privacy & Security > Camera > enable your terminal app.
macOS asks the first time; if you clicked "Don't Allow", enable it there, then
quit and reopen the terminal app. Also close other apps using the camera (FaceTime, Zoom).
Try another index with --camera 1 if you use an external camera.
"""


def probe_cameras(max_index: int = 5, snapshot_dir: Optional[Path] = None) -> list:
    """Open camera indices 0..max_index-1 and report which deliver frames.

    macOS may list a nearby iPhone (Continuity Camera) next to the built in camera,
    and its index can change, so this helps pick the right one. If snapshot_dir is
    given, one still frame per camera is saved there (locally) to identify them.
    """
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = False, None
        for _ in range(30):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        info = {"index": i, "ok": bool(ok), "resolution": None, "snapshot": None}
        if ok:
            info["resolution"] = (frame.shape[1], frame.shape[0])
            if snapshot_dir is not None:
                Path(snapshot_dir).mkdir(parents=True, exist_ok=True)
                path = Path(snapshot_dir) / f"camera_{i}.jpg"
                cv2.imwrite(str(path), cv2.resize(frame, (480, int(480 * frame.shape[0] / frame.shape[1]))))
                info["snapshot"] = str(path)
        cap.release()
        found.append(info)
    return found


class FrameSource:
    name = "source"
    simulated_time = False

    def read(self) -> Frame:
        raise NotImplementedError

    def close(self) -> None:
        pass


class CameraSource(FrameSource):
    def __init__(self, index: int, width: int, height: int, fps: int, mirror: bool = True):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.mirror = mirror
        self.name = f"camera {index}"
        if not self.cap.isOpened():
            raise RuntimeError(CAMERA_PERMISSION_HELP)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # The first frames after opening can be empty while the camera warms up.
        ok = False
        for _ in range(30):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if not ok:
            self.cap.release()
            raise RuntimeError(CAMERA_PERMISSION_HELP)
        h, w = frame.shape[:2]
        self.resolution = (w, h)

    def read(self) -> Frame:
        ok, frame = self.cap.read()
        t = time.monotonic()
        if not ok or frame is None:
            return False, None, t
        return True, (cv2.flip(frame, 1) if self.mirror else frame), t

    def close(self) -> None:
        self.cap.release()


class VideoFileSource(FrameSource):
    """Plays a video file with simulated timestamps (for repeatable tests)."""
    simulated_time = True

    def __init__(self, path: Path, mirror: bool = False, loop: int = 1):
        self.path, self.mirror, self.loop = Path(path), mirror, loop
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.name = f"video {self.path.name}"
        self._n = 0

    def read(self) -> Frame:
        ok, frame = self.cap.read()
        if not ok and self.loop > 1:
            self.loop -= 1
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        t = self._n / self.fps
        self._n += 1
        if not ok or frame is None:
            return False, None, t
        return True, (cv2.flip(frame, 1) if self.mirror else frame), t

    def close(self) -> None:
        self.cap.release()


class ImageSource(FrameSource):
    """Repeats a still image, useful for checking the pipeline without a camera."""
    simulated_time = True

    def __init__(self, path: Path, frames: int = 1, fps: float = 30.0, mirror: bool = False):
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"cannot read image {path}")
        self.img = cv2.flip(img, 1) if mirror else img
        self.frames, self.fps, self._n = frames, fps, 0
        self.name = f"image {Path(path).name}"

    def read(self) -> Frame:
        if self._n >= self.frames:
            return False, None, self._n / self.fps
        t = self._n / self.fps
        self._n += 1
        return True, self.img.copy(), t
