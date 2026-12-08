"""MediaPipe hand landmark detector (runs fully on device; no frames leave the machine)."""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

from .config import TrackerConfig
from .hand import RawHand

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


class ModelMissingError(FileNotFoundError):
    pass


@contextlib.contextmanager
def quiet_native_stderr(enabled: bool = True):
    """Hide log lines the native MediaPipe/LiteRT libraries print straight to stderr
    while the model loads (harmless "engine already exists" error, INFO lines)."""
    if not enabled:
        yield
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


class MediaPipeHandDetector:
    """Wraps mediapipe.tasks HandLandmarker.

    video=True uses VIDEO running mode (tracking between frames, needs increasing
    timestamps). video=False uses IMAGE mode (each frame independent).
    Frames wider than cfg.input_width are downscaled first: the model works at
    about 200 px internally, so this saves time without losing accuracy.
    """

    def __init__(self, cfg: TrackerConfig, model_path: Path, video: bool = True, quiet: bool = True):
        if not Path(model_path).exists():
            raise ModelMissingError(
                f"Hand model not found at {model_path}.\n"
                f"Run scripts/setup_mac.sh, or download it manually:\n  curl -L -o {model_path} {MODEL_URL}")
        with quiet_native_stderr(quiet):  # the native library logs while loading
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

        self._mp = mp
        self._video = video
        self._quiet = quiet
        self.input_width = int(cfg.input_width)
        self._last_ts = -1
        self._first = True

        def build(delegate_name: str):
            kwargs = {"model_asset_path": str(model_path)}
            if delegate_name == "gpu":
                kwargs["delegate"] = mp_python.BaseOptions.Delegate.GPU
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(**kwargs),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_hands=cfg.max_hands,
                min_hand_detection_confidence=cfg.min_detection_confidence,
                min_hand_presence_confidence=cfg.min_presence_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
            with quiet_native_stderr(quiet):
                return vision.HandLandmarker.create_from_options(options)

        wanted = str(cfg.delegate).lower()
        self.delegate = "cpu"
        if wanted == "gpu":
            try:
                self._landmarker = build("gpu")
                self.delegate = "gpu"
            except Exception as e:  # noqa: BLE001
                print(f"[detector] GPU delegate unavailable ({str(e).splitlines()[0][:120]}); using CPU",
                      file=sys.stderr)
                self._landmarker = build("cpu")
        else:
            self._landmarker = build("cpu")

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[RawHand]:
        if self.input_width and frame_bgr.shape[1] > self.input_width:
            h = int(round(frame_bgr.shape[0] * self.input_width / frame_bgr.shape[1]))
            frame_bgr = cv2.resize(frame_bgr, (self.input_width, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with quiet_native_stderr(self._quiet and self._first):  # first call prints a warning
            if self._video:
                ts = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
                self._last_ts = ts
                res = self._landmarker.detect_for_video(image, ts)
            else:
                res = self._landmarker.detect(image)
        self._first = False
        hands: List[RawHand] = []
        for lms, wlms, handed in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            hands.append(RawHand(
                landmarks=np.array([[p.x, p.y, p.z] for p in lms], dtype=float),
                world=np.array([[p.x, p.y, p.z] for p in wlms], dtype=float),
                handedness=handed[0].category_name,
                handedness_score=float(handed[0].score),
                image_size=(frame_bgr.shape[1], frame_bgr.shape[0]),
            ))
        return hands

    def close(self) -> None:
        with quiet_native_stderr(self._quiet):
            self._landmarker.close()
