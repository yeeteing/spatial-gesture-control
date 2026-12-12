import json

import numpy as np
import pytest

from gesture_control.config import AppConfig, load_config
from gesture_control.filters import OneEuroFilter
from gesture_control.poses import Pose
from gesture_control.recorder import LandmarkRecorder, read_recording
from gesture_control.tracking import HandTracker
from synth import OPEN, POINT, make_hand

FPS = 30.0


def test_one_euro_reduces_jitter_when_still():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=1.0, beta=4.0)
    raw = 0.5 + rng.normal(0, 0.003, 300)
    out = np.array([f(x, i / FPS) for i, x in enumerate(raw)])
    assert np.std(out[30:]) < np.std(raw[30:]) / 3


def test_one_euro_follows_fast_motion_with_small_lag():
    f = OneEuroFilter(min_cutoff=1.0, beta=4.0)
    t = np.arange(60) / FPS
    raw = 0.2 + 0.8 * t  # 0.8 frame widths per second
    out = np.array([f(x, ti) for x, ti in zip(raw, t)])
    lag = raw[-1] - out[-1]
    assert lag < 0.02  # under 2% of the frame width


def test_one_euro_ignores_non_increasing_time():
    f = OneEuroFilter()
    f(1.0, 1.0)
    assert f(5.0, 1.0) == pytest.approx(1.0)


def test_tracker_keeps_identity_and_measures_velocity():
    cfg = AppConfig()
    tr = HandTracker(cfg)
    ids = set()
    for i in range(30):
        t = i / FPS
        left = make_hand(OPEN, handedness="Left", offset=(-0.25 + 0.01 * i, 0))
        right = make_hand(POINT, handedness="Right", offset=(0.25, 0))
        hands = tr.update([right, left] if i % 2 else [left, right], t)
        assert len(hands) == 2
        ids.add(tuple(h.track_id for h in hands))
    assert len(ids) == 1, "track ids must not swap when detection order changes"
    left_h, right_h = hands  # sorted left to right on screen
    assert left_h.pose == Pose.OPEN_PALM and right_h.pose == Pose.POINT
    assert left_h.velocity[0] == pytest.approx(0.3, abs=0.05)  # 0.01 per frame * 30 fps
    assert abs(right_h.velocity[0]) < 0.01


def test_tracker_smooths_handedness_flips():
    tr = HandTracker(AppConfig())
    for i in range(20):
        h = make_hand(OPEN, handedness="Right")
        if i == 10:  # detector glitch: label flips for one frame
            h.handedness = "Left"
        out = tr.update([h], i / FPS)
        assert out[0].handedness == "Right"


def test_tracker_drops_lost_hands_after_grace():
    cfg = AppConfig()
    tr = HandTracker(cfg)
    first = tr.update([make_hand(OPEN)], 0.0)[0].track_id
    tr.update([], 0.1)
    assert tr.update([make_hand(OPEN)], 0.2)[0].track_id == first  # within grace
    tr.update([], 0.3)
    tr.update([], 0.3 + cfg.tracker.lost_grace_s + 0.1)
    assert tr.update([make_hand(OPEN)], 1.0)[0].track_id != first


def test_recording_roundtrip(tmp_path):
    path = tmp_path / "rec.jsonl"
    rec = LandmarkRecorder(path)
    hand = make_hand(POINT)
    rec.write(0.5, [hand], (1280, 720))
    rec.write(0.6, [], (1280, 720))
    rec.close()
    frames = list(read_recording(path))
    assert len(frames) == 2
    t, size, hands = frames[0]
    assert t == 0.5 and size == (1280, 720)
    assert np.allclose(hands[0].landmarks, hand.landmarks, atol=1e-4)
    assert hands[0].image_size == (1280, 720)
    assert "jpg" not in path.read_text() and json.loads(path.read_text().splitlines()[1])["hands"] == []


def test_config_override(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[pose]\npinch_on_ratio = 0.25\nstable_frames = 5\n[camera]\nindex = 1\n")
    cfg = load_config(p)
    assert cfg.pose.pinch_on_ratio == 0.25 and cfg.pose.stable_frames == 5 and cfg.camera.index == 1
    assert cfg.pose.pinch_off_ratio == 0.42  # untouched default


def test_replay_pipeline_end_to_end(tmp_path):
    """Record a synthetic session, then replay it headless through the full app loop."""
    from gesture_control import app
    path = tmp_path / "session.jsonl"
    rec = LandmarkRecorder(path)
    rng = np.random.default_rng(3)
    for i in range(60):
        pose = POINT if i < 30 else OPEN
        rec.write(i / FPS, [make_hand(pose, noise=0.001, rng=rng)], (1280, 720))
    rec.close()
    seen = []
    summary = app.run(AppConfig(), app.replay_steps(path), "test", show_window=False,
                      on_frame=lambda hands, t: seen.append(hands[0].pose if hands else None),
                      save_last=tmp_path / "last.png")
    assert summary.frames == 60
    assert seen[10] == Pose.POINT and seen[-1] == Pose.OPEN_PALM
    assert (tmp_path / "last.png").exists()


def test_analyze_recording(tmp_path):
    from gesture_control.analyze import analyze
    path = tmp_path / "a.jsonl"
    rec = LandmarkRecorder(path)
    for i in range(40):
        rec.write(i / FPS, [make_hand(POINT if i < 20 else OPEN)], (1280, 720))
    rec.close()
    text = analyze(path, AppConfig())
    assert "point=" in text and "open_palm=" in text and "timeline" in text


def test_compressed_recording_roundtrip(tmp_path):
    """Recordings are kept gzip compressed in the repo (decision 2026-12-12)."""
    import gzip
    path = tmp_path / "rec.jsonl.gz"
    rec = LandmarkRecorder(path)
    hand = make_hand(POINT)
    rec.write(0.5, [hand], (1280, 720))
    rec.close()
    assert gzip.open(path).read().startswith(b'{"t":0.5')
    frames = list(read_recording(path))
    assert len(frames) == 1 and np.allclose(frames[0][2][0].landmarks, hand.landmarks, atol=1e-4)
