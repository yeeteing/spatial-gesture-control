"""Phase 2 controller logic with scripted hands (no camera, no mouse)."""
from types import SimpleNamespace

import numpy as np

from gesture_control.config import AppConfig
from gesture_control.controller import Controller, State
from gesture_control.poses import Pose

DT = 1 / 24


def hand(pose, x=0.5, y=0.5, pinch=1.0, speed=0.0, facing="palm", tid=1):
    return SimpleNamespace(track_id=tid, pose=pose, palm=np.array([x, y]), speed=speed,
                           features=SimpleNamespace(pinch_index=pinch, facing=facing),
                           raw=SimpleNamespace(image_size=(1280, 720)))


class Script:
    def __init__(self):
        self.c = Controller(AppConfig())
        self.t = 0.0
        self.actions = []

    def run(self, seconds, make):
        n = int(round(seconds / DT))
        for i in range(n):
            h = make(i, n)
            acts = self.c.update([h] if h is not None else [], self.t)
            self.actions += acts
            self.t += DT
        return self

    def kinds(self, skip_moves=True):
        return [a.kind for a in self.actions if not (skip_moves and a.kind in ("move", "drag"))]

    def activate(self):
        self.run(1.0, lambda i, n: hand(Pose.OPEN_PALM))
        assert self.c.state == State.ACTIVE
        self.actions.clear()
        return self

    def pinch(self, hold_s, then=Pose.POINT, x0=0.5, x1=0.5):
        # fingers apart, then a quick close, held, then released
        self.run(0.2, lambda i, n: hand(Pose.POINT, x=x0, pinch=0.8))
        self.run(hold_s, lambda i, n: hand(Pose.PINCH, x=x0 + (x1 - x0) * i / max(n - 1, 1), pinch=0.15))
        self.run(0.2, lambda i, n: hand(then, x=x1, pinch=0.8))
        return self


def test_activation_needs_a_still_open_palm():
    s = Script().run(0.5, lambda i, n: hand(Pose.OPEN_PALM))
    assert s.c.state == State.INACTIVE                       # not long enough
    s = Script().run(2.0, lambda i, n: hand(Pose.OPEN_PALM, speed=0.5))
    assert s.c.state == State.INACTIVE                       # moving
    s = Script().run(2.0, lambda i, n: hand(Pose.OPEN_PALM, facing="back"))
    assert s.c.state == State.INACTIVE                       # back of the hand
    s = Script().run(2.0, lambda i, n: hand(Pose.POINT))
    assert s.c.state == State.INACTIVE and s.kinds() == []   # pointing does nothing while inactive
    s = Script().run(1.0, lambda i, n: hand(Pose.OPEN_PALM))
    assert s.c.state == State.ACTIVE and s.kinds() == ["activate"]


def test_pointing_moves_cursor_relative():
    s = Script().activate()
    start = s.c.cursor
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=0.4 + 0.1 * i / (n - 1), speed=0.1))
    assert s.c.cursor[0] > start[0] + 100                    # moved right
    assert abs(s.c.cursor[1] - start[1]) < 1
    assert s.kinds() == []                                   # no clicks


def test_no_jump_when_pointing_starts_elsewhere():
    s = Script().activate()
    start = s.c.cursor
    s.run(0.3, lambda i, n: hand(Pose.POINT, x=0.9, y=0.1))  # first frame only anchors
    assert np.allclose(s.c.cursor, start)


def test_tiny_jitter_does_not_move():
    s = Script().activate()
    rng = np.random.default_rng(0)
    start = s.c.cursor
    s.run(2.0, lambda i, n: hand(Pose.POINT, x=0.5 + rng.normal(0, 0.0004), y=0.5 + rng.normal(0, 0.0004)))
    assert np.hypot(s.c.cursor[0] - start[0], s.c.cursor[1] - start[1]) < 5


def test_pinch_click_and_double_click():
    s = Script().activate().pinch(0.25)
    assert s.kinds() == ["click"] and s.actions[-1].count == 1
    s.pinch(0.25)
    clicks = [a for a in s.actions if a.kind == "click"]
    assert [a.count for a in clicks] == [1, 2]
    s.run(1.0, lambda i, n: hand(Pose.POINT, pinch=0.8))      # pause, then a new single click
    s.pinch(0.25)
    assert [a.count for a in s.actions if a.kind == "click"] == [1, 2, 1]


def test_hold_pinch_grabs_drags_and_drops():
    s = Script().activate().pinch(1.6, x0=0.5, x1=0.6)
    k = [a.kind for a in s.actions]
    assert "click" not in k
    assert k.index("down") < k.index("drag") < k.index("up")
    assert "move" not in k[k.index("down"):k.index("up")]


def test_cursor_freezes_at_pinch_start():
    s = Script().activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    before = s.c.cursor
    s.run(0.2, lambda i, n: hand(Pose.PINCH, x=0.5 + 0.02 * i, pinch=0.15))  # fingers wobble while closing
    assert np.allclose(s.c.cursor, before)


def test_slow_drift_into_pinch_never_clicks():
    """A relaxed hand whose thumb drifts onto the index tip (seen in calibration)."""
    s = Script().activate()
    s.run(1.5, lambda i, n: hand(Pose.NONE, pinch=0.40 - 0.1 * i / n))   # never wide open
    s.run(1.5, lambda i, n: hand(Pose.PINCH, pinch=0.2))
    s.run(0.3, lambda i, n: hand(Pose.NONE, pinch=0.4))
    assert s.kinds() == []


def test_three_finger_pinch_is_right_click_only():
    s = Script()
    s.c.cfg.control.secondary_click = "three_finger"
    s.activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.08, lambda i, n: hand(Pose.PINCH, pinch=0.2))        # index touches first
    s.run(0.5, lambda i, n: hand(Pose.PINCH_TWO, pinch=0.2))     # middle joins
    s.run(0.3, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.kinds() == ["right_click"]


def test_lowering_hands_deactivates_and_releases_grab():
    s = Script().activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(1.2, lambda i, n: hand(Pose.PINCH, pinch=0.15))       # grabbed
    assert "down" in s.kinds()
    s.run(0.5, lambda i, n: None)                                 # hands gone
    assert s.c.state == State.DEACTIVATING and s.kinds()[-1] == "up"
    s.run(0.5, lambda i, n: hand(Pose.POINT, y=0.5))              # back up: still active
    assert s.c.state == State.ACTIVE
    s.run(2.0, lambda i, n: hand(Pose.OPEN_PALM, y=0.97))         # lowered below the frame edge
    assert s.c.state == State.INACTIVE and s.kinds()[-1] == "deactivate"


def test_emergency_stop_ignores_hands_until_resumed():
    s = Script().activate()
    s.actions += s.c.emergency_stop()
    s.run(2.0, lambda i, n: hand(Pose.OPEN_PALM))
    s.pinch(0.25)
    assert s.c.state == State.STOPPED and s.kinds() == ["stop"]
    s.actions += s.c.resume()
    assert s.c.state == State.INACTIVE
    s.run(1.0, lambda i, n: hand(Pose.OPEN_PALM))
    assert s.c.state == State.ACTIVE


def test_grab_progress_shows_while_holding_a_pinch():
    s = Script().activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.5, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert 0.4 < s.c.progress(s.t) < 0.6 and "release now" in s.c.phase_hint(s.t)
    s.run(0.6, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert s.c.grab_progress(s.t) == 0.0 and "grabbing" in s.c.phase_hint(s.t)


def test_three_finger_pinch_off_by_default_counts_as_click():
    """Second live test: a double pinch with the middle finger curled near the thumb was read
    as a three finger pinch and sent a secondary click."""
    s = Script().activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.25, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.25, lambda i, n: hand(Pose.PINCH_TWO, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert [(a.kind, a.count) for a in s.actions if a.kind != "move"] == [("click", 1), ("click", 2)]


def test_double_pinch_with_small_opening_still_double_clicks():
    s = Script().activate().pinch(0.25)
    s.run(0.15, lambda i, n: hand(Pose.POINT, pinch=0.5))       # fingers open only a little
    s.run(0.25, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert [a.count for a in s.actions if a.kind == "click"] == [1, 2]
