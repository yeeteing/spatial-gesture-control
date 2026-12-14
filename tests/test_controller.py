"""Phase 2 controller logic with scripted hands (no camera, no mouse)."""
from types import SimpleNamespace

import numpy as np

from gesture_control.config import AppConfig
from gesture_control.controller import Controller, State
from gesture_control.poses import Pose

DT = 1 / 24


def hand(pose, x=0.5, y=0.5, pinch=1.0, speed=0.0, facing="palm", tid=1, raw=None):
    return SimpleNamespace(track_id=tid, pose=pose, raw_pose=raw or pose, palm=np.array([x, y]), speed=speed,
                           features=SimpleNamespace(pinch_index=pinch, facing=facing, index_reach=1.5),
                           raw=SimpleNamespace(image_size=(1280, 720)))


class Script:
    def __init__(self, **control):
        cfg = AppConfig()
        for k, v in control.items():
            setattr(cfg.control, k, v)
        self.c = Controller(cfg)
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
        self.run(0.6, lambda i, n: hand(Pose.POINT, x=x0, pinch=0.8))   # cursor settles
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
    s = Script(cursor_mode="relative").activate()
    start = s.c.cursor
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=0.4 + 0.1 * i / (n - 1), speed=0.1))
    assert s.c.cursor[0] > start[0] + 100                    # moved right
    assert abs(s.c.cursor[1] - start[1]) < 1
    assert s.kinds() == []                                   # no clicks


def test_no_jump_when_pointing_starts_elsewhere():
    s = Script(cursor_mode="relative").activate()
    start = s.c.cursor
    s.run(0.3, lambda i, n: hand(Pose.POINT, x=0.9, y=0.1))  # first frame only anchors
    assert np.allclose(s.c.cursor, start)


def test_tiny_jitter_does_not_move():
    s = Script(cursor_mode="relative").activate()
    rng = np.random.default_rng(0)
    start = s.c.cursor
    s.run(2.0, lambda i, n: hand(Pose.POINT, x=0.5 + rng.normal(0, 0.0004), y=0.5 + rng.normal(0, 0.0004)))
    assert np.hypot(s.c.cursor[0] - start[0], s.c.cursor[1] - start[1]) < 5


def test_pinch_click_and_double_click():
    s = Script(secondary_click="off").activate().pinch(0.25)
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
    s.run(0.8, lambda i, n: hand(Pose.POINT, pinch=0.8))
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
    s = Script(secondary_click="three_finger").activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.08, lambda i, n: hand(Pose.PINCH, pinch=0.2))        # index touches first
    s.run(0.5, lambda i, n: hand(Pose.PINCH_TWO, pinch=0.2))     # middle joins
    s.run(0.3, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.kinds() == ["right_click"]


def test_lowering_hands_deactivates_and_releases_grab():
    s = Script(grab_mode="hold", lower_hand="off").activate()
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
    s = Script(grab_mode="hold").activate()
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.5, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert 0.4 < s.c.progress(s.t) < 0.6 and "release now" in s.c.phase_hint(s.t)
    s.run(0.6, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert s.c.grab_progress(s.t) == 0.0 and "grabbing" in s.c.phase_hint(s.t)


def test_three_finger_pinch_off_counts_as_click():
    """Second live test: a double pinch with the middle finger curled near the thumb was read
    as a three finger pinch and sent a secondary click."""
    s = Script(secondary_click="off").activate()
    s.run(0.8, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.25, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    s.run(0.25, lambda i, n: hand(Pose.PINCH_TWO, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert [(a.kind, a.count) for a in s.actions if a.kind != "move"] == [("click", 1), ("click", 2)]


def test_double_pinch_with_small_opening_still_double_clicks():
    s = Script(secondary_click="off").activate().pinch(0.25)
    s.run(0.15, lambda i, n: hand(Pose.POINT, pinch=0.5))       # fingers open only a little
    s.run(0.25, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert [a.count for a in s.actions if a.kind == "click"] == [1, 2]


def quick_pinches(s, k, gap=0.2, hold=0.2):
    s.run(0.8, lambda i, n: hand(Pose.POINT, pinch=0.8))
    for j in range(k):
        s.run(hold, lambda i, n: hand(Pose.PINCH, pinch=0.15))
        s.run(gap, lambda i, n: hand(Pose.POINT, pinch=0.5))
    s.run(1.0, lambda i, n: hand(Pose.POINT, pinch=0.8))
    return [(a.kind, a.count) for a in s.actions if a.kind not in ("move", "drag")]


def test_triple_pinch_is_secondary_click():
    s = Script().activate()
    assert quick_pinches(s, 3) == [("click", 1), ("right_click", 1)]


def test_double_pinch_waits_for_a_possible_third():
    s = Script().activate()
    assert quick_pinches(s, 2) == [("click", 1), ("click", 2)]
    a = [x for x in s.actions if x.kind == "click"]
    assert len(a) == 2


def test_fast_double_pinch_at_15_fps_is_not_merged():
    """Second live test: with the 3 frame stabilizer, two quick pinches at 15 fps merged
    into one. The raw pose with a 2 frame debounce separates them."""
    import tests.test_controller as m
    old = m.DT
    m.DT = 1 / 15
    try:
        s = Script(secondary_click="off").activate()
        s.run(0.3, lambda i, n: hand(Pose.POINT, pinch=0.8))
        for _ in range(2):
            # stabilized pose would still say PINCH through the short opening; raw says otherwise
            s.run(0.2, lambda i, n: hand(Pose.PINCH, pinch=0.15))
            s.run(0.14, lambda i, n: hand(Pose.PINCH, raw=Pose.NONE, pinch=0.5))
        s.run(0.5, lambda i, n: hand(Pose.POINT, pinch=0.8))
        assert [(a.kind, a.count) for a in s.actions if a.kind != "move"] == [("click", 1), ("click", 2)]
    finally:
        m.DT = old


def test_absolute_cursor_matches_hand_position():
    s = Script(cursor_box="fixed", precision_min_gain=1.0).activate()   # exact mapping
    box = s.c.cfg.control.box
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=box[0], y=box[1]))          # top left corner
    assert s.c.cursor[0] < 5 and s.c.cursor[1] < 5
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=0.99, y=0.9))               # past the box: clamped
    assert s.c.cursor[0] > s.c.screen[0] - 5 and s.c.cursor[1] > s.c.screen[1] - 5
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=0.5, y=(box[1] + box[3]) / 2))
    assert abs(s.c.cursor[0] - s.c.screen[0] / 2) < 5


def test_absolute_cursor_is_steady_when_hand_jitters():
    s = Script().activate()
    rng = np.random.default_rng(1)
    s.run(1.0, lambda i, n: hand(Pose.POINT))
    start = s.c.cursor
    s.run(2.0, lambda i, n: hand(Pose.POINT, x=0.5 + rng.normal(0, 0.001), y=0.5 + rng.normal(0, 0.001)))
    assert np.hypot(s.c.cursor[0] - start[0], s.c.cursor[1] - start[1]) < 6


def test_box_placed_at_activation_without_cursor_jump():
    s = Script(cursor_box="activation", cursor_point="palm", precision_min_gain=1.0)
    s.run(1.0, lambda i, n: hand(Pose.OPEN_PALM, x=0.65, y=0.6))
    assert s.c.state == State.ACTIVE
    x0, y0, x1, y1 = s.c.box
    assert x0 < 0.65 < x1 and y0 < 0.6 < y1 and x1 <= 1.0
    start = s.c.cursor
    s.run(0.5, lambda i, n: hand(Pose.POINT, x=0.65, y=0.6))
    assert np.hypot(s.c.cursor[0] - start[0], s.c.cursor[1] - start[1]) < 10   # no jump
    s.run(1.0, lambda i, n: hand(Pose.POINT, x=x0, y=y0))                     # box corner = screen corner
    assert s.c.cursor[0] < 5 and s.c.cursor[1] < 5


def test_pinch_from_a_fist_counts():
    """Third live test: the user pinched from a fist or half closed hand (ratio 0.4)."""
    s = Script(secondary_click="off").activate()
    s.run(0.4, lambda i, n: hand(Pose.FIST, pinch=0.42))
    s.run(0.25, lambda i, n: hand(Pose.PINCH, pinch=0.2))
    s.run(0.3, lambda i, n: hand(Pose.FIST, pinch=0.42))
    assert s.kinds() == ["click"]


def test_box_stays_reachable_inside_the_frame():
    s = Script(cursor_box="activation")
    s.run(1.0, lambda i, n: hand(Pose.OPEN_PALM, x=0.85, y=0.75))
    x0, y0, x1, y1 = s.c.box
    mx, my = s.c.cfg.control.box_margin
    assert x1 <= 1 - mx + 1e-9 and y1 <= 1 - my + 1e-9


def test_long_still_pinch_is_a_click_not_a_grab():
    """Fourth live test: click pinches held about 1 s became grabs under the hold rule."""
    s = Script(secondary_click="off").activate().pinch(2.0)
    assert s.kinds() == ["click"]


def test_pinch_and_move_drags_from_the_press_point():
    s = Script(secondary_click="off").activate()
    s.run(0.8, lambda i, n: hand(Pose.POINT, x=0.5, pinch=0.8))
    at = s.c.cursor
    s.run(0.3, lambda i, n: hand(Pose.PINCH, x=0.5, pinch=0.15))      # grab: rest a moment
    s.run(1.0, lambda i, n: hand(Pose.PINCH, x=0.5 + 0.15 * i / (n - 1), pinch=0.15))
    s.run(0.3, lambda i, n: hand(Pose.POINT, x=0.65, pinch=0.8))
    down = next(a for a in s.actions if a.kind == "down")
    assert np.allclose((down.x, down.y), at)
    assert [k for k in s.kinds()] == ["down", "up"]
    assert any(a.kind == "drag" for a in s.actions)


def test_slow_double_and_triple_pinch_rhythm():
    """Fourth live test rhythm: pinches about 0.4 s long, 0.8 s apart."""
    s = Script().activate()
    assert quick_pinches(s, 2, gap=0.8, hold=0.4) == [("click", 1), ("click", 2)]
    s = Script().activate()
    assert quick_pinches(s, 3, gap=0.8, hold=0.4) == [("click", 1), ("right_click", 1)]


def test_fingertip_maps_to_screen_and_resets_after_lowering():
    s = Script().activate()
    def pointing(x, y):
        h = hand(Pose.POINT, x=x, y=y + 0.2)        # palm 0.2 below the fingertip
        h.index_tip = np.array([x, y])
        return h
    bx0, by0, bx1, by1 = s.c.cfg.control.box
    s.run(1.0, lambda i, n: pointing(bx1 + 0.02, by0 - 0.02))   # fingertip past the top right
    assert s.c.cursor[0] > s.c.screen[0] - 3 and s.c.cursor[1] < 3
    s.run(2.0, lambda i, n: None)                              # hand lowered: deactivates
    s.activate()
    s.run(1.0, lambda i, n: pointing((bx0 + bx1) / 2, (by0 + by1) / 2))
    assert abs(s.c.cursor[0] - s.c.screen[0] / 2) < 5 and abs(s.c.cursor[1] - s.c.screen[1] / 2) < 5


def test_partial_opening_between_pinches_still_separates_them():
    """Fifth live test: between pinches the fingers opened only to 0.42 to 0.5, inside the
    fixed hysteresis band, so a triple pinch merged into one pinch (and then a drag)."""
    s = Script().activate()
    s.run(0.4, lambda i, n: hand(Pose.POINT, pinch=0.9))
    for _ in range(3):
        s.run(0.3, lambda i, n: hand(Pose.PINCH, pinch=0.22))
        # raw pose still says PINCH (ratio inside the band); the opening is what counts
        s.run(0.25, lambda i, n: hand(Pose.PINCH, raw=Pose.PINCH, pinch=0.42))
    s.run(1.2, lambda i, n: hand(Pose.POINT, pinch=0.9))
    assert [(a.kind, a.count) for a in s.actions if a.kind not in ("move", "drag")] == \
        [("click", 1), ("right_click", 1)]


def test_click_lands_where_the_finger_pointed_before_closing():
    s = Script(secondary_click="off").activate()
    def pointing(x, ratio):
        h = hand(Pose.POINT, x=x, y=0.6, pinch=ratio)
        h.index_tip = np.array([x, 0.4])
        return h
    s.run(0.8, lambda i, n: pointing(0.5, 0.9))
    aim = s.c.cursor
    # while closing, the fingertip slides toward the thumb (here: down and left)
    s.run(0.2, lambda i, n: pointing(0.5 - 0.02 * i, 0.9 - 0.3 * i / n))
    s.run(0.3, lambda i, n: hand(Pose.PINCH, x=0.46, y=0.6, pinch=0.2))
    s.run(0.3, lambda i, n: pointing(0.46, 0.9))
    click = next(a for a in s.actions if a.kind == "click")
    assert np.hypot(click.x - aim[0], click.y - aim[1]) < 15


# ---- on screen glow (decision 2026-12-12: instant, graded) ------------------------------
def test_glow_grows_as_fingers_close_and_is_full_only_when_pinched():
    s = Script().activate()
    s.run(0.4, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.c.glow(s.t).state == "approach" and s.c.glow(s.t).level == 0.0
    levels = []
    for r in (0.55, 0.45, 0.38):                       # closing, raw pose still POINT
        s.run(DT, lambda i, n: hand(Pose.POINT, pinch=r))
        levels.append(s.c.glow(s.t).level)
    assert 0 < levels[0] < levels[1] < levels[2] < 1.0  # reacts on the very first frame, graded
    s.run(3 * DT, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    g = s.c.glow(s.t)
    assert g.state == "pinch" and g.level == 1.0 and g.result == ""   # result not yet decided
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.c.glow(s.t).result == "click"


def test_glow_is_only_a_faint_hint_for_a_resting_hand():
    s = Script().activate()
    s.run(1.0, lambda i, n: hand(Pose.NONE, pinch=0.8))
    s.run(1.0, lambda i, n: hand(Pose.NONE, pinch=0.36 - 0.002 * i))   # relaxed, fingers loosely close
    g = s.c.glow(s.t)
    assert g.state == "hint" and g.level <= 0.2
    from gesture_control.glow import style
    st = style(g)
    assert st.alpha <= 0.15 and not st.filled
    assert s.kinds() == []                                               # and nothing clicked


def test_glow_counts_pinches_and_shows_double_click_after_decision():
    s = Script().activate()
    s.pinch(0.2)
    assert s.c.glow(s.t).count == 1 and s.c.glow(s.t).result == "click"
    s.run(0.1, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert s.c.glow(s.t).count == 2 and s.c.glow(s.t).state == "pinch"
    s.run(0.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.c.glow(s.t).result == "click"              # double click still waiting for a third
    s.run(1.2, lambda i, n: hand(Pose.POINT, pinch=0.8))
    assert s.c.glow(s.t).result == "double click"


def test_glow_hidden_when_inactive_or_no_hand():
    s = Script()
    assert s.c.glow(0.0).state == "hidden"
    s.activate()
    s.run(0.5, lambda i, n: None)
    assert s.c.glow(s.t).state == "hidden"


def test_two_frame_noise_spike_does_not_split_a_pinch_at_30_fps():
    """Live test 6 (phase2f, 187 s): the ratio jumped 0.10, 0.37, 0.33, 0.10 inside one
    pinch; the 2 frame spike ended it and the rest counted as a second pinch."""
    s = Script().activate()
    dt = 1 / 30
    def frames(rs, pose):
        for r in rs:
            s.actions += s.c.update([hand(pose, pinch=r)], s.t)
            s.t += dt
    frames([0.8] * 15, Pose.POINT)
    frames([0.12] * 6 + [0.37, 0.33] + [0.11] * 6, Pose.PINCH)
    frames([0.8] * 40, Pose.POINT)
    assert s.kinds() == ["click"]


def test_hand_dropping_while_pinched_clicks_instead_of_dragging():
    """Live test 6 (phase2f, 167 s and 226 s): the hand moved down from the press on,
    which started drags; without a resting moment it stays a click."""
    s = Script(secondary_click="off").activate()
    s.run(0.8, lambda i, n: hand(Pose.POINT, y=0.5, pinch=0.8))
    s.run(0.5, lambda i, n: hand(Pose.PINCH, y=0.5 + 0.25 * i / (n - 1), pinch=0.15))
    s.run(0.3, lambda i, n: hand(Pose.POINT, y=0.75, pinch=0.8))
    assert s.kinds() == ["click"]


def _box_hand(s, u, v, pose=Pose.POINT, pinch=0.8):
    b = s.c.cfg.control.box
    return hand(pose, x=b[0] + u * (b[2] - b[0]), y=b[1] + v * (b[3] - b[1]), pinch=pinch)


def test_cursor_holds_while_fingers_close():
    """Live test 6: the fingertip moves toward the thumb while pinching, which dragged the
    cursor up to 234 px off the target."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    at = s.c.cursor
    # Closing: ratio falls 0.8 -> 0.4 while the pointer slides 0.1 of the screen.
    s.run(0.3, lambda i, n: _box_hand(s, 0.5 + 0.1 * i / (n - 1), 0.5, pinch=0.8 - 0.4 * i / (n - 1)))
    assert np.hypot(s.c.cursor[0] - at[0], s.c.cursor[1] - at[1]) < 50     # 100 px without the hold


def test_click_lookback_never_reaches_before_pointing_started():
    """Live test 6 (167 s): a pinch right after the hand came up clicked 270 px away, where
    the cursor had been before."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.2, 0.2))
    s.run(0.5, lambda i, n: None)                            # hand gone briefly
    s.run(0.15, lambda i, n: _box_hand(s, 0.7, 0.7))         # back up elsewhere
    s.run(0.2, lambda i, n: _box_hand(s, 0.7, 0.7, Pose.PINCH, 0.15))
    s.run(0.2, lambda i, n: _box_hand(s, 0.7, 0.7))
    click = next(a for a in s.actions if a.kind == "click")
    assert click.x > 500 and click.y > 500


def test_lowering_the_hand_puts_the_cursor_back():
    """Live test 6: lowering the hand dragged the cursor 220 to 690 px down."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.3))
    at = s.c.cursor
    s.run(0.3, lambda i, n: _box_hand(s, 0.5, 0.3 + 0.9 * i / (n - 1)))   # drops fast
    s.run(0.3, lambda i, n: None)                                          # out of view
    assert np.hypot(s.c.cursor[0] - at[0], s.c.cursor[1] - at[1]) < 30


def test_held_double_click_goes_out_before_a_new_unrelated_click():
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.3, 0.3))
    for _ in range(2):                                            # double pinch at one spot
        s.run(0.15, lambda i, n: _box_hand(s, 0.3, 0.3, Pose.PINCH, 0.15))
        s.run(0.25, lambda i, n: _box_hand(s, 0.3, 0.3))
    s.run(0.6, lambda i, n: _box_hand(s, 0.7, 0.7))               # moves far away quickly
    s.run(0.15, lambda i, n: _box_hand(s, 0.7, 0.7, Pose.PINCH, 0.15))
    s.run(0.25, lambda i, n: _box_hand(s, 0.7, 0.7))
    clicks = [(a.count, a.x < 500) for a in s.actions if a.kind == "click"]
    assert clicks == [(1, True), (2, True), (1, False)]


def test_lowering_the_hand_pauses_and_raising_it_resumes_at_the_finger():
    """Decision 2026-12-14 (live test 6): control stays on; lowering pauses, raising the
    hand resumes at once with the cursor where the finger points (no palm hold)."""
    s = Script(grab_mode="hold").activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.3, lambda i, n: _box_hand(s, 0.3, 0.3))
    s.run(1.2, lambda i, n: _box_hand(s, 0.3, 0.3, Pose.PINCH, 0.15))   # grabbed
    assert "down" in s.kinds()
    s.run(5.0, lambda i, n: None)                                        # hand down a while
    assert s.c.state == State.PAUSED and s.kinds()[-1] == "up" and "deactivate" not in s.kinds()
    s.run(0.5, lambda i, n: _box_hand(s, 0.8, 0.6))                      # raised, pointing
    assert s.c.state == State.ACTIVE
    assert abs(s.c.cursor[0] - 800) < 40 and abs(s.c.cursor[1] - 600) < 40


def test_a_short_tracking_gap_does_not_pause():
    """Live test 7 (phase2g): pointing at the camera loses the hand for 0.1 to 0.5 s,
    which flickered "Paused" and dropped a held drag. Gaps under pause_grace_s are bridged."""
    s = Script(grab_mode="hold").activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.3, lambda i, n: _box_hand(s, 0.3, 0.3))
    s.run(1.2, lambda i, n: _box_hand(s, 0.3, 0.3, Pose.PINCH, 0.15))   # grabbed
    s.run(0.4, lambda i, n: None)                                        # tracking gap
    assert s.c.state == State.ACTIVE and "up" not in s.kinds()
    s.run(0.3, lambda i, n: _box_hand(s, 0.3, 0.3, Pose.PINCH, 0.15))   # still holding
    assert "up" not in s.kinds()
    s.run(0.8, lambda i, n: None)                                        # a real pause
    assert s.c.state == State.PAUSED and s.kinds()[-1] == "up"


def test_a_fast_finger_twitch_without_a_pinch_does_not_leave_the_cursor_behind():
    """Round 12 replay (phase2k): 13 of 18 fast falls were no pinch. After one the cursor
    follows the finger again instead of trailing it by the held distance."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5, pinch=1.1))
    s.run(0.07, lambda i, n: _box_hand(s, 0.5, 0.5 + 0.06 * i / (n - 1), pinch=1.1 - 0.4 * i / (n - 1)))
    s.run(0.6, lambda i, n: _box_hand(s, 0.5, 0.56 + 0.04 * i / (n - 1), pinch=1.1))
    s.run(0.3, lambda i, n: _box_hand(s, 0.5, 0.6, pinch=1.1))
    assert abs(s.c.cursor[1] - 600) < 30


def test_cursor_holds_when_the_index_swings_fast_onto_the_thumb():
    """Live test 11 (phase2k, 36 s): the index swung down onto the thumb in 0.1 s, the ratio
    still above 0.6, and the cursor dove 180 px before the pinch."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5, pinch=1.1))
    at = s.c.cursor
    # Ratio 1.1 to 0.7 in 0.1 s while the pointer slides 0.1 of the screen down.
    s.run(0.1, lambda i, n: _box_hand(s, 0.5, 0.5 + 0.1 * i / (n - 1), pinch=1.1 - 0.4 * i / (n - 1)))
    assert np.hypot(s.c.cursor[0] - at[0], s.c.cursor[1] - at[1]) < 50


# ---- precision when slow (experiment after live test 6) --------------------------------
def test_slow_movement_moves_the_cursor_less_than_the_finger():
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    x0 = s.c.cursor[0]
    s.run(1.0, lambda i, n: _box_hand(s, 0.5 + 0.1 * i / (n - 1), 0.5))   # 100 px in 1 s: slow
    assert 50 < s.c.cursor[0] - x0 < 90


def test_slow_drag_follows_the_finger_one_to_one():
    """Live test 11: selecting text felt slow. A drag no longer gets the precision slowdown."""
    s = Script(secondary_click="off").activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    s.run(0.4, lambda i, n: _box_hand(s, 0.5, 0.5, Pose.PINCH, 0.15))   # grab: rest a moment
    s.run(0.2, lambda i, n: _box_hand(s, 0.5 + 0.1 * i / (n - 1), 0.5, Pose.PINCH, 0.15))
    s.run(0.3, lambda i, n: _box_hand(s, 0.6, 0.5, Pose.PINCH, 0.15))
    assert s.c.pinch.grabbed
    x0 = s.c.cursor[0]
    s.run(1.0, lambda i, n: _box_hand(s, 0.6 + 0.05 * i / (n - 1), 0.5, Pose.PINCH, 0.15))   # slow
    assert s.c.cursor[0] - x0 > 55        # finger moved 50 px; slowed down it was 50


def test_fast_movement_reaches_the_screen_edge():
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    s.run(0.25, lambda i, n: _box_hand(s, 0.5 + 0.55 * i / (n - 1), 0.5))  # quick flick right
    s.run(0.3, lambda i, n: _box_hand(s, 1.05, 0.5))
    assert s.c.cursor[0] > 990


def test_precision_cursor_starts_under_the_finger_after_lowering():
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    s.run(1.5, lambda i, n: _box_hand(s, 0.5 + 0.1 * i / (n - 1), 0.5))   # slow: cursor lags
    s.run(0.5, lambda i, n: None)
    s.run(0.4, lambda i, n: _box_hand(s, 0.3, 0.7))
    assert abs(s.c.cursor[0] - 300) < 15 and abs(s.c.cursor[1] - 700) < 15


def test_no_cursor_jump_after_a_click():
    """Live test 7 (phase2g, 44.3 s): the hand moved while pinched, and on release the
    cursor jumped 93 px to the finger. It now carries on from where it clicked."""
    s = Script(cursor_box="fixed").activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5))
    s.run(0.3, lambda i, n: _box_hand(s, 0.5, 0.5 + 0.08 * i / n, Pose.PINCH, 0.15))  # hand sinks
    s.run(0.3, lambda i, n: _box_hand(s, 0.5, 0.58))                   # released, held still
    click = next(a for a in s.actions if a.kind == "click")
    assert np.hypot(s.c.cursor[0] - click.x, s.c.cursor[1] - click.y) < 10
    s.run(0.6, lambda i, n: _box_hand(s, 0.5 + 0.4 * i / n, 0.58))     # a fast move
    assert s.c.cursor[0] > 750                                          # still reaches far


# ---- distance based speed (experiment after live test 6) -------------------------------
def _sized_hand(s, x, y, palm_len, pose=Pose.POINT):
    """A hand whose apparent palm length is palm_len image widths (for distance tests)."""
    from gesture_control.hand import MIDDLE_MCP, WRIST, INDEX_MCP, PINKY_MCP
    world = np.zeros((21, 3))
    world[MIDDLE_MCP] = (0, -0.09, 0)
    world[INDEX_MCP] = (0.022, -0.085, 0)
    world[PINKY_MCP] = (-0.03, -0.075, 0)
    lm = np.zeros((21, 3))
    lm[:, :2] = 0.5 + world[:, :2] * (palm_len / 0.09) * np.array([1.0, 1280 / 720])
    h = hand(pose, x=x, y=y)
    h.raw = SimpleNamespace(image_size=(1280, 720), landmarks=lm, world=world)
    return h


def test_far_away_the_same_arm_movement_crosses_the_screen():
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    b = s.c.cfg.control.box
    cx = (b[0] + b[2]) / 2
    # At half the reference size (twice as far) the hand moves half as far in the image.
    s.run(0.8, lambda i, n: _sized_hand(s, cx, 0.38, 0.085))
    s.run(0.8, lambda i, n: _sized_hand(s, cx + (b[2] - cx) / 2, 0.38, 0.085))
    assert s.c.cursor[0] > 950


def test_too_close_to_the_camera_pauses_control():
    s = Script().activate()
    s.run(0.5, lambda i, n: _sized_hand(s, 0.5, 0.4, 0.17))
    assert s.c.state == State.ACTIVE
    s.run(0.3, lambda i, n: _sized_hand(s, 0.5, 0.4, 0.6))
    assert s.c.state == State.ACTIVE                   # not yet: it has to last
    s.run(0.6, lambda i, n: _sized_hand(s, 0.5, 0.4, 0.6))
    assert s.c.state == State.PAUSED and s.c.pause_reason == "too close"
    s.run(0.5, lambda i, n: _sized_hand(s, 0.5, 0.4, 0.17))
    assert s.c.state == State.ACTIVE


def test_a_few_big_palm_frames_do_not_pause():
    """Live test 7: single frames measured the palm at 0.45 and more during normal use."""
    s = Script().activate()
    s.run(2.0, lambda i, n: _sized_hand(s, 0.5, 0.4, 0.8 if i % 3 == 0 else 0.2))
    assert s.c.state == State.ACTIVE and s.c.pause_reason == ""


def test_finger_alone_moves_the_cursor_with_the_thumb_near():
    """Live test 8 (phase2h): turning only the index finger, with the thumb resting near it
    (pinch ratio 0.5 to 0.7), did not move the cursor."""
    s = Script(cursor_box="fixed").activate()
    def pointing(dx):
        h = hand(Pose.POINT, x=0.5, y=0.6, pinch=0.55)       # palm stays put
        h.index_tip = np.array([0.5 + dx, 0.45])
        return h
    s.run(0.8, lambda i, n: pointing(0.0))
    x0 = s.c.cursor[0]
    s.run(0.8, lambda i, n: pointing(0.1 * i / n))           # only the finger turns
    assert s.c.cursor[0] - x0 > 60          # 150 px of finger (less with precision on)


def test_reopening_after_a_click_does_not_move_the_cursor():
    """The index lifts away from the thumb as a pinch opens; with the thumb near rule above
    the cursor would follow that lift after every click."""
    s = Script(cursor_box="fixed").activate()
    def h(tip_y, pose=Pose.POINT, pinch=0.9):
        x = hand(pose, x=0.5, y=0.6, pinch=pinch)
        x.index_tip = np.array([0.5, tip_y])
        return x
    s.run(0.8, lambda i, n: h(0.45))
    s.run(0.25, lambda i, n: h(0.5, Pose.PINCH, 0.15))
    s.run(0.25, lambda i, n: h(0.5 - 0.05 * i / n, pinch=0.55))   # reopening, tip lifts
    click = next(a for a in s.actions if a.kind == "click")
    assert np.hypot(s.c.cursor[0] - click.x, s.c.cursor[1] - click.y) < 8   # 19 px without the hold


def test_select_text_by_moving_the_pinched_finger():
    """Live test 9 (phase2i): pinch, rest, then move only the pinched finger to select
    text. It clicked instead: the drag needed 0.06 of palm travel. Now the fingertip counts,
    the drag starts where the pinch pressed, and the drop lands before the fingers open."""
    s = Script(cursor_box="fixed").activate()
    def h(tip_y, pose=Pose.POINT, pinch=0.9):
        x = hand(pose, x=0.6, y=0.6, pinch=pinch)              # the palm stays put
        x.index_tip = np.array([0.55, tip_y])
        return x
    s.run(0.8, lambda i, n: h(0.45))
    s.run(0.4, lambda i, n: h(0.5, Pose.PINCH, 0.15))          # press and rest
    press = s.c.cursor
    s.run(1.0, lambda i, n: h(0.5 + 0.06 * i / n, Pose.PINCH, 0.15))   # the finger moves down
    s.run(0.1, lambda i, n: h(0.56, Pose.PINCH, 0.6))           # fingers start to open
    s.run(0.3, lambda i, n: h(0.35, pinch=0.9))                 # open: the index flicks up
    kinds = s.kinds()
    assert "down" in kinds and "up" in kinds and "click" not in kinds
    down = next(a for a in s.actions if a.kind == "down")
    up = next(a for a in s.actions if a.kind == "up")
    assert np.hypot(down.x - press[0], down.y - press[1]) < 5    # starts where it pressed
    assert up.y - down.y > 60                                    # selected downwards
    assert up.y > down.y                                         # not flicked up on release


def test_glow_shows_when_a_resting_pinch_is_ready_to_drag():
    """Live test 10: selecting text felt laggy with no sign the drag was coming."""
    s = Script().activate()
    s.run(0.8, lambda i, n: hand(Pose.POINT))
    s.run(0.1, lambda i, n: hand(Pose.PINCH, pinch=0.15))
    assert s.c.glow(s.t).state == "pinch"
    s.run(0.3, lambda i, n: hand(Pose.PINCH, pinch=0.15))       # rested
    assert s.c.glow(s.t).state == "ready"
    from gesture_control.glow import style
    st = style(s.c.glow(s.t))
    assert st.visible and st.filled


def test_cursor_holds_when_the_index_swings_fast_onto_the_thumb():
    """Live test 11 (phase2k, 36 s): the index swung down onto the thumb in 0.1 s, the ratio
    still above 0.6, and the cursor dove 180 px before the pinch."""
    s = Script().activate()
    s.c.screen = (1000.0, 1000.0)
    s.run(0.8, lambda i, n: _box_hand(s, 0.5, 0.5, pinch=1.1))
    at = s.c.cursor
    # Ratio 1.1 to 0.7 in 0.1 s while the pointer slides 0.1 of the screen down.
    s.run(0.1, lambda i, n: _box_hand(s, 0.5, 0.5 + 0.1 * i / (n - 1), pinch=1.1 - 0.4 * i / (n - 1)))
    assert np.hypot(s.c.cursor[0] - at[0], s.c.cursor[1] - at[1]) < 50


