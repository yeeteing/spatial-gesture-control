"""Phase 2: turn tracked hands into cursor actions.

Pure logic: no camera, no macOS calls. It reads poses from the tracker and returns a list
of Actions; an output backend (mouse.py) performs them, or only displays them (dry run).

Decisions (docs/REQUIREMENTS.md, approved 2026-12-11):
* Trackpad style cursor: while pointing, the cursor moves by how much the hand moves.
  It follows the smoothed palm center, which barely moves when the fingers pinch.
* Activation: open palm facing the camera, held still for 0.7 s.
* Deactivation: no raised hand for 1.5 s (state DEACTIVATING in between).
* Pinch = click on release; double pinch = double click (sent at once, like a mouse);
  pinch held 1 s = grab (mouse down), move to drag, release to drop.
* Three finger pinch (thumb, index, middle) = secondary click.
* A pinch only counts if the fingers closed quickly (they were apart a moment before),
  so a relaxed hand drifting into a pinch shape never clicks.
* The cursor freezes for 0.25 s when a pinch starts, so clicks do not drift.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import AppConfig
from .filters import OneEuroFilter
from .poses import Pose


class State(Enum):
    INACTIVE = "inactive"
    ACTIVE = "active"
    DEACTIVATING = "deactivating"
    PAUSED = "paused"            # lower_hand = "pause": hand lowered, raising it resumes
    STOPPED = "stopped"          # emergency stop: ignores hands until resumed


@dataclass
class Action:
    kind: str                    # move, down, up, drag, click, right_click, activate, deactivate, stop, resume
    x: float = 0.0
    y: float = 0.0
    count: int = 1               # click count (2 = double click)
    note: str = ""

    def __str__(self) -> str:
        if self.kind in ("click", "down", "up", "right_click"):
            name = "double click" if self.kind == "click" and self.count == 2 else self.kind.replace("_", " ")
            return f"{name} at {self.x:.0f},{self.y:.0f}"
        return self.kind + (f" ({self.note})" if self.note else "")


@dataclass
class _Pinch:
    start: float
    valid: bool                  # closed quickly; otherwise ignored completely
    grabbed: bool = False
    double: bool = False         # chained to the previous pinch (double or triple pinch)
    palm0: Optional[np.ndarray] = None   # palm at the press, to detect a drag
    at: Optional[Tuple[float, float]] = None   # cursor at the press: clicks and drags start here
    anchor: Optional[np.ndarray] = None   # palm where the hand last rested while pinched
    anchor_t: float = 0.0
    held: bool = False                    # the pinch rested still for drag_hold_s: may drag
    tip_anchor: Optional[np.ndarray] = None   # pinched fingertip when the rest was reached
    tip_ref: Optional[np.ndarray] = None      # dragging: pointer minus fingertip at the grab
    screen_off: Optional[Tuple[float, float]] = None   # dragging: from the pointer to the press point


@dataclass
class Glow:
    """What the on screen glow shows this frame (decision 2026-12-12: instant, graded)."""
    state: str = "hidden"        # hidden, hint (resting hand), approach, pinch, grab
    level: float = 0.0           # 0 fingers apart .. 1 fingers touching (1 only while pinched)
    x: float = 0.0
    y: float = 0.0
    count: int = 0               # pinches so far in a double or triple pinch
    result: str = ""             # click, double click, right click, grab, drop (once decided)
    target: Optional[Tuple[float, float, float, float]] = None   # snapped target frame (x, y, w, h)
    result_age: float = 0.0      # seconds since the result was decided


@dataclass
class Controller:
    cfg: AppConfig
    screen: Tuple[float, float] = (1470.0, 956.0)
    cursor: Tuple[float, float] = (735.0, 478.0)
    state: State = State.INACTIVE
    control_id: Optional[int] = None
    activate_since: Optional[float] = None
    activate_id: Optional[int] = None
    lowered_since: Optional[float] = None
    last_palm: Optional[np.ndarray] = None
    freeze_until: float = 0.0
    pinch: Optional[_Pinch] = None
    last_pose: Pose = Pose.NONE
    box: Optional[Tuple[float, float, float, float]] = None     # absolute mode area, set at activation
    tip_offset: Optional[np.ndarray] = None
    tip_hold_until: float = -1e9                                # fingers reopening: hold the offset
    vmin: float = 0.0
    vmax: float = 0.0
    cursor_hist: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=60))
    palm_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))   # t, palm y
    point_since: float = -1e9                                   # pointing (re)started: lookbacks stop here
    prec: Optional[np.ndarray] = None                           # precision cursor (screen px)
    prec_a: Optional[np.ndarray] = None                         # finger target last frame
    prec_t: float = 0.0
    prec_cap: float = 0.0                                       # gap allowed right now (px)
    carry_on: bool = False                                      # cursor was held: carry on from it


    palm_len: Optional[float] = None                            # smoothed apparent palm length
    near_hist: Dict[int, Deque[Tuple[float, float]]] = field(default_factory=dict)   # per hand: t, palm length
    near_since: Dict[int, float] = field(default_factory=dict)  # per hand: looked too close since
    pause_reason: str = ""                                      # why control is paused ("too close")


    closing_fast: bool = False                                  # the last hold came from a fast fall only
    exit_done: bool = False                                     # cursor already restored for this hand drop
    drag_distance: float = 0.0
    fast_pinch: bool = False
    flip_run: int = 0
    flip_since: float = 0.0
    chain: int = 0                                              # pinches in the current multi pinch
    chain_at: Optional[Tuple[float, float, float]] = None       # t, x, y of the last release
    pending: Optional[Tuple[float, float, float]] = None        # double click held for a possible third pinch
    ratios: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=90))
    poses: Deque[Tuple[float, Pose]] = field(default_factory=lambda: deque(maxlen=90))
    log: Deque[str] = field(default_factory=lambda: deque(maxlen=6))
    hand_seen: Optional[Tuple[float, float]] = None             # t and thumb to index ratio, last frame
    result: Optional[Tuple[float, str]] = None                  # t and name of the last decided result
    snapper: Optional[object] = None                            # snap.Snapper (magnetic snapping)
    raw_cursor: Optional[Tuple[float, float]] = None            # cursor before snapping
    cursor_filter: OneEuroFilter = None  # type: ignore[assignment]

    def __post_init__(self):
        c = self.cfg.control
        # Absolute mode multiplies hand jitter by about 2 (box to screen), so it gets an extra
        # adaptive smoothing stage in box units: heavy when still, light when moving.
        self.cursor_filter = OneEuroFilter(c.cursor_min_cutoff, c.cursor_beta, 1.0)

    # ---- public -------------------------------------------------------------------------
    def emergency_stop(self) -> List[Action]:
        acts = self._release_all()
        self.state = State.STOPPED
        self.control_id = None
        acts.append(Action("stop", note="emergency"))
        return self._logged(acts)

    def resume(self) -> List[Action]:
        if self.state != State.STOPPED:
            return []
        self.state = State.INACTIVE
        self.activate_since = None
        return self._logged([Action("resume")])

    def progress(self, t: float) -> float:
        """0..1 while an activation (or deactivation) timer runs; for the HUD."""
        c = self.cfg.control
        if self.state == State.INACTIVE and self.activate_since is not None:
            return min(1.0, (t - self.activate_since) / c.activate_hold_s)
        if self.state == State.DEACTIVATING and self.lowered_since is not None:
            return min(1.0, (t - self.lowered_since) / c.deactivate_after_s)
        return self.grab_progress(t)

    def grab_progress(self, t: float) -> float:
        """0..1 while a pinch is held toward a grab; shown so a click is not held too long."""
        p = self.pinch
        if p is None or not p.valid or p.grabbed or self.last_pose != Pose.PINCH:
            return 0.0
        if self.cfg.control.grab_mode == "move":
            return min(1.0, self.drag_distance / self.cfg.control.drag_start_distance)
        return min(1.0, (t - p.start) / self.cfg.control.hold_to_grab_s)

    def phase_hint(self, t: float) -> str:
        if self.pinch is not None and self.pinch.grabbed:
            return "grabbing: move to drag, release to drop"
        if self.cfg.control.grab_mode == "move" and self.pinch is not None and self.pinch.valid:
            return "release to click, move while pinching to drag"
        if self.grab_progress(t) > 0:
            return "release now to click, keep holding to grab"
        return ""

    def glow(self, t: float) -> Glow:
        """The graded pinch glow, decided from the current frame only, with no waiting.

        The glow follows how close thumb and index are right now; it is full only while the
        pinch is on (the only moment that counts). Whether that becomes a click, a double
        click or a secondary click is shown separately (result) once decided. A resting hand
        that is not pointing shows at most a faint hint, as it can never click.
        """
        c, pc = self.cfg.control, self.cfg.pose
        g = Glow(x=self.cursor[0], y=self.cursor[1])
        if self.snapper is not None and self.state == State.ACTIVE \
                and not (self.pinch is not None and self.pinch.grabbed):
            g.target = self.snapper.current
        if self.result is not None and t - self.result[0] <= 1.0:
            g.result, g.result_age = self.result[1], t - self.result[0]
        if self.state not in (State.ACTIVE, State.DEACTIVATING, State.PAUSED) or self.hand_seen is None \
                or t - self.hand_seen[0] > 0.25:
            return g
        r = self.hand_seen[1]
        open_r, on_r = c.pinch_open_ratio, pc.pinch_on_ratio
        level = float(np.clip((open_r - r) / max(open_r - on_r, 1e-6), 0.0, 1.0))
        p = self.pinch
        in_chain = self.chain > 0 and self.chain_at is not None and t - self.chain_at[0] <= c.double_click_s
        g.count = self.chain if in_chain or self.pending is not None else 0
        if p is not None and p.valid:
            # Live test 10: selecting text felt laggy with no sign the drag was coming; a
            # pinch that has rested (moving now drags) shows amber.
            g.state, g.level = ("grab" if p.grabbed else "ready" if p.held else "pinch"), 1.0
            g.count = (self.chain + 1) if p.double else 1
            return g
        pointing = any(pp == Pose.POINT for (tt, pp) in self.poses if t - tt <= c.quick_close_s)
        if pointing or in_chain:
            g.state, g.level = "approach", 0.9 * level     # full only once really pinched
        elif level > 0:
            g.state, g.level = "hint", 0.2 * level
        return g

    def update(self, hands: Sequence, t: float) -> List[Action]:
        if self.state == State.STOPPED:
            return []
        if self.state == State.INACTIVE:
            return self._logged(self._update_inactive(hands, t))
        acts = self._update_presence(hands, t)
        if self.state == State.INACTIVE:          # just deactivated
            return self._logged(acts)
        hand = self._control_hand(hands)
        if hand is None or hand.palm[1] >= self.cfg.control.lowered_y:
            acts += self._restore_on_exit(t)
        elif self.exit_done and hand.pose == Pose.POINT:
            self.exit_done = False
        if hand is not None and self.state == State.ACTIVE and self.lowered_since is None:
            self.hand_seen = (t, float(hand.features.pinch_index))
            acts += self._update_hand(hand, t)
        else:
            self.last_palm = None             # paused, about to pause, or too close: no control
            self.carry_on = False
        acts += self._flush_pending(t)
        names = {"click": "click", "right_click": "right click", "down": "grab", "up": "drop"}
        for a in acts:
            if a.kind in names:
                self.result = (t, "double click" if a.kind == "click" and a.count == 2 else names[a.kind])
        return self._logged(acts)

    # ---- activation ---------------------------------------------------------------------
    def _update_inactive(self, hands: Sequence, t: float) -> List[Action]:
        c = self.cfg.control
        cand = [h for h in hands if h.pose == Pose.OPEN_PALM and h.features.facing == "palm"
                and h.speed <= c.activate_max_speed and h.palm[1] < c.lowered_y]
        ids = {h.track_id for h in cand}
        if self.activate_id not in ids:
            self.activate_since = t if cand else None
            self.activate_id = cand[0].track_id if cand else None
            return []
        if t - self.activate_since >= c.activate_hold_s:
            self.state = State.ACTIVE
            hand = next(h for h in cand if h.track_id == self.activate_id)
            self.box = self._place_box(hand.palm)
            self.control_id = self.activate_id
            self.activate_since = self.activate_id = None
            self.lowered_since = None
            self.last_palm = None
            self.carry_on = False
            self.pinch = None
            self.last_pose = Pose.OPEN_PALM
            return [Action("activate")]
        return []

    def _update_presence(self, hands: Sequence, t: float) -> List[Action]:
        c = self.cfg.control
        raised = [h for h in hands if h.palm[1] < c.lowered_y]
        near = [h for h in raised if self._too_close(h, t)]
        self.pause_reason = "too close" if raised and len(near) == len(raised) else ""
        raised = [h for h in raised if h not in near]
        if raised:
            self.lowered_since = None
            if self.state in (State.DEACTIVATING, State.PAUSED):
                self.state = State.ACTIVE
            return []
        if self.lowered_since is None:
            self.lowered_since = t
        if c.lower_hand == "pause":
            # User decision 2026-12-14 (live test 6): control stays on until turned off;
            # lowering the hand only pauses it, and raising it resumes at once, with the
            # cursor placed where the finger points. The palm hold cost about 30 s in
            # four minutes of testing.
            # Live test 7 (phase2g): pointing straight at the camera loses the hand for 0.1
            # to 0.5 s at a time, which flickered "Paused" and restarted the cursor each
            # time. Short gaps are bridged: control holds still until pause_grace_s passes.
            # (Too close already had to last too_close_hold_s: no further wait.)
            if self.state == State.ACTIVE and not self.pause_reason and t - self.lowered_since < c.pause_grace_s:
                return []
            self.state = State.PAUSED
            return self._release_all()
        if t - self.lowered_since >= c.deactivate_after_s:
            acts = self._release_all()
            self.state = State.INACTIVE
            self.control_id = None
            self.lowered_since = None
            acts.append(Action("deactivate", note="hands lowered"))
            return acts
        if self.state == State.ACTIVE:
            self.state = State.DEACTIVATING
        return self._release_all()

    def _control_hand(self, hands: Sequence):
        for h in hands:
            if h.track_id == self.control_id:
                return h
        # Control hand gone: hand over to a hand that points or pinches.
        acts = [h for h in hands if h.pose in (Pose.POINT, Pose.PINCH, Pose.PINCH_TWO)]
        if acts:
            self.control_id = acts[0].track_id
            self.last_palm = None
            self.carry_on = False
            self.pinch = None
            return acts[0]
        return None

    # ---- cursor and clicks --------------------------------------------------------------
    def _pinch_state(self, h, t: float) -> bool:
        """Pinch on/off, debounced by pinch_debounce_frames.

        Press: the raw pose is a pinch. Release: the fingers open by release_rise from the
        closest they got in this pinch (or the raw pose ends with the fingers apart). Within
        a multi pinch, closing again by press_drop counts as the next press.

        Fifth live test: between the pinches of a double or triple pinch the fingers opened
        only to about 0.42 to 0.5, inside the fixed hysteresis band (0.35 on, 0.44 off), so
        the pinches merged into one and hand motion turned it into a drag. Relative changes
        follow the user's own pinch style. (The pose stabilizer is not used: at 15 fps its
        3 frames merged quick pinches in the second live test.)
        """
        c, pc = self.cfg.control, self.cfg.pose
        r = float(h.features.pinch_index)
        raw = h.raw_pose in (Pose.PINCH, Pose.PINCH_TWO)
        if self.fast_pinch:
            self.vmin = min(self.vmin, r)
            want = not (r >= self.vmin + c.release_rise or (not raw and r >= pc.pinch_off_ratio))
        else:
            self.vmax = max(self.vmax, r)
            in_chain = self.chain > 0 and self.chain_at is not None and t - self.chain_at[0] <= c.double_click_s
            again = (in_chain and r <= self.vmax - c.press_drop and r <= pc.pinch_off_ratio
                     and h.features.index_reach >= pc.pinch_min_index_reach)
            want = raw or again
        if want == self.fast_pinch:
            self.flip_run = 0
        else:
            if self.flip_run == 0:
                self.flip_since = t
            self.flip_run += 1
            # A release must also last release_min_s: at 30 fps a 2 frame spike of the
            # ratio (0.10, 0.37, 0.33, 0.10) split one pinch into two (live test 6).
            held = not self.fast_pinch or t - self.flip_since >= c.release_min_s
            if self.flip_run >= c.pinch_debounce_frames and held:
                self.fast_pinch, self.flip_run = want, 0
                self.vmin = self.vmax = r
        return self.fast_pinch

    def _update_hand(self, h, t: float) -> List[Action]:
        c = self.cfg.control
        acts: List[Action] = []
        self.ratios.append((t, float(h.features.pinch_index)))
        self.poses.append((t, h.pose))
        self.cursor_hist.append((t, *self.cursor))
        self.palm_hist.append((t, float(h.palm[1])))
        pinched = self._pinch_state(h, t)
        if pinched:
            pose = Pose.PINCH_TWO if (c.secondary_click == "three_finger" and h.raw_pose == Pose.PINCH_TWO) \
                else Pose.PINCH
        else:
            pose = h.pose if h.pose not in (Pose.PINCH, Pose.PINCH_TWO) else Pose.NONE
        prev = self.last_pose
        self.last_pose = pose

        # Pinch transitions.
        if pose in (Pose.PINCH, Pose.PINCH_TWO) and prev not in (Pose.PINCH, Pose.PINCH_TWO):
            chained = self._chained(t)
            if not chained:
                # A double click still held for a possible third pinch goes out first: a new,
                # unrelated pinch sent its click before it (live test 6, 188.8 s).
                acts += self._flush_pending(t, force=True)
            # The fingers open only a little between the pinches of a double or triple pinch
            # (about 0.6 in the second live test), so a chained pinch needs no quick close.
            # Click where the finger pointed before it started closing: the fingertip
            # drifts toward the thumb during the pinch (fifth live test: "the cursor did
            # not freeze when I pointed at a folder and clicked").
            # Not before pointing (re)started: live test 6 (167 s) jumped 270 px back to
            # where the cursor was before the hand came up.
            at = self._cursor_before(t - c.click_lookback_s, self.point_since)
            if np.hypot(at[0] - self.cursor[0], at[1] - self.cursor[1]) > 0.5:
                self.cursor = at
                acts.append(Action("move", *at))
            self.pinch = _Pinch(t, chained or self._closed_quickly(t), double=chained,
                                palm0=np.asarray(h.palm, dtype=float), at=at,
                                anchor=np.asarray(h.palm, dtype=float), anchor_t=t)
            self.drag_distance = 0.0
            self.freeze_until = t + c.click_freeze_s
            if self.pinch.valid and pose == Pose.PINCH_TWO:
                acts.append(Action("right_click", *self.cursor))
        elif pose == Pose.PINCH_TWO and prev == Pose.PINCH and self.pinch and not self.pinch.grabbed:
            if self.pinch.valid:                 # three_finger mode: the middle finger joined
                acts.append(Action("right_click", *self.cursor))
                self.pinch.valid = False
        elif pose not in (Pose.PINCH, Pose.PINCH_TWO) and self.pinch is not None:
            acts += self._end_pinch(t)

        p = self.pinch
        if p and p.valid and not p.grabbed and pose == Pose.PINCH:
            palm = np.asarray(h.palm, dtype=float)
            if not p.held:
                # A drag starts from a pinch that rested still for a moment (drag_hold_s).
                # Live test 6: all three drags were the hand dropping while pinched, moving
                # from the press on; a deliberate drag grabs, then moves.
                if np.hypot(*(palm - p.anchor)) > c.drag_still_travel:
                    p.anchor, p.anchor_t = palm, t
                elif t - p.anchor_t >= c.drag_hold_s:
                    p.held = True
                    p.tip_anchor = self._tip(h)
            # Live test 9 (phase2i): selecting text, the hand rested and then the pinched
            # finger moved (fingertip 0.3 of the frame, palm only 0.03): the drag starts
            # from the palm or the fingertip, whichever travelled further.
            travel = float(np.hypot(*(palm - p.anchor))) if p.held else 0.0
            tip = self._tip(h)
            if p.held and tip is not None and p.tip_anchor is not None:
                travel = max(travel, float(np.hypot(*(tip - p.tip_anchor))))
            self.drag_distance = travel
            if c.grab_mode == "move":
                # Like a mouse: a pinch held still is a click however long it lasts; moving
                # the hand while pinching drags. (Second to fourth live tests: the user held
                # most click pinches about 1 s, which the 1 s hold rule turned into grabs.)
                # Only while the fingers are still firmly together: the hand often moves
                # away while opening, which started 0.07 s drags in the replays.
                firm = float(h.features.pinch_index) <= self.vmin + c.release_rise / 2
                start_grab = t >= self.freeze_until and self.drag_distance >= c.drag_start_distance and firm
            else:
                start_grab = t - p.start >= c.hold_to_grab_s
            if start_grab:
                acts += self._flush_pending(t, force=True)
                self.chain = 0
                p.grabbed = True
                acts.append(Action("down", *p.at, note="grab"))

        if c.grab_mode == "move":
            moving = pose == Pose.POINT or (p is not None and p.grabbed)
        else:
            moving = pose == Pose.POINT or (p is not None and p.valid and t >= self.freeze_until)
        if not moving:
            self.last_palm = None
            # After a pinch the cursor carries on from where it clicked; after any other
            # pose (an open palm, a fist) pointing starts again under the finger.
            self.carry_on = pose in (Pose.PINCH, Pose.PINCH_TWO) or (self.carry_on and pose == Pose.NONE)
            return acts
        if p is not None and p.grabbed and float(h.features.pinch_index) > self.vmin + c.release_rise / 2:
            # Dragging and the fingers start to open: hold, so the drop lands where the drag
            # was, not where the opening index flicks to (live test 9: 650 px up).
            return acts
        if pose == Pose.POINT and self.exit_done:
            return acts                           # hand dropping: hold where it was restored
        if pose == Pose.POINT and self._closing(t):
            # A fast fall alone is often not a pinch (13 of 18 in phase2k): if no pinch
            # follows, the cursor simply follows the finger again, with no slow catch up.
            self.carry_on = not self.closing_fast
            return acts                           # fingers closing toward a pinch: hold still
        if c.cursor_mode == "absolute":
            new = self._absolute_target(h, t)
            if new is None:
                return acts
            self.raw_cursor = new
            if self.snapper is not None:
                if p is not None and p.grabbed:
                    self.snapper.clear()          # dragging: follow the hand exactly
                else:
                    new = self.snapper.apply(*new)
                    if np.hypot(new[0] - self.cursor[0], new[1] - self.cursor[1]) < 0.5:
                        return acts               # held on the target: nothing to send
        else:
            new = self._relative_target(h)
            if new is None:
                return acts
        self.cursor = new
        dragging = self.pinch is not None and self.pinch.grabbed
        acts.append(Action("drag" if dragging else "move", *new))
        return acts

    def _absolute_target(self, h, t: float) -> Optional[Tuple[float, float]]:
        """Map a box in the camera view to the whole screen, so the hand never has to leave
        the frame to reach a screen edge, and the cursor sits where the hand is."""
        c = self.cfg.control
        bx0, by0, bx1, by1 = self.box if self.box is not None else self._distance_box(h)
        px, py = self._pointer(h, t)
        u = (px - bx0) / max(bx1 - bx0, 1e-6)
        v = (py - by0) / max(by1 - by0, 1e-6)
        entering = self.last_palm is None
        if entering:                        # (re)entering: no lag from old positions
            self.cursor_filter.reset()
            self.point_since = t
        precise = c.precision_min_gain < 1.0
        resume = precise and self.carry_on and self.prec is not None
        self.carry_on = False
        if resume and not entering:         # held a moment: no catch up from the old target
            self.cursor_filter.reset()
        uv = np.array([u, v]) if precise else np.clip([u, v], 0.0, 1.0)
        f = self.cursor_filter(uv, t)
        size = np.array([self.screen[0] - 1, self.screen[1] - 1])
        a = np.asarray(f, dtype=float) * size          # where the finger points, in screen px
        self.last_palm = np.asarray(h.palm, dtype=float)
        if precise:
            new = self._precision(a, t, entering, size, resume)
        else:
            new = a
        fx, fy = float(new[0]), float(new[1])
        ref = self.raw_cursor if self.snapper is not None and self.raw_cursor is not None else self.cursor
        p = self.pinch
        if p is not None and p.grabbed and p.at is not None:
            # A drag moves from where the pinch pressed, by how far the hand moves since
            # (live test 9: it leapt 400 px at the grab, to where the pointer had drifted).
            if p.screen_off is None:
                # Include the movement since the pinch rested, which started the drag.
                done = (0.0, 0.0)
                tip = self._tip(h)
                if tip is not None and p.tip_anchor is not None:
                    k = ((self.screen[0] - 1) / max(bx1 - bx0, 1e-6), (self.screen[1] - 1) / max(by1 - by0, 1e-6))
                    done = ((tip[0] - p.tip_anchor[0]) * k[0], (tip[1] - p.tip_anchor[1]) * k[1])
                p.screen_off = (p.at[0] + done[0] - fx, p.at[1] + done[1] - fy)
            fx = float(np.clip(fx + p.screen_off[0], 0, self.screen[0] - 1))
            fy = float(np.clip(fy + p.screen_off[1], 0, self.screen[1] - 1))
        if np.hypot(fx - ref[0], fy - ref[1]) < c.absolute_deadzone_px:
            return None
        return fx, fy

    def _precision(self, a: np.ndarray, t: float, entering: bool, size: np.ndarray,
                   resume: bool = False) -> np.ndarray:
        """Precision when slow (experiment after live test 6, "the cursor moves too fast").

        Like a Mac trackpad: slow hand movement moves the cursor less (precision_min_gain),
        fast movement moves it fully, so fine aiming and reaching the screen edges both
        work. The cursor then sits a little off the finger (at most precision_max_gap);
        faster movement closes that gap (precision_realign of the movement), so it
        re-aligns without ever moving on its own. On (re)entering it starts exactly under
        the finger.
        """
        c = self.cfg.control
        aim = np.clip(a, 0.0, size)
        if resume:
            # Live test 7 (phase2g): after a click, or the hold while the fingers close, the
            # cursor jumped to where the finger had moved meanwhile (93 px down after the
            # click at 44.3 s). It carries on from where it is; the gap closes like any other.
            self.prec, self.prec_a, self.prec_t = np.clip(np.asarray(self.cursor, dtype=float), 0.0, size), a.copy(), t
            # The gap left by the hold may exceed precision_max_gap: allow it, and close it
            # as the hand moves (live test 8: clamping it at once snapped the cursor 26 to
            # 47 px right after the click).
            self.prec_cap = max(c.precision_max_gap, float(np.hypot(*(aim - self.prec))))
            return self.prec
        if entering or self.prec is None or self.prec_a is None:
            self.prec, self.prec_a, self.prec_t = aim.copy(), a.copy(), t
            self.prec_cap = c.precision_max_gap
            return aim
        d = a - self.prec_a
        dt = max(t - self.prec_t, 1e-3)
        self.prec_a, self.prec_t = a.copy(), t
        speed = float(np.hypot(*d)) / max(size[0], 1.0) / dt            # screen widths per second
        k = np.clip((speed - c.precision_slow) / max(c.precision_fast - c.precision_slow, 1e-6), 0.0, 1.0)
        gain = c.precision_min_gain + (1.0 - c.precision_min_gain) * k
        if self.pinch is not None and self.pinch.grabbed:
            gain = 1.0        # dragging or selecting text follows the finger one to one
        p = self.prec + gain * d
        gap = aim - p
        g = float(np.hypot(*gap))
        if g > 1e-6:
            # Re-align only with faster movement (k), so slow aiming keeps its precision,
            # and never let the cursor fall more than precision_max_gap behind the finger.
            step = c.precision_realign * k * float(np.hypot(*d))
            if self.prec_cap > c.precision_max_gap:     # a gap left by a hold: any movement closes it
                step = max(step, c.precision_catch_up * float(np.hypot(*d)))
            step = max(step, g - self.prec_cap)
            p = p + gap * min(1.0, step / g)
            g = float(np.hypot(*(aim - p)))
        self.prec_cap = max(c.precision_max_gap, min(self.prec_cap, g))
        self.prec = np.clip(p, 0.0, size)
        return self.prec


    def _apparent_palm(self, h) -> Optional[float]:
        raw = getattr(h, "raw", None)
        if raw is None or getattr(raw, "world", None) is None or tuple(raw.image_size) == (1, 1):
            return None
        from .features import apparent_palm_length
        return apparent_palm_length(raw.landmarks, raw.world, raw.image_size)

    def _too_close(self, h, t: float) -> bool:
        """The hand looks too big for long enough: the user is right at the camera.

        Live test 7 (phase2g): single frame palm lengths jumped to 0.45 and more during
        normal pointing (at 0.17 to 0.37), which paused control. So the median of the last
        too_close_window_s must stay at too_close_palm or more for too_close_hold_s."""
        c = self.cfg.control
        if c.too_close_palm <= 0:
            return False
        length = self._apparent_palm(h)
        hist = self.near_hist.setdefault(h.track_id, deque(maxlen=30))
        if length is not None:
            hist.append((t, length))
        recent = [v for (tt, v) in hist if t - tt <= c.too_close_window_s]
        if not recent or float(np.median(recent)) < c.too_close_palm:
            self.near_since.pop(h.track_id, None)
            return False
        since = self.near_since.setdefault(h.track_id, t)
        return t - since >= c.too_close_hold_s

    def _distance_box(self, h) -> Tuple[float, float, float, float]:
        """Distance based speed (experiment after live test 6, the user's idea): the camera
        area mapped to the screen scales with how big the hand looks, so the same arm
        movement crosses the screen at any distance. Further away the hand looks smaller,
        the area shrinks, and the cursor moves more per image distance. At a MacBook the
        area already fills the view, so it cannot grow (closer is not slower there); very
        close, control pauses instead (too_close_palm)."""
        c = self.cfg.control
        x0, y0, x1, y1 = c.box
        length = self._apparent_palm(h)
        if c.distance_ref_palm <= 0 or length is None:
            return x0, y0, x1, y1
        self.palm_len = length if self.palm_len is None else 0.9 * self.palm_len + 0.1 * length
        k = float(np.clip(self.palm_len / c.distance_ref_palm, c.distance_min_scale, 1.0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = (x1 - x0) / 2 * k, (y1 - y0) / 2 * k
        return cx - hw, cy - hh, cx + hw, cy + hh

    def _cursor_before(self, t: float, not_before: float = -1e9) -> Tuple[float, float]:
        """Cursor position at time t, using only history after not_before. (History entries
        hold the cursor at the start of each frame, so the frame that re-entered pointing
        still shows the stale position: hence strictly after.)"""
        best = first = None
        for tt, x, y in self.cursor_hist:
            if tt <= not_before:
                continue
            if first is None:
                first = (x, y)
            if tt <= t:
                best = (x, y)
        best = best or first
        return best if best is not None else self.cursor

    def _closing(self, t: float) -> bool:
        """Thumb and index are closing toward a pinch: the ratio dropped approach_drop from
        its recent maximum. The fingertip moves toward the thumb meanwhile, which dragged
        the cursor up to 234 px away from the target in live test 6."""
        c = self.cfg.control
        if c.approach_drop <= 0 or not self.ratios:
            return False
        r = self.ratios[-1][1]
        recent = [rr for (tt, rr) in self.ratios if t - tt <= c.approach_window_s]
        self.closing_fast = False
        if r < c.pinch_open_ratio and max(recent) - r >= c.approach_drop:
            return True
        # Live test 11 (phase2k, 36 s): the index swung down onto the thumb in 0.1 s; the
        # ratio was still above pinch_open_ratio while the cursor dove 180 px. A fast fall
        # holds at once, wherever it starts.
        fast = [rr for (tt, rr) in self.ratios if t - tt <= c.approach_fast_s]
        self.closing_fast = c.approach_fast_drop > 0 and max(fast) - r >= c.approach_fast_drop
        return self.closing_fast

    def _restore_on_exit(self, t: float) -> List[Action]:
        """The hand dropped out of control: put the cursor back where it was before the
        drop started. Live test 6: lowering the hand dragged the cursor 220 to 690 px down."""
        c = self.cfg.control
        if self.exit_done or c.exit_drop <= 0 or (self.pinch is not None and self.pinch.grabbed):
            return []
        recent = [(tt, y) for (tt, y) in self.palm_hist if t - tt <= c.exit_window_s]
        if len(recent) < 2:
            return []
        t_top, y_top = min(recent, key=lambda r: r[1])
        if recent[-1][1] - y_top < c.exit_drop:
            return []
        self.exit_done = True
        at = self._cursor_before(t_top, self.point_since)
        if np.hypot(at[0] - self.cursor[0], at[1] - self.cursor[1]) <= 0.5:
            return []
        self.cursor = at
        return [Action("move", *at, note="hand lowered")]

    @staticmethod
    def _tip(h) -> Optional[np.ndarray]:
        tip = getattr(h, "index_tip", None)
        return None if tip is None else np.asarray(tip, dtype=float)

    def _pointer(self, h, t: float = 1e9) -> Tuple[float, float]:
        """The point that drives the absolute cursor.

        "fingertip": the index fingertip, followed through the palm plus the fingertip
        offset learned while pointing, so the cursor does not jump when the finger bends
        into a pinch or is briefly hidden. "palm": the palm center.
        """
        palm = np.asarray(h.palm, dtype=float)
        if self.cfg.control.cursor_point != "fingertip":
            return float(palm[0]), float(palm[1])
        tip = getattr(h, "index_tip", None)
        p = self.pinch
        if p is not None and p.grabbed and tip is not None and self.tip_offset is not None:
            # Dragging follows the pinched fingertip, from where the pointer was at the grab.
            tip = np.asarray(tip, dtype=float)
            if p.tip_ref is None:
                p.tip_ref = palm + self.tip_offset - tip
            q = tip + p.tip_ref
            return float(q[0]), float(q[1])
        # Learn the offset only while the finger is away from the thumb, so a closing pinch
        # does not drag the cursor along. Live test 8 (phase2h): at 0.7 the thumb resting
        # near the index (a quarter of pointing frames) froze the finger's direction, 127 px
        # off where it pointed; the closing hold and click lookback cover the pinch itself.
        # Reopening after a pinch the index lifts away from the thumb: the offset holds for
        # tip_reopen_s after the release (unless the fingers are already fully apart), or the
        # cursor moved after every click.
        r = float(h.features.pinch_index)
        reopening = t < self.tip_hold_until and r < self.cfg.control.tip_relearn_ratio
        least = 99.0 if reopening else self.cfg.control.tip_learn_min_ratio
        if h.pose == Pose.POINT and tip is not None and r >= least:
            off = np.asarray(tip, dtype=float) - palm
            self.tip_offset = off if self.tip_offset is None else 0.5 * self.tip_offset + 0.5 * off
        if self.tip_offset is None:
            return float(palm[0]), float(palm[1])
        p = palm + self.tip_offset
        return float(p[0]), float(p[1])

    def _place_box(self, palm) -> Optional[Tuple[float, float, float, float]]:
        """Put the absolute mode area around the hand at activation, positioned so the
        hand maps to where the cursor already is (no jump). In the live tests the right hand
        stayed at x 0.6 to 0.85 of the frame, so a box fixed in the middle was out of reach."""
        c = self.cfg.control
        if c.cursor_box != "activation":
            return None
        bw, bh = c.box_size
        mx, my = c.box_margin   # the palm center cannot reach the frame edge: the hand leaves first
        u = self.cursor[0] / max(self.screen[0] - 1, 1)
        v = self.cursor[1] / max(self.screen[1] - 1, 1)
        x0 = float(np.clip(palm[0] - u * bw, mx, 1.0 - mx - bw))
        y0 = float(np.clip(palm[1] - v * bh, my, 1.0 - my - bh))
        return (x0, y0, x0 + bw, y0 + bh)

    def _relative_target(self, h) -> Optional[Tuple[float, float]]:
        """Trackpad style: move by how much the palm moved since the last frame."""
        c = self.cfg.control
        palm = np.asarray(h.palm, dtype=float)
        if self.last_palm is None:
            self.last_palm = palm
            return None
        d = palm - self.last_palm
        if np.hypot(*d) < c.deadzone:
            return None                           # keep accumulating tiny motion
        self.last_palm = palm
        w, hgt = getattr(h.raw, "image_size", (16, 9))
        aspect = (hgt / w) if w > 1 else 9 / 16
        k = min(1.0, h.speed / max(c.accel_speed, 1e-6))
        gain = c.gain_min + (c.gain_max - c.gain_min) * k
        x = float(np.clip(self.cursor[0] + d[0] * gain * self.screen[0], 0, self.screen[0] - 1))
        y = float(np.clip(self.cursor[1] + d[1] * aspect * gain * self.screen[0], 0, self.screen[1] - 1))
        return x, y

    def _closed_quickly(self, t: float) -> bool:
        """A deliberate pinch starts from a clear hand shape (pointing, open palm or fist) or
        from fingers clearly apart. A relaxed hand (pose NONE, thumb hovering at 0.3 to 0.4
        with one noisy frame at 0.54) drifting into a pinch shape does not count. In the
        third live test the user pinched from a fist or half closed hand, which the older
        'clearly apart' rule alone rejected."""
        c = self.cfg.control
        clear = (Pose.POINT, Pose.OPEN_PALM, Pose.FIST)
        if any(p in clear for (tt, p) in self.poses if t - tt <= c.quick_close_s):
            return True
        apart = sum(r >= c.pinch_open_ratio for (tt, r) in self.ratios if t - tt <= c.quick_close_s)
        return apart >= 2

    def _chained(self, t: float) -> bool:
        """This press follows the previous pinch release closely: part of a multi pinch."""
        if self.chain == 0 or self.chain_at is None:
            return False
        lt, lx, ly = self.chain_at
        c = self.cfg.control
        x, y = self._finger_point()
        return t - lt <= c.double_click_s and np.hypot(x - lx, y - ly) <= c.double_click_max_move_px

    def _finger_point(self) -> Tuple[float, float]:
        """Where the finger points on screen. With precision on the cursor can sit off the
        finger and stays put after a click, so whether pinches belong together (a double
        click) is judged by how far the finger moved between them, not the cursor."""
        if self.cfg.control.precision_min_gain < 1.0 and self.prec_a is not None:
            return float(self.prec_a[0]), float(self.prec_a[1])
        return self.cursor

    def _end_pinch(self, t: float) -> List[Action]:
        p, self.pinch = self.pinch, None
        self.tip_hold_until = t + self.cfg.control.tip_reopen_s
        if p is None or not p.valid:
            return []
        if p.grabbed:
            return [Action("up", *self.cursor, note="drop")]
        n = self.chain + 1 if p.double else 1
        self.chain, self.chain_at = n, (t, *self._finger_point())
        triple = self.cfg.control.secondary_click == "triple_pinch"
        if n == 1:
            return [Action("click", *self.cursor, count=1)]
        if n == 2 and triple:
            # Wait briefly: a third pinch makes it a secondary click instead. The single
            # click already went out, which selects the item, as a real right click does.
            self.pending = (t, *self.cursor)
            return []
        if n == 2:
            self.chain = 0
            return [Action("click", *self.cursor, count=2)]
        self.pending, self.chain = None, 0       # third pinch
        return [Action("right_click", *self.cursor, note="triple pinch")]

    def _flush_pending(self, t: float, force: bool = False) -> List[Action]:
        """Send a held back double click once no third pinch can follow."""
        if self.pending is None:
            return []
        pt, px, py = self.pending
        if not force and (self.pinch is not None or t - pt <= self.cfg.control.double_click_s):
            return []
        self.pending, self.chain = None, 0
        return [Action("click", px, py, count=2)]

    def _release_all(self) -> List[Action]:
        acts = []
        if self.pinch is not None and self.pinch.grabbed:
            acts.append(Action("up", *self.cursor, note="released"))
        self.pinch = None
        self.last_palm = None
        self.carry_on = False
        self.last_pose = Pose.NONE
        self.fast_pinch, self.flip_run = False, 0
        self.pending, self.chain = None, 0
        return acts

    def _logged(self, acts: List[Action]) -> List[Action]:
        for a in acts:
            if a.kind not in ("move", "drag"):
                self.log.append(str(a))
        return acts
