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
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .config import AppConfig
from .poses import Pose


class State(Enum):
    INACTIVE = "inactive"
    ACTIVE = "active"
    DEACTIVATING = "deactivating"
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
    double: bool = False         # started soon after the previous click: a double click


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
    last_click: Optional[Tuple[float, float, float]] = None     # t, x, y
    ratios: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=90))
    log: Deque[str] = field(default_factory=lambda: deque(maxlen=6))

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
        return min(1.0, (t - p.start) / self.cfg.control.hold_to_grab_s)

    def phase_hint(self, t: float) -> str:
        if self.pinch is not None and self.pinch.grabbed:
            return "grabbing: move to drag, release to drop"
        if self.grab_progress(t) > 0:
            return "release now to click, keep holding to grab"
        return ""

    def update(self, hands: Sequence, t: float) -> List[Action]:
        if self.state == State.STOPPED:
            return []
        if self.state == State.INACTIVE:
            return self._logged(self._update_inactive(hands, t))
        acts = self._update_presence(hands, t)
        if self.state == State.INACTIVE:          # just deactivated
            return self._logged(acts)
        hand = self._control_hand(hands)
        if hand is None:
            self.last_palm = None
            return self._logged(acts)
        acts += self._update_hand(hand, t)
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
            self.control_id = self.activate_id
            self.activate_since = self.activate_id = None
            self.lowered_since = None
            self.last_palm = None
            self.pinch = None
            self.last_pose = Pose.OPEN_PALM
            return [Action("activate")]
        return []

    def _update_presence(self, hands: Sequence, t: float) -> List[Action]:
        c = self.cfg.control
        raised = [h for h in hands if h.palm[1] < c.lowered_y]
        if raised:
            self.lowered_since = None
            if self.state == State.DEACTIVATING:
                self.state = State.ACTIVE
            return []
        if self.lowered_since is None:
            self.lowered_since = t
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
            self.pinch = None
            return acts[0]
        return None

    # ---- cursor and clicks --------------------------------------------------------------
    def _update_hand(self, h, t: float) -> List[Action]:
        c = self.cfg.control
        acts: List[Action] = []
        self.ratios.append((t, float(h.features.pinch_index)))
        pose, prev = h.pose, self.last_pose
        if pose == Pose.PINCH_TWO and c.secondary_click != "three_finger":
            pose = Pose.PINCH
        self.last_pose = pose

        # Pinch transitions.
        if pose in (Pose.PINCH, Pose.PINCH_TWO) and prev not in (Pose.PINCH, Pose.PINCH_TWO):
            self.pinch = _Pinch(t, self._closed_quickly(t))
            # Like a mouse, the gap is measured from the previous click to this press.
            if self.last_click is not None:
                lt, lx, ly = self.last_click
                self.pinch.double = (t - lt <= c.double_click_s and
                                     np.hypot(self.cursor[0] - lx, self.cursor[1] - ly) <= c.double_click_max_move_px)
                # Between the two pinches of a double click the fingers open only a little
                # (0.6 in the second live test), so the second pinch needs no quick close.
                if self.pinch.double:
                    self.pinch.valid = True
            self.freeze_until = t + c.click_freeze_s
            if self.pinch.valid and pose == Pose.PINCH_TWO:
                acts.append(Action("right_click", *self.cursor))
        elif pose == Pose.PINCH_TWO and prev == Pose.PINCH and self.pinch and not self.pinch.grabbed:
            # The middle finger joined: a secondary click, not a primary one.
            if self.pinch.valid:
                acts.append(Action("right_click", *self.cursor))
                self.pinch.valid = False         # no primary click on release
        elif pose not in (Pose.PINCH, Pose.PINCH_TWO) and self.pinch is not None:
            acts += self._end_pinch(t)

        if self.pinch and self.pinch.valid and not self.pinch.grabbed and pose == Pose.PINCH \
                and t - self.pinch.start >= c.hold_to_grab_s:
            self.pinch.grabbed = True
            acts.append(Action("down", *self.cursor, note="grab"))

        # Cursor motion (trackpad style: relative to the previous palm position).
        moving = pose == Pose.POINT or (self.pinch is not None and self.pinch.valid and t >= self.freeze_until)
        if not moving:
            self.last_palm = None
            return acts
        palm = np.asarray(h.palm, dtype=float)
        if self.last_palm is None:
            self.last_palm = palm
            return acts
        d = palm - self.last_palm
        if np.hypot(*d) < c.deadzone:
            return acts                           # keep accumulating tiny motion
        self.last_palm = palm
        w, hgt = getattr(h.raw, "image_size", (16, 9))
        aspect = (hgt / w) if w > 1 else 9 / 16
        k = min(1.0, h.speed / max(c.accel_speed, 1e-6))
        gain = c.gain_min + (c.gain_max - c.gain_min) * k
        x = float(np.clip(self.cursor[0] + d[0] * gain * self.screen[0], 0, self.screen[0] - 1))
        y = float(np.clip(self.cursor[1] + d[1] * aspect * gain * self.screen[0], 0, self.screen[1] - 1))
        self.cursor = (x, y)
        dragging = self.pinch is not None and self.pinch.grabbed
        acts.append(Action("drag" if dragging else "move", x, y))
        return acts

    def _closed_quickly(self, t: float) -> bool:
        c = self.cfg.control
        # Clearly apart (not just above the release threshold) in at least two frames: on a
        # real relaxed hand the thumb hovered at 0.3 to 0.4 with one noisy frame at 0.54.
        apart = sum(r >= c.pinch_open_ratio for (tt, r) in self.ratios if t - tt <= c.quick_close_s)
        return apart >= 2

    def _end_pinch(self, t: float) -> List[Action]:
        p, self.pinch = self.pinch, None
        if p is None or not p.valid:
            return []
        if p.grabbed:
            return [Action("up", *self.cursor, note="drop")]
        count = 2 if p.double else 1
        self.last_click = None if count == 2 else (t, *self.cursor)
        return [Action("click", *self.cursor, count=count)]

    def _release_all(self) -> List[Action]:
        acts = []
        if self.pinch is not None and self.pinch.grabbed:
            acts.append(Action("up", *self.cursor, note="released"))
        self.pinch = None
        self.last_palm = None
        self.last_pose = Pose.NONE
        return acts

    def _logged(self, acts: List[Action]) -> List[Action]:
        for a in acts:
            if a.kind not in ("move", "drag"):
                self.log.append(str(a))
        return acts
