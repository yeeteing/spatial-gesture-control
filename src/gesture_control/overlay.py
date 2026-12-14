"""Visual debugging interface drawn with OpenCV."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import AppConfig
from .features import CURLED, EXTENDED
from .hand import CONNECTIONS, FINGER_ORDER, FINGERS
from .poses import Pose
from .tracking import TrackedHand

# BGR colors
CYAN = (255, 220, 60)
CYAN_DIM = (140, 110, 30)
AMBER = (40, 180, 255)
GREY = (120, 120, 120)
WHITE = (240, 240, 240)
RED = (60, 60, 240)
GREEN = (120, 230, 120)
PANEL = (20, 14, 8)
FONT = cv2.FONT_HERSHEY_SIMPLEX

STATE_COLOR = {EXTENDED: CYAN, "partial": AMBER, CURLED: GREY}
POSE_COLOR = {Pose.POINT: CYAN, Pose.PINCH: GREEN, Pose.PINCH_TWO: (255, 120, 220),
              Pose.OPEN_PALM: AMBER, Pose.FIST: (180, 180, 255), Pose.NONE: GREY}


@dataclass
class Stats:
    fps: float = 0.0
    infer_ms: float = 0.0
    source: str = ""
    recording: bool = False
    paused: bool = False
    show_help: bool = False
    show_skeleton: bool = True
    extra: Dict[str, str] = field(default_factory=dict)
    control_mode: str = "off"         # off | dry_run | live
    control_state: str = "inactive"
    control_progress: float = 0.0
    control_log: List[str] = field(default_factory=list)
    control_hint: str = ""
    control_hand_id: Optional[int] = None
    control_ring: float = 0.0            # grab progress 0..1, drawn around the fingertip
    control_flash: str = ""              # "CLICK" etc., shown at the hand for a moment


def _panel(img: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.62) -> None:
    x2, y2 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, PANEL), alpha, 0, roi)
    cv2.rectangle(img, (x, y), (x2 - 1, y2 - 1), CYAN_DIM, 1, cv2.LINE_AA)


def _text(img, s, x, y, color=WHITE, scale=0.5, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def _glow(img: np.ndarray, pt, color, radius: int = 9) -> None:
    """Soft glowing dot, a preview of the Phase 2 active cursor.

    Blurs only a small patch around the point (blurring the whole frame cost ~10 ms)."""
    pad = radius * 8
    x0, y0 = max(pt[0] - pad, 0), max(pt[1] - pad, 0)
    x1, y1 = min(pt[0] + pad, img.shape[1]), min(pt[1] + pad, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    local = (pt[0] - x0, pt[1] - y0)
    for r, a in ((radius * 4, 0.25), (radius * 2, 0.5), (radius, 1.0)):
        cv2.circle(layer, local, r, tuple(int(c * a) for c in color), -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), radius)
    roi = img[y0:y1, x0:x1]
    cv2.add(roi, layer, roi)
    cv2.circle(img, pt, max(2, radius // 2), WHITE, -1, cv2.LINE_AA)


def _bar(img, x, y, w, value, on, off, label):
    """Horizontal bar for a pinch ratio with on/off threshold ticks."""
    vmax = 1.2
    cv2.rectangle(img, (x, y), (x + w, y + 8), (60, 50, 40), -1)
    fill = int(w * min(value, vmax) / vmax)
    cv2.rectangle(img, (x, y), (x + fill, y + 8), GREEN if value < on else CYAN_DIM, -1)
    for thr, col in ((on, GREEN), (off, AMBER)):
        tx = x + int(w * thr / vmax)
        cv2.line(img, (tx, y - 2), (tx, y + 10), col, 1)
    _text(img, f"{label} {value:.2f}", x + w + 8, y + 8, WHITE, 0.42)


def draw_hand(img: np.ndarray, hand: TrackedHand, skeleton: bool = True) -> None:
    h, w = img.shape[:2]
    pts = (hand.raw.landmarks[:, :2] * [w, h]).astype(int)
    if skeleton:
        finger_of = {}
        for name, idxs in FINGERS.items():
            for i in idxs:
                finger_of[i] = name
        for a, b in CONNECTIONS:
            col = STATE_COLOR[hand.features.fingers[finger_of[b]]] if b in finger_of and a in finger_of \
                else CYAN_DIM
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(img, tuple(p), 4 if i % 4 == 0 else 3, WHITE, -1, cv2.LINE_AA)
    # Motion arrow from palm center.
    pc = (int(hand.palm[0] * w), int(hand.palm[1] * h))
    v = hand.velocity * [w, h] * 0.15
    if hand.speed > 0.15:
        cv2.arrowedLine(img, pc, (int(pc[0] + v[0]), int(pc[1] + v[1])), AMBER, 2, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(img, pc, 5, AMBER, 1, cv2.LINE_AA)
    # Label above the hand.
    top = pts[:, 1].min()
    left = pts[:, 0].min()
    color = POSE_COLOR[hand.pose]
    label = f"#{hand.track_id} {hand.handedness}  {hand.pose.label}  {hand.pose_confidence:.0%}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
    ly = max(th + 8, top - 12)
    _panel(img, left - 4, ly - th - 6, tw + 10, th + 12, 0.7)
    _text(img, label, left + 1, ly, color, 0.55)
    # Cursor preview: glowing dot at the smoothed index fingertip while pointing.
    if hand.pose == Pose.POINT:
        tip = (int(hand.index_tip[0] * w), int(hand.index_tip[1] * h))
        _glow(img, tip, CYAN)


def draw_hand_panel(img, hand: TrackedHand, x: int, y: int, cfg: AppConfig) -> int:
    pw, ph = 300, 188
    _panel(img, x, y, pw, ph)
    f = hand.features
    _text(img, f"HAND #{hand.track_id}  {hand.handedness.upper()}  ({hand.handedness_score:.2f})",
          x + 10, y + 20, CYAN, 0.5)
    _text(img, f"pose: {hand.pose.label}", x + 10, y + 42, POSE_COLOR[hand.pose], 0.5)
    _text(img, f"raw: {hand.raw_pose.label}  conf {hand.pose_confidence:.0%}", x + 160, y + 42, GREY, 0.4)
    # Finger states.
    for i, name in enumerate(FINGER_ORDER):
        cx = x + 10 + i * 57
        state = f.fingers[name]
        cv2.rectangle(img, (cx, y + 52), (cx + 50, y + 74), STATE_COLOR[state], 1 if state != EXTENDED else -1)
        _text(img, name[:5], cx + 4, y + 67, PANEL if state == EXTENDED else STATE_COLOR[state], 0.42)
        _text(img, f"{f.bends[name]:.0f}", cx + 12, y + 88, GREY, 0.38)
    p = cfg.pose
    _bar(img, x + 10, y + 100, 150, f.pinch_index, p.pinch_on_ratio, p.pinch_off_ratio, "pinch idx")
    _bar(img, x + 10, y + 118, 150, f.pinch_middle, p.pinch_middle_on_ratio, p.pinch_middle_off_ratio, "pinch mid")
    _text(img, f"palm facing: {f.facing}   points: {f.direction}", x + 10, y + 146, WHITE, 0.42)
    vx, vy = hand.velocity
    _text(img, f"speed {hand.speed:.2f}/s  (vx {vx:+.2f} vy {vy:+.2f})", x + 10, y + 164, WHITE, 0.42)
    W, H = img.shape[1], img.shape[0]
    if hand.speed < 0.05:
        _text(img, f"jitter px (still) raw {hand.jitter_raw * W:.1f} -> smooth {hand.jitter_smooth * W:.1f}",
              x + 10, y + 181, GREY, 0.4)
    else:
        _text(img, "jitter: hold still to measure", x + 10, y + 181, GREY, 0.4)
    return ph


HELP = ["q / Esc  quit", "space    pause", "k        toggle skeleton", "s        save snapshot",
        "x        emergency stop / resume", "h        toggle help"]



def draw_feedback(out: np.ndarray, hand: TrackedHand, stats: Stats) -> None:
    """Ring around the fingertip that fills while a pinch is held (full = grab), and a
    large flash at the hand when a click is sent."""
    h, w = out.shape[:2]
    tip = (int(hand.index_tip[0] * w), int(hand.index_tip[1] * h))
    if stats.control_ring > 0:
        cv2.circle(out, tip, 30, GREY, 2, cv2.LINE_AA)
        cv2.ellipse(out, tip, (30, 30), -90, 0, int(360 * stats.control_ring), AMBER, 5, cv2.LINE_AA)
    if stats.control_flash:
        (tw, _), _ = cv2.getTextSize(stats.control_flash, FONT, 1.1, 3)
        x, y = max(10, tip[0] - tw // 2), max(40, tip[1] - 45)
        _glow(out, tip, GREEN, 20)
        _text(out, stats.control_flash, x, y, GREEN, 1.1, 3)


def draw_control(out: np.ndarray, stats: Stats) -> None:
    """Top center status indicator (a preview of the Phase 5 indicator) and action log."""
    W = out.shape[1]
    color = {"active": GREEN, "deactivating": AMBER, "paused": AMBER, "inactive": GREY, "stopped": RED}.get(stats.control_state, GREY)
    mode = {"live": "LIVE", "dry_run": "DRY RUN (no clicks)"}.get(stats.control_mode, "")
    title = stats.control_state.upper()
    hint = {"inactive": "hold an open palm still to activate",
            "deactivating": "raise a hand to stay active",
            "paused": "raise a hand to continue",
            "stopped": "emergency stop: x or the hotkey resumes",
            "active": stats.control_hint or "point to move, pinch to click"}.get(stats.control_state, "")
    w = 340
    x0 = max(W // 2 - w // 2, 475)   # clear of the status panel on the left
    _panel(out, x0, 10, w, 62, 0.7)
    cv2.circle(out, (x0 + 22, 32), 8, color, -1, cv2.LINE_AA)
    if stats.control_state == "active":
        _glow(out, (x0 + 22, 32), color, 12)
    _text(out, title, x0 + 40, 38, color, 0.7, 2)
    _text(out, mode, x0 + 40 + 16 * len(title), 38, CYAN if stats.control_mode == "live" else WHITE, 0.45)
    _text(out, hint, x0 + 14, 62, WHITE, 0.42)
    if stats.control_progress > 0:
        cv2.rectangle(out, (x0, 70), (x0 + int(w * stats.control_progress), 73), color, -1)
    if stats.control_log:
        lines = stats.control_log[-4:]
        _panel(out, x0, 80, w, 18 * len(lines) + 10, 0.55)
        for i, line in enumerate(lines):
            _text(out, line, x0 + 14, 97 + 18 * i, WHITE if i == len(lines) - 1 else GREY, 0.42)



def render(img: np.ndarray, hands: List[TrackedHand], stats: Stats, cfg: AppConfig) -> np.ndarray:
    if img.shape[1] < 1100:  # keep the HUD readable on small inputs
        scale = 1280 / img.shape[1]
        out = cv2.resize(img, (1280, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    else:
        out = img.copy()
    if out.shape[0] < 600:
        out = cv2.copyMakeBorder(out, 0, 600 - out.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(12, 12, 12))
    for hand in hands:
        draw_hand(out, hand, stats.show_skeleton)
        if stats.control_mode != "off" and hand.track_id == stats.control_hand_id:
            draw_feedback(out, hand, stats)
    W = out.shape[1]
    # Status bar.
    _panel(out, 10, 10, 455, 54)
    _text(out, "SPATIAL GESTURE CONTROL  //  PHASE " + ("2" if stats.control_mode != "off" else "1"),
          20, 31, CYAN, 0.55, 1)
    status = f"{stats.fps:4.1f} fps   infer {stats.infer_ms:4.1f} ms   hands {len(hands)}   {stats.source}"
    _text(out, status, 20, 53, WHITE, 0.45)
    # Safety banner.
    msg = {"live": "LIVE  |  controls the mouse", "dry_run": "DRY RUN  |  no system control"}.get(
        stats.control_mode, "OBSERVE ONLY  |  no system control")
    (tw, _), _ = cv2.getTextSize(msg, FONT, 0.5, 1)
    _panel(out, W - tw - 30, 10, tw + 20, 30)
    _text(out, msg, W - tw - 20, 30, AMBER if stats.control_mode == "live" else GREEN, 0.5)
    if stats.control_mode != "off":
        draw_control(out, stats)
    if stats.recording:
        cv2.circle(out, (W - tw - 45, 25), 7, RED, -1, cv2.LINE_AA)
    if stats.paused:
        _text(out, "PAUSED", W // 2 - 40, 40, AMBER, 0.8, 2)
    y = 74
    for hand in hands[:2]:
        y += draw_hand_panel(out, hand, 10, y, cfg) + 8
    if not hands:
        _panel(out, 10, y, 300, 30)
        _text(out, "no hands detected", 20, y + 20, GREY, 0.5)
    if stats.show_help:
        hy = out.shape[0] - 20 - 18 * len(HELP)
        _panel(out, W - 270, hy - 18, 260, 18 * len(HELP) + 16)
        for i, line in enumerate(HELP):
            _text(out, line, W - 260, hy + i * 18, WHITE, 0.42)
    return out
