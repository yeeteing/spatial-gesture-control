"""Guided calibration: on screen prompts give ground truth for each pose.

The user is asked for one pose at a time (a short "get ready" pause, then a few seconds
of capture). Because we know what the user was asked to do, we can check:
* whether MediaPipe's left/right labels are swapped,
* whether palm/back facing comes out swapped,
* where this user's pinch, fist, point and open hand actually fall,
and suggest thresholds that separate them. Suggestions are written to
config/calibration.toml (loaded after default.toml, before local.toml).
Only landmark numbers are stored, never images.
"""
from __future__ import annotations

import copy
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import CALIBRATION_CONFIG, PROJECT_ROOT, AppConfig
from .features import compute_features
from .hand import RawHand
from .poses import Pose
from .recorder import open_text
from .tracking import HandTracker


@dataclass
class Step:
    key: str
    prompt: str
    hand: str                 # expected hand: "Right" or "Left"
    facing: Optional[str]     # expected facing, or None if not checked
    pose: Optional[Pose]      # expected pose, or None for "anything but a gesture"


STEPS: List[Step] = [
    Step("right_palm", "RIGHT hand open, PALM facing the camera", "Right", "palm", Pose.OPEN_PALM),
    Step("right_back", "RIGHT hand open, BACK of the hand facing the camera", "Right", "back", Pose.OPEN_PALM),
    Step("left_palm", "LEFT hand open, PALM (inside) facing the camera", "Left", "palm", Pose.OPEN_PALM),
    Step("point", "RIGHT hand: point up with the index finger, others curled", "Right", None, Pose.POINT),
    Step("pinch", "RIGHT hand: OK sign, thumb+index tips touching, other fingers open", "Right", None, Pose.PINCH),
    Step("pinch_two", "RIGHT hand: OK sign plus middle tip: thumb, index, middle tips together, ring+pinky open",
         "Right", None, Pose.PINCH_TWO),
    Step("fist", "RIGHT hand: make a fist", "Right", None, Pose.FIST),
    Step("relaxed", "RIGHT hand: relaxed and loose, not a gesture", "Right", None, None),
]


def _area(h: RawHand) -> float:
    xy = h.landmarks[:, :2]
    return float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]))


def pick_hand(hands: List[RawHand]) -> Optional[RawHand]:
    """The biggest (closest) hand is the one being calibrated."""
    return max(hands, key=_area) if hands else None


MAX_PINCH_MIDDLE_ON = 0.5     # upper bounds for calibrated three finger pinch thresholds
MAX_PINCH_TWO_GAP = 0.45


def _flip(h: RawHand) -> RawHand:
    return RawHand(h.landmarks, h.world, "Left" if h.handedness == "Right" else "Right",
                   h.handedness_score, h.image_size)


class Calibrator:
    """Time driven step sequencer that collects the hand seen during each capture window."""

    # ready_s 4: with 2.5 s the second live calibration caught the hand still changing
    # pose for the first two thirds of the 'point' capture.
    def __init__(self, steps: List[Step] = STEPS, ready_s: float = 4.0, capture_s: float = 3.0,
                 wait_for_hand: bool = True):
        self.steps, self.ready_s, self.capture_s = steps, ready_s, capture_s
        # The first step only starts once a hand is in view (in the first live calibration the
        # first step ran out before the user was ready and captured nothing).
        self.wait_for_hand = wait_for_hand
        self.samples: Dict[str, List[Tuple[float, RawHand]]] = {s.key: [] for s in steps}
        self.t0: Optional[float] = None

    @property
    def total_s(self) -> float:
        return len(self.steps) * (self.ready_s + self.capture_s)

    def state(self, t: float) -> dict:
        if self.t0 is None:
            if self.wait_for_hand:
                return {"done": False, "index": 0, "step": self.steps[0], "phase": "waiting",
                        "remaining": 0.0, "progress": 0.0}
            self.t0 = t
        el = t - self.t0
        per = self.ready_s + self.capture_s
        i = int(el // per)
        if i >= len(self.steps):
            return {"done": True, "index": len(self.steps), "phase": "done"}
        within = el - i * per
        phase = "ready" if within < self.ready_s else "capture"
        remaining = (self.ready_s - within) if phase == "ready" else (per - within)
        return {"done": False, "index": i, "step": self.steps[i], "phase": phase,
                "remaining": remaining, "progress": el / self.total_s}

    def update(self, t: float, hands: List[RawHand]) -> dict:
        if self.t0 is None and self.wait_for_hand and hands:
            self.t0 = t
        st = self.state(t)
        if not st["done"] and st["phase"] == "capture":
            h = pick_hand(hands)
            if h is not None:
                self.samples[st["step"].key].append((t, h))
        return st

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open_text(path, "w") as fh:
            for key, rows in self.samples.items():
                for t, h in rows:
                    fh.write(json.dumps({"step": key, "t": round(t, 4), "size": list(h.image_size),
                                         "hand": h.to_dict()}, separators=(",", ":")) + "\n")


def load_samples(path: Path) -> Dict[str, List[Tuple[float, RawHand]]]:
    out: Dict[str, List[Tuple[float, RawHand]]] = {s.key: [] for s in STEPS}
    with open_text(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["step"], []).append((r["t"], RawHand.from_dict(r["hand"], tuple(r["size"]))))
    return out


def _p(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def _majority(counter: Counter) -> Tuple[str, float]:
    if not counter:
        return "-", 0.0
    k, v = counter.most_common(1)[0]
    return k, v / sum(counter.values())


def _recognition(samples, cfg: AppConfig) -> Dict[str, float]:
    """Share of each step's frames whose stable pose matches the expected one."""
    rates = {}
    for step in STEPS:
        rows = samples.get(step.key, [])
        if not rows:
            continue
        tracker = HandTracker(cfg)
        hits = 0
        for t, h in rows:
            got = tracker.update([h], t)[0].pose
            hits += (got == step.pose) if step.pose is not None else (got in (Pose.NONE, Pose.OPEN_PALM, Pose.FIST))
        rates[step.key] = hits / len(rows)
    return rates


def analyze_calibration(samples: Dict[str, List[Tuple[float, RawHand]]], base: AppConfig) -> Tuple[str, dict]:
    lines: List[str] = []
    sugg: Dict[str, Dict[str, object]] = {"tracker": {}, "pose": {}}
    warn: List[str] = []
    by = {s.key: s for s in STEPS}
    missing = [s.key for s in STEPS if len(samples.get(s.key, [])) < 5]
    lines.append("frames per step  " + ", ".join(f"{s.key}:{len(samples.get(s.key, []))}" for s in STEPS))
    if missing:
        warn.append(f"too few frames (hand not seen) for: {', '.join(missing)}")

    # 1. Left/right labels, using the raw detector labels.
    # Each hand is weighted equally (most steps use the right hand), and both hands must
    # show the same swap before labels are inverted.
    per_hand = {}
    for hand_name in ("Right", "Left"):
        a = n = 0
        for s in STEPS:
            if s.hand != hand_name:
                continue
            for _, h in samples.get(s.key, []):
                n += 1
                a += h.handedness == s.hand
        if n:
            per_hand[hand_name] = a / n
    invert_hand = base.tracker.invert_handedness
    if per_hand:
        lines.append("left/right       detector label matches the prompted hand: "
                     + ", ".join(f"{k.lower()} hand {v:.0%}" for k, v in per_hand.items()))
        if all(v < 0.3 for v in per_hand.values()):
            invert_hand = True
        elif all(v > 0.7 for v in per_hand.values()):
            invert_hand = False
        else:
            warn.append("left/right labels inconsistent between hands; not changed")
    sugg["tracker"]["invert_handedness"] = bool(invert_hand)
    fixed = {k: [(t, _flip(h) if invert_hand else h) for t, h in rows] for k, rows in samples.items()}

    # 2. Palm facing, with corrected labels and no facing inversion.
    cfg0 = copy.deepcopy(base)
    cfg0.tracker.invert_handedness = False
    cfg0.pose.invert_palm_facing = False
    facing_ok = facing_n = 0
    for s in STEPS:
        if s.facing is None:
            continue
        c = Counter(compute_features(h, cfg0.pose).facing for _, h in fixed.get(s.key, []))
        maj, frac = _majority(c)
        lines.append(f"facing {s.key:10} expected {s.facing:4}  measured {maj} ({frac:.0%})")
        for _, h in fixed.get(s.key, []):
            f = compute_features(h, cfg0.pose).facing
            if f in ("palm", "back"):
                facing_n += 1
                facing_ok += f == s.facing
    invert_facing = base.pose.invert_palm_facing
    if facing_n:
        share = facing_ok / facing_n
        if share < 0.3:
            invert_facing = True
        elif share > 0.7:
            invert_facing = False
        else:
            warn.append("palm/back unclear (hands held sideways?); not changed")
    sugg["pose"]["invert_palm_facing"] = bool(invert_facing)

    # 3. Feature distributions per step.
    feats = {k: [compute_features(h, cfg0.pose) for _, h in rows] for k, rows in fixed.items()}
    lines.append("\nper step medians: index/middle/ring/pinky middle joint bend, pinch idx, pinch mid, gap, reach")
    for s in STEPS:
        fs = feats.get(s.key, [])
        if not fs:
            continue
        b = "/".join(f"{np.median([f.bends[n] for f in fs]):.0f}" for n in ("index", "middle", "ring", "pinky"))
        lines.append(f"  {s.key:10} b{b:15} pi{np.median([f.pinch_index for f in fs]):.2f} "
                     f"pm{np.median([f.pinch_middle for f in fs]):.2f} g{np.median([f.index_middle_gap for f in fs]):.2f} "
                     f"r{np.median([f.index_reach for f in fs]):.2f}")

    def col(keys, attr, fingers=None):
        out = []
        for k in keys:
            for f in feats.get(k, []):
                if fingers:
                    out += [f.bends[n] for n in fingers]
                else:
                    out.append(getattr(f, attr))
        return out

    four = ("index", "middle", "ring", "pinky")
    open_hi = _p(col(["right_palm", "right_back", "left_palm"], None, four), 95)
    fist_lo = _p(col(["fist"], None, four), 5)
    if open_hi < fist_lo:
        gap = fist_lo - open_hi
        sugg["pose"]["finger_extended_max_pip_deg"] = round(open_hi + 0.35 * gap, 1)
        sugg["pose"]["finger_curled_min_pip_deg"] = round(fist_lo - 0.35 * gap, 1)
    elif not np.isnan(open_hi):
        warn.append(f"open hand and fist finger bends overlap ({open_hi:.0f} vs {fist_lo:.0f} deg)")

    pin_hi = _p(col(["pinch"], "pinch_index"), 80)
    neg_lo = _p(col(["right_palm", "right_back", "left_palm", "point", "relaxed"], "pinch_index"), 10)
    if pin_hi < neg_lo:
        d = neg_lo - pin_hi
        sugg["pose"]["pinch_on_ratio"] = round(pin_hi + 0.35 * d, 3)
        sugg["pose"]["pinch_off_ratio"] = round(pin_hi + 0.6 * d, 3)
    elif not np.isnan(pin_hi):
        warn.append(f"pinch overlaps with non pinch hands (pinch p80 {pin_hi:.2f} vs others p10 {neg_lo:.2f})")

    pr_lo = _p(col(["pinch", "pinch_two"], "index_reach"), 10)
    fr_hi = _p(col(["fist"], "index_reach"), 90)
    if fr_hi < pr_lo:
        sugg["pose"]["pinch_min_index_reach"] = round((fr_hi + pr_lo) / 2, 3)
    elif not np.isnan(pr_lo):
        warn.append(f"pinch and fist overlap in index reach ({pr_lo:.2f} vs {fr_hi:.2f}): "
                    "pinch with the fingers more open, like picking up a coin")

    p2_hi = _p(col(["pinch_two"], "pinch_middle"), 80)
    p1_lo = _p(col(["pinch"], "pinch_middle"), 20)
    if p2_hi < p1_lo:
        d = p1_lo - p2_hi
        # Stay close to the measured three finger pinch: the calibration's single pinch is an
        # OK sign (middle finger far away), but everyday pinches often curl the middle finger
        # near the thumb. A loose threshold (0.79 in the third calibration) turned them into
        # secondary clicks in the first Phase 2 run.
        on = min(p2_hi + 0.1 * d, MAX_PINCH_MIDDLE_ON)
        sugg["pose"]["pinch_middle_on_ratio"] = round(on, 3)
        sugg["pose"]["pinch_middle_off_ratio"] = round(on + 0.08, 3)
        g = _p(col(["pinch_two"], "index_middle_gap"), 90)
        if not np.isnan(g):
            sugg["pose"]["pinch_two_max_gap"] = round(min(g * 1.1, MAX_PINCH_TWO_GAP), 3)
    elif not np.isnan(p2_hi):
        warn.append(f"single and two finger pinch overlap on thumb to middle distance ({p2_hi:.2f} vs {p1_lo:.2f})")

    # 4. Keep a threshold group only if it makes no prompted step worse (more than 5 points).
    # Inversions are ground truth and always kept. In the first live calibration, the
    # two finger pinch settings turned most single pinches into secondary clicks (11% -> 2%).
    groups = {
        "finger bend": ("finger_extended_max_pip_deg", "finger_curled_min_pip_deg"),
        "pinch": ("pinch_on_ratio", "pinch_off_ratio"),
        "pinch reach": ("pinch_min_index_reach",),
        "two finger pinch": ("pinch_middle_on_ratio", "pinch_middle_off_ratio", "pinch_two_max_gap"),
    }
    after = copy.deepcopy(base)
    after.tracker.invert_handedness = sugg["tracker"]["invert_handedness"]
    after.pose.invert_palm_facing = sugg["pose"]["invert_palm_facing"]
    before_r = _recognition(samples, base)
    current = _recognition(samples, after)
    for name, keys in groups.items():
        values = {k: sugg["pose"][k] for k in keys if k in sugg["pose"]}
        if not values:
            continue
        trial = copy.deepcopy(after)
        for k, v in values.items():
            setattr(trial.pose, k, v)
        r = _recognition(samples, trial)
        deltas = [r[k] - current[k] for k in r]
        if min(deltas) >= -0.05 and sum(deltas) >= 0:
            after, current = trial, r
        else:
            worst = min(r, key=lambda k: r[k] - current[k])
            warn.append(f"{name} settings not applied: they would lower '{worst}' "
                        f"from {current[worst]:.0%} to {r[worst]:.0%}")
            for k in values:
                del sugg["pose"][k]
    after_r = current
    lines.append("\nrecognized as prompted   before -> after calibration")
    for s in STEPS:
        if s.key in before_r:
            lines.append(f"  {s.key:10} {before_r[s.key]:5.0%} -> {after_r[s.key]:5.0%}")
    lines.append("\nsuggested settings: " + json.dumps(sugg))
    if warn:
        lines.append("\nnotes:\n" + "\n".join(f"  * {w}" for w in warn))
    return "\n".join(lines), sugg


def write_calibration(sugg: dict, path: Path = CALIBRATION_CONFIG) -> None:
    out = [f"# Written by ./run.sh --calibrate on {time.strftime('%Y-%m-%d %H:%M')}.",
           "# Overrides default.toml; config/local.toml still overrides this. Delete to undo.", ""]
    for section, values in sugg.items():
        if not values:
            continue
        out.append(f"[{section}]")
        for k, v in values.items():
            out.append(f"{k} = {str(v).lower() if isinstance(v, bool) else v}")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def run_calibration(cfg: AppConfig, source, detector, show_window: bool = True) -> str:
    """Interactive calibration with the camera. Returns the text report."""
    import cv2

    from .app import show
    from .overlay import AMBER, GREEN, Stats, WHITE, _panel, _text, render

    cal = Calibrator()
    tracker = HandTracker(cfg)
    stats = Stats(source=source.name)
    window = "Spatial Gesture Control | Calibration"
    if show_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame, t = source.read()
            if not ok:
                break
            raw = detector.detect(frame, int(t * 1000))
            st = cal.update(t, raw)
            if st["done"]:
                break
            hands = tracker.update(raw, t)
            vis = render(frame, hands, stats, cfg)
            H, W = vis.shape[:2]
            step = st["step"]
            capturing = st["phase"] == "capture"
            waiting = st["phase"] == "waiting"
            _panel(vis, 40, H - 150, W - 80, 120, 0.8)
            head = "RAISE YOUR RIGHT HAND TO START" if waiting else (
                f"STEP {st['index'] + 1}/{len(STEPS)}   " + ("HOLD IT" if capturing else "GET READY"))
            _text(vis, head, 60, H - 115, GREEN if capturing else AMBER, 0.8, 2)
            _text(vis, ("first: " if waiting else "") + step.prompt, 60, H - 75, WHITE, 0.9, 2)
            _text(vis, f"{st['remaining']:.1f} s   hand seen: {'yes' if raw else 'NO'}", 60, H - 42,
                  GREEN if raw else AMBER, 0.6, 1)
            cv2.rectangle(vis, (40, H - 28), (40 + int((W - 80) * st["progress"]), H - 24), GREEN, -1)
            if show_window:
                show(window, vis, cfg.debug.display_width)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return "calibration cancelled"
    finally:
        if show_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
    rec = PROJECT_ROOT / "recordings" / f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.jsonl.gz"
    cal.save(rec)
    report, sugg = analyze_calibration(cal.samples, cfg)
    write_calibration(sugg)
    return (report + f"\n\nlandmarks saved to {rec}\nsettings written to {CALIBRATION_CONFIG}"
            "\n(re-analyze later with: ./run.sh --analyze-calibration " + str(rec.relative_to(PROJECT_ROOT)) + ")")
