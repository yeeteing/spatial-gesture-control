"""Summarize a landmark recording as compact text (safe to paste: numbers only).

Replays the recording through the tracker with the *current* configuration, so it
also shows how new thresholds would have classified the same session.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import AppConfig
from .features import CURLED, EXTENDED
from .hand import FINGER_ORDER
from .recorder import read_recording
from .tracking import HandTracker

STATE_CHAR = {EXTENDED: "E", CURLED: "C"}


def _pct(values: List[float]) -> str:
    if not values:
        return "n/a"
    p = np.percentile(values, [10, 50, 90])
    return f"p10 {p[0]:5.2f}  p50 {p[1]:5.2f}  p90 {p[2]:5.2f}"


def analyze(path: Path, cfg: AppConfig, timeline_step: float = 1.0) -> str:
    tracker = HandTracker(cfg)
    frames = list(read_recording(path))
    if not frames:
        return "empty recording"
    out: List[str] = []
    n_hands = Counter()
    handed = Counter()
    raw_pose = Counter()
    pose = Counter()
    ids = set()
    pip: Dict[str, List[float]] = defaultdict(list)
    ratios: Dict[str, List[float]] = defaultdict(list)
    timeline: Dict[int, List[str]] = defaultdict(list)
    dts = []
    t_prev = None
    for t, size, hands in frames:
        if t_prev is not None:
            dts.append(t - t_prev)
        t_prev = t
        tracked = tracker.update(hands, t)
        n_hands[len(tracked)] += 1
        bucket = int((t - frames[0][0]) / timeline_step)
        desc = []
        for h in tracked:
            ids.add(h.track_id)
            handed[h.handedness] += 1
            raw_pose[h.raw_pose.value] += 1
            pose[h.pose.value] += 1
            f = h.features
            for name in FINGER_ORDER:
                pip[name].append(f.bends[name])
            ratios["pinch idx"].append(f.pinch_index)
            ratios["pinch mid"].append(f.pinch_middle)
            ratios["idx-mid gap"].append(f.index_middle_gap)
            ratios["index reach"].append(f.index_reach)
            ratios["speed"].append(h.speed)
            states = "".join(STATE_CHAR.get(f.fingers[n], "p") for n in FINGER_ORDER)
            bends = "/".join(f"{f.bends[n]:.0f}" for n in FINGER_ORDER)
            desc.append(f"#{h.track_id}{h.handedness[0]} {h.pose.value:9} {states} b{bends} "
                        f"pi{f.pinch_index:.2f} pm{f.pinch_middle:.2f} g{f.index_middle_gap:.2f} "
                        f"r{f.index_reach:.2f} {f.facing}")
        timeline[bucket].append(" | ".join(desc) if desc else "-")

    dur = frames[-1][0] - frames[0][0]
    out.append(f"recording        {Path(path).name}: {len(frames)} frames, {dur:.1f} s, "
               f"{len(frames) / dur if dur else 0:.1f} fps, frame size {frames[0][1]}")
    out.append(f"hands per frame  " + ", ".join(f"{k}:{v}" for k, v in sorted(n_hands.items())))
    out.append(f"track ids        {len(ids)} distinct   handedness " + ", ".join(f"{k}:{v}" for k, v in handed.items()))
    if dts:
        out.append(f"frame gaps       median {np.median(dts) * 1000:.0f} ms, max {max(dts) * 1000:.0f} ms")
    out.append("poses (stable)   " + ", ".join(f"{k}={v}" for k, v in pose.most_common()))
    out.append("poses (raw)      " + ", ".join(f"{k}={v}" for k, v in raw_pose.most_common()))
    out.append("finger bend deg  (thumb: total, others: middle joint)")
    for name in FINGER_ORDER:
        out.append(f"  {name:7}        {_pct(pip[name])}")
    for k, v in ratios.items():
        out.append(f"{k:16} {_pct(v)}")
    out.append(f"\ntimeline (one sample per {timeline_step:g} s; states thumb..pinky E=ext p=partial C=curled;"
               " b=bends pi/pm=pinch ratios g=idx-mid gap r=index reach)")
    for b in sorted(timeline):
        rows = timeline[b]
        out.append(f"{b * timeline_step:5.1f}s  {rows[len(rows) // 2]}")
    return "\n".join(out)
