"""Multi hand tracking: identity across frames, smoothing, motion, pose stabilization."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import numpy as np

from .config import AppConfig
from .features import HandFeatures, compute_features, palm_center
from .filters import EMA, OneEuroFilter
from .hand import INDEX_TIP, RawHand
from .poses import PinchLatch, Pose, PoseStabilizer, classify


@dataclass
class TrackedHand:
    track_id: int
    raw: RawHand
    handedness: str
    handedness_score: float
    features: HandFeatures
    raw_pose: Pose
    pose: Pose
    pose_confidence: float
    palm: np.ndarray          # smoothed palm center, normalized (x, y)
    index_tip: np.ndarray     # smoothed index fingertip, normalized (x, y)
    velocity: np.ndarray      # palm velocity, normalized units per second
    jitter_raw: float         # index tip noise, normalized units (RMS 2nd difference)
    jitter_smooth: float
    age: int                  # frames since this hand appeared

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))


def _jitter(points: Deque[np.ndarray]) -> float:
    """RMS of the second difference: measures noise, mostly ignores smooth motion."""
    if len(points) < 3:
        return 0.0
    p = np.asarray(points)
    d2 = p[2:] - 2 * p[1:-1] + p[:-2]
    return float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1))))


class _Track:
    def __init__(self, track_id: int, cfg: AppConfig):
        s, p = cfg.smoothing, cfg.pose
        self.id = track_id
        self.palm_filter = OneEuroFilter(s.min_cutoff, s.beta, s.d_cutoff)
        self.tip_filter = OneEuroFilter(s.min_cutoff, s.beta, s.d_cutoff)
        self.velocity = EMA(s.velocity_alpha)
        self.pinch_index = PinchLatch(p.pinch_on_ratio, p.pinch_off_ratio)
        self.pinch_middle = PinchLatch(p.pinch_middle_on_ratio, p.pinch_middle_off_ratio)
        self.stabilizer = PoseStabilizer(p.stable_frames, p.confidence_window)
        self.raw_tips: Deque[np.ndarray] = deque(maxlen=cfg.debug.jitter_window)
        self.smooth_tips: Deque[np.ndarray] = deque(maxlen=cfg.debug.jitter_window)
        self.handed_vote = 0.0     # > 0 Right, < 0 Left (EMA of detector labels)
        self.last_palm: Optional[np.ndarray] = None
        self.last_smooth_palm: Optional[np.ndarray] = None
        self.last_t: Optional[float] = None
        self.last_seen = 0.0
        self.age = 0


class HandTracker:
    """Turns per frame detections into persistent, smoothed, classified hands."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1

    def _match(self, hands: List[RawHand], t: float) -> List[_Track]:
        """Greedy nearest neighbour matching of detections to live tracks by palm position."""
        centers = [palm_center(h.landmarks) for h in hands]
        pairs = []
        for i, c in enumerate(centers):
            for tid, tr in self._tracks.items():
                if tr.last_palm is not None:
                    pairs.append((float(np.linalg.norm(c - tr.last_palm)), i, tid))
        pairs.sort()
        assigned: Dict[int, _Track] = {}
        used = set()
        for dist, i, tid in pairs:
            if dist > self.cfg.tracker.match_max_distance or i in assigned or tid in used:
                continue
            assigned[i] = self._tracks[tid]
            used.add(tid)
        out = []
        for i in range(len(hands)):
            if i not in assigned:
                tr = _Track(self._next_id, self.cfg)
                self._tracks[self._next_id] = tr
                self._next_id += 1
                assigned[i] = tr
            out.append(assigned[i])
        return out

    def update(self, hands: List[RawHand], t: float) -> List[TrackedHand]:
        tracks = self._match(hands, t)
        result: List[TrackedHand] = []
        for hand, tr in zip(hands, tracks):
            tr.age += 1
            tr.last_seen = t
            label = hand.handedness
            if self.cfg.tracker.invert_handedness:  # calibrated: detector labels are swapped
                label = "Left" if label == "Right" else "Right"
            # Handedness voting smooths out occasional label flips from the detector.
            vote = hand.handedness_score if label == "Right" else -hand.handedness_score
            tr.handed_vote = vote if tr.age == 1 else 0.8 * tr.handed_vote + 0.2 * vote
            handed = "Right" if tr.handed_vote >= 0 else "Left"
            if handed != hand.handedness:
                hand = RawHand(hand.landmarks, hand.world, handed, hand.handedness_score, hand.image_size)

            feats = compute_features(hand, self.cfg.pose)
            idx = tr.pinch_index.update(feats.pinch_index)
            mid = tr.pinch_middle.update(feats.pinch_middle)
            raw_pose = classify(feats, idx, mid, self.cfg.pose)
            pose, conf = tr.stabilizer.update(raw_pose, quality=hand.handedness_score)

            raw_palm = palm_center(hand.landmarks)
            palm = tr.palm_filter(raw_palm, t)
            raw_tip = hand.landmarks[INDEX_TIP, :2].copy()
            tip = tr.tip_filter(raw_tip, t)
            if tr.last_smooth_palm is not None and tr.last_t is not None and t > tr.last_t:
                vel = tr.velocity((palm - tr.last_smooth_palm) / (t - tr.last_t))
            else:
                vel = tr.velocity(np.zeros(2))
            tr.last_palm, tr.last_smooth_palm, tr.last_t = raw_palm, palm, t
            tr.raw_tips.append(raw_tip)
            tr.smooth_tips.append(tip)

            result.append(TrackedHand(
                track_id=tr.id, raw=hand, handedness=handed,
                handedness_score=hand.handedness_score, features=feats,
                raw_pose=raw_pose, pose=pose, pose_confidence=conf,
                palm=palm, index_tip=tip, velocity=vel,
                jitter_raw=_jitter(tr.raw_tips), jitter_smooth=_jitter(tr.smooth_tips),
                age=tr.age,
            ))
        # Drop tracks that have been missing for longer than the grace period.
        grace = self.cfg.tracker.lost_grace_s
        for tid in [k for k, tr in self._tracks.items() if t - tr.last_seen > grace]:
            del self._tracks[tid]
        result.sort(key=lambda h: h.palm[0])  # left to right on screen
        return result
