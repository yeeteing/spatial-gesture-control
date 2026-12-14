"""Magnetic snapping (decision 2026-12-12).

When the cursor comes close to a clickable target (an icon, button, folder, link, menu
item, list row), it snaps onto the target's center and the glow highlights the target, so
hand shake no longer costs accuracy: anywhere inside the target clicks it.

Two parts:
* `Snapper` (pure logic, testable anywhere): picks the target and the snapped position from
  a list of target frames, with hysteresis so the cursor does not flicker between targets.
  An axis snaps only when the target is small along it: a wide list row snaps the cursor
  vertically onto the row but leaves the horizontal position free.
* `AXTargetFinder` (macOS): asks the accessibility API which on screen elements lie at and
  around the cursor, in a background thread so a slow app never stalls the camera loop.
  It reads element roles and frames only; it needs the Accessibility permission that live
  mode already has, and quietly does nothing without it.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

Rect = Tuple[float, float, float, float]   # x, y, width, height in screen points (top left origin)

CLICKABLE_ROLES = {
    "AXButton", "AXImage", "AXCell", "AXRow", "AXDockItem", "AXMenuItem", "AXMenuBarItem",
    "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXComboBox",
    "AXDisclosureTriangle", "AXTextField", "AXSearchField", "AXTab", "AXIncrementor",
    "AXColorWell", "AXSegment",
}


def _distance(p: Tuple[float, float], r: Rect) -> float:
    x, y, w, h = r
    dx = max(x - p[0], 0.0, p[0] - (x + w))
    dy = max(y - p[1], 0.0, p[1] - (y + h))
    return (dx * dx + dy * dy) ** 0.5


def _overlap(a: Rect, b: Rect) -> float:
    """Intersection over union of two frames."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _same(a: Rect, b: Rect, tol: float = 3.0) -> bool:
    return all(abs(u - v) <= tol for u, v in zip(a, b))


def _separate(rects: Sequence[Rect]) -> List[Rect]:
    """One frame per element: nested frames (an icon inside its cell) count once."""
    out: List[Rect] = []
    for r in sorted(rects, key=lambda r: r[2] * r[3]):
        cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
        if not any(_distance((cx, cy), k) == 0 or _distance((k[0] + k[2] / 2, k[1] + k[3] / 2), r) == 0
                   for k in out):
            out.append(r)
    return out


@dataclass
class Snapper:
    radius: float = 28.0                 # snap when the cursor is this close to a target (points)
    release: float = 44.0                # stay snapped until this far away (hysteresis)
    max_size: Tuple[float, float] = (240.0, 120.0)   # snap an axis only if the target is smaller
    crowd: int = 2                       # this many separate targets within `release`: highlight only
    targets: List[Rect] = field(default_factory=list)
    current: Optional[Rect] = None

    def set_targets(self, targets: Sequence[Rect]) -> None:
        self.targets = list(targets)

    def apply(self, x: float, y: float) -> Tuple[float, float]:
        """Snapped cursor position for the raw position (x, y)."""
        p = (x, y)
        snappable = [r for r in self.targets if r[2] <= self.max_size[0] or r[3] <= self.max_size[1]]
        if self.crowd > 1:
            # Live test 9: where targets sit close together (toolbars, lists, links in text)
            # the cursor hopped from center to center and felt stuck. With several separate
            # targets within the release distance it moves freely; the one under it is only
            # highlighted. (Live test 10: counted within the snap radius, the middle of a
            # menu bar item still pulled, its neighbours 30 pt away.)
            near = _separate([r for r in snappable if _distance(p, r) <= self.release])
            if len(near) >= self.crowd:
                inside = [r for r in snappable if _distance(p, r) == 0]
                self.current = min(inside, key=lambda r: r[2] * r[3]) if inside else None
                return x, y
        best, best_d = None, None
        for r in snappable:
            d = _distance(p, r)
            if d <= self.radius and (best is None or d < best_d - 1e-9
                                     or (abs(d - best_d) <= 1e-9 and r[2] * r[3] < best[2] * best[3])):
                best, best_d = r, d
        # The current target stays even if the latest lookup missed it (the lookup samples
        # around the raw cursor, and runs a little behind).
        cur = self.current
        if cur is not None and not any(_same(r, cur) for r in snappable):
            # The same element with a new frame (Dock icons grow as the cursor nears them):
            # follow it, so the highlight matches the icon.
            moved = [r for r in snappable if _overlap(r, cur) >= 0.5]
            if moved:
                cur = max(moved, key=lambda r: _overlap(r, cur))
        if cur is not None and _distance(p, cur) <= self.release:
            # Keep the current target unless the cursor is clearly inside another one.
            if best is None or best_d > 0 or _distance(p, cur) == 0:
                best = cur
        self.current = best
        if best is None:
            return x, y
        bx, by, bw, bh = best
        sx = bx + bw / 2 if bw <= self.max_size[0] else x
        sy = by + bh / 2 if bh <= self.max_size[1] else y
        return sx, sy

    def clear(self) -> None:
        self.current = None


class AXTargetFinder:
    """Looks up clickable accessibility elements around a point, in a background thread."""

    def __init__(self, ring: Tuple[float, ...] = (20.0, 48.0), interval: float = 0.06):
        if sys.platform != "darwin":
            raise RuntimeError("magnetic snapping needs macOS")
        import ApplicationServices as AS  # type: ignore[import-not-found]
        if not AS.AXIsProcessTrusted():
            raise RuntimeError("magnetic snapping needs the Accessibility permission")
        self.AS = AS
        self.system = AS.AXUIElementCreateSystemWide()
        try:
            AS.AXUIElementSetMessagingTimeout(self.system, 0.05)
        except Exception:  # noqa: BLE001
            pass
        self.pid = os.getpid()
        self.ring, self.interval = ring, interval
        self._point: Optional[Tuple[float, float]] = None
        self._targets: List[Rect] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="snap-targets", daemon=True)
        self._thread.start()

    # main thread ---------------------------------------------------------------------
    def request(self, x: float, y: float) -> None:
        with self._lock:
            self._point = (x, y)

    def targets(self) -> List[Rect]:
        with self._lock:
            return list(self._targets)

    def close(self) -> None:
        self._stop.set()

    # worker thread ---------------------------------------------------------------------
    def _loop(self) -> None:
        last = None
        while not self._stop.is_set():
            with self._lock:
                p = self._point
            if p is not None and p != last:
                last = p
                try:
                    found = self._lookup(p)
                except Exception:  # noqa: BLE001  (an app that misbehaves: try again later)
                    found = []
                with self._lock:
                    self._targets = found
            time.sleep(self.interval)

    def _lookup(self, p: Tuple[float, float]) -> List[Rect]:
        # Two rings left, right, up and down: the near one finds the target under the
        # cursor, the far one its neighbours. Live test 10: with one ring at 26 pt a menu bar
        # item (40 to 80 pt wide) never showed its neighbours, so the crowd rule never
        # applied and the cursor hopped from item to item.
        pts = [p] + [(p[0] + dx * r, p[1] + dy * r) for r in self.ring
                     for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        out: List[Rect] = []
        for q in pts:
            rect = self._clickable_at(q)
            if rect is not None and not any(_same(rect, o) for o in out):
                out.append(rect)
        return out

    def _attr(self, el, name):
        err, val = self.AS.AXUIElementCopyAttributeValue(el, name, None)
        return val if err == 0 else None

    def _frame(self, el) -> Optional[Rect]:
        AS = self.AS
        pos, size = self._attr(el, "AXPosition"), self._attr(el, "AXSize")
        if pos is None or size is None:
            return None
        pt_type = getattr(AS, "kAXValueCGPointType", getattr(AS, "kAXValueTypeCGPoint", 1))
        sz_type = getattr(AS, "kAXValueCGSizeType", getattr(AS, "kAXValueTypeCGSize", 2))
        ok1, pt = AS.AXValueGetValue(pos, pt_type, None)
        ok2, sz = AS.AXValueGetValue(size, sz_type, None)
        if not (ok1 and ok2) or sz.width < 4 or sz.height < 4:
            return None
        return float(pt.x), float(pt.y), float(sz.width), float(sz.height)

    def _clickable_at(self, q: Tuple[float, float]) -> Optional[Rect]:
        AS = self.AS
        err, el = AS.AXUIElementCopyElementAtPosition(self.system, float(q[0]), float(q[1]), None)
        if err != 0 or el is None:
            return None
        try:
            err, pid = AS.AXUIElementGetPid(el, None)
            if err == 0 and pid == self.pid:      # our own glow windows
                return None
        except Exception:  # noqa: BLE001
            pass
        for _ in range(4):                        # the element or one of its parents
            role = self._attr(el, "AXRole")
            if role in CLICKABLE_ROLES:
                return self._frame(el)
            if role in ("AXWindow", "AXApplication", "AXScrollArea", "AXWebArea", None):
                return None
            el = self._attr(el, "AXParent")
            if el is None:
                return None
        return None


def create_finder() -> Optional[AXTargetFinder]:
    try:
        return AXTargetFinder()
    except Exception as e:  # noqa: BLE001
        print(f"magnetic snapping off ({e})")
        return None
