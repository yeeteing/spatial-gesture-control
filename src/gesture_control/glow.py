"""On screen feedback for macOS: a glow at the cursor and a small status pill.

Decision 2026-12-12: the glow must feel instant. It reacts the moment the fingers start
closing, strengthens as they approach, and is full only while they actually touch (the
only moment that counts as a pinch). The click result (click, double click, right click,
grab, drop) is shown separately once it is decided. A resting hand that is not pointing
shows at most a faint hint.

Implementation: two small borderless, transparent, click through windows above all other
windows (pyobjc AppKit, which comes with pyobjc-framework-Quartz). The glow window is moved
to the cursor every frame. Nothing here reads or stores camera images.

`style()` turns a controller Glow into plain drawing numbers, so it is testable anywhere;
`GlowOverlay` needs macOS and is created through `create_overlay()`, which returns None
(and the caller shows the debug window instead) when AppKit is unavailable.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional, Tuple

GLOW_SIZE = 200          # glow window, points (square, centered on the cursor)
PILL_SIZE = (230, 30)    # status pill, top center
TARGET_PAD = 8           # highlight drawn this far around a snapped target

COLORS = {               # r, g, b (0..1)
    "approach": (0.35, 0.80, 1.00),   # cyan
    "hint": (0.70, 0.75, 0.80),       # grey
    "pinch": (1.00, 1.00, 1.00),      # white core with a cyan halo
    "grab": (1.00, 0.62, 0.20),       # orange
    "ready": (1.00, 0.85, 0.45),      # amber: a resting pinch, moving now drags (selects text)
    "result": (0.40, 1.00, 0.55),     # green
    "right click": (0.85, 0.55, 1.00),
}


@dataclass
class Style:
    visible: bool
    radius: float = 0.0          # ring radius, points
    alpha: float = 0.0
    filled: bool = False
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    halo: float = 0.0            # halo alpha (full pinch)
    dots: int = 0                # pinches counted in a double or triple pinch
    label: str = ""
    label_alpha: float = 0.0
    label_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)


def style(g) -> Style:
    """Drawing parameters for a controller Glow (see controller.Controller.glow)."""
    s = Style(visible=False)
    if g.result and g.result_age < 0.9:
        s.label = g.result.upper()
        s.label_alpha = 1.0 if g.result_age < 0.5 else max(0.0, 1.0 - (g.result_age - 0.5) / 0.4)
        s.label_color = COLORS["right click"] if g.result == "right click" else COLORS["result"]
        s.visible = True
    if g.state == "hidden" or (g.state == "hint" and g.level < 0.02):
        return s
    s.visible = True
    s.color = COLORS.get(g.state, COLORS["approach"])
    s.dots = g.count
    if g.state in ("pinch", "ready", "grab"):
        s.radius, s.alpha, s.filled, s.halo = 13.0, 0.95, True, 0.45
        return s
    # The ring closes in on the cursor as the fingers approach: 40 pt apart, 15 pt almost touching.
    s.radius = 40.0 - 25.0 * g.level
    s.alpha = (0.15 + 0.7 * g.level) if g.state == "approach" else min(0.15, g.level)
    return s


def create_overlay(screen_size: Tuple[float, float]) -> Optional["GlowOverlay"]:
    if sys.platform != "darwin":
        return None
    try:
        return GlowOverlay(screen_size)
    except Exception as e:  # noqa: BLE001  (any AppKit problem: fall back to the window)
        print(f"on screen glow unavailable ({e}); showing the debug window instead")
        return None


_VIEW_CLASSES = None


def _view_classes():
    """NSView subclasses, defined once per process (Objective C classes cannot be redefined)."""
    global _VIEW_CLASSES
    if _VIEW_CLASSES is not None:
        return _VIEW_CLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]
    from Foundation import NSMakeRect, NSMakePoint  # type: ignore[import-not-found]

    def rgba(c, a):
        return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(c[0], c[1], c[2], a)

    def oval(cx, cy, r):
        return AppKit.NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))

    class GlowView(AppKit.NSView):
        def initWithFrame_(self, frame):
            self = objc.super(GlowView, self).initWithFrame_(frame)
            if self is not None:
                self.s = Style(visible=False)
            return self

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFill(self.bounds())
            s = self.s
            if not s.visible:
                return
            b = self.bounds()
            cx, cy = b.size.width / 2, b.size.height / 2
            if s.radius > 0:
                if s.halo > 0:
                    for i in range(6):          # soft halo: stacked translucent discs
                        rgba(COLORS["approach"], s.halo / 6).set()
                        oval(cx, cy, s.radius + 4 + 5 * i).fill()
                if s.filled:
                    rgba(s.color, s.alpha).set()
                    oval(cx, cy, s.radius).fill()
                else:
                    rgba(s.color, s.alpha * 0.35).set()
                    oval(cx, cy, s.radius).fill()
                    path = oval(cx, cy, s.radius)
                    path.setLineWidth_(2.0 + 2.0 * s.alpha)
                    rgba(s.color, s.alpha).set()
                    path.stroke()
            for i in range(min(s.dots, 3)):    # pinch count of a double or triple pinch
                rgba(COLORS["approach"], 0.9).set()
                oval(cx - 12 + 12 * i, cy - 52, 4).fill()
            if s.label and s.label_alpha > 0:
                attrs = {
                    AppKit.NSFontAttributeName: AppKit.NSFont.boldSystemFontOfSize_(15),
                    AppKit.NSForegroundColorAttributeName: rgba(s.label_color, s.label_alpha),
                    AppKit.NSStrokeColorAttributeName: rgba((0, 0, 0), 0.6 * s.label_alpha),
                    AppKit.NSStrokeWidthAttributeName: -3.0,
                }
                text = AppKit.NSString.stringWithString_(s.label)
                size = text.sizeWithAttributes_(attrs)
                text.drawAtPoint_withAttributes_(NSMakePoint(cx - size.width / 2, cy + 46), attrs)

    class PillView(AppKit.NSView):
        def initWithFrame_(self, frame):
            self = objc.super(PillView, self).initWithFrame_(frame)
            if self is not None:
                self.text, self.color, self.progress = "", (0.5, 0.5, 0.5), 0.0
            return self

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFill(self.bounds())
            if not self.text:
                return
            b = self.bounds()
            w, h = b.size.width, b.size.height
            bg = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(b, h / 2, h / 2)
            rgba((0.08, 0.08, 0.1), 0.72).set()
            bg.fill()
            if self.progress > 0:
                bar = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    NSMakeRect(0, 0, w * self.progress, h), h / 2, h / 2)
                rgba(self.color, 0.35).set()
                bar.fill()
            rgba(self.color, 1.0).set()
            oval(16, h / 2, 5).fill()
            attrs = {AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_(13),
                     AppKit.NSForegroundColorAttributeName: rgba((1, 1, 1), 0.95)}
            AppKit.NSString.stringWithString_(self.text).drawAtPoint_withAttributes_(
                NSMakePoint(30, (h - 17) / 2), attrs)

    class TargetView(AppKit.NSView):
        """Highlight around the target the cursor snapped onto (magnetic snapping)."""
        def initWithFrame_(self, frame):
            self = objc.super(TargetView, self).initWithFrame_(frame)
            if self is not None:
                self.on = False
            return self

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            AppKit.NSColor.clearColor().set()
            AppKit.NSRectFill(self.bounds())
            if not self.on:
                return
            b = AppKit.NSInsetRect(self.bounds(), TARGET_PAD / 2, TARGET_PAD / 2)
            path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(b, 8, 8)
            rgba(COLORS["approach"], 0.12).set()
            path.fill()
            path.setLineWidth_(2.5)
            rgba(COLORS["approach"], 0.85).set()
            path.stroke()

    _VIEW_CLASSES = (GlowView, PillView, TargetView)
    return _VIEW_CLASSES


def pill_text(state: str, progress: float, live: bool, reason: str = "") -> Tuple[str, Tuple[float, float, float]]:
    """Status pill text and dot color for a controller state."""
    tag = "" if live else "  (dry run)"
    if reason == "too close" and state in ("paused", "deactivating"):
        return "Too close to the camera: move back" + tag, (1.0, 0.8, 0.3)
    if state == "stopped":
        return "Stopped: Ctrl Opt Cmd resumes" + tag, (1.0, 0.3, 0.3)
    if state == "active":
        return "Gesture control on" + tag, (0.3, 0.95, 0.45)
    if state == "paused":
        return "Paused: raise your hand to continue" + tag, (1.0, 0.8, 0.3)
    if state == "deactivating":
        return "Hand lowered: turning off" + tag, (1.0, 0.8, 0.3)
    if progress > 0:
        return "Hold the open palm..." + tag, (0.35, 0.8, 1.0)
    return "Open palm to start" + tag, (0.6, 0.6, 0.65)


class GlowOverlay:
    def __init__(self, screen_size: Tuple[float, float]):
        import AppKit  # type: ignore[import-not-found]
        from Foundation import NSMakeRect  # type: ignore[import-not-found]
        self.AppKit = AppKit
        self.app = AppKit.NSApplication.sharedApplication()
        # Accessory: no Dock icon and no menu bar of its own; never steals focus.
        self.app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        self.app.finishLaunching()
        GlowView, PillView, TargetView = _view_classes()
        screen = AppKit.NSScreen.mainScreen() or AppKit.NSScreen.screens()[0]
        self.frame = screen.frame()
        self.screen_size = screen_size
        self.glow_win, self.glow = self._window(NSMakeRect(0, 0, GLOW_SIZE, GLOW_SIZE), GlowView)
        pw, ph = PILL_SIZE
        top = self.frame.origin.y + self.frame.size.height
        x = self.frame.origin.x + (self.frame.size.width - pw) / 2
        self.pill_win, self.pill = self._window(NSMakeRect(x, top - ph - 34, pw, ph), PillView)
        self.target_win, self.target = self._window(NSMakeRect(0, 0, 10, 10), TargetView)
        self._last_target = None
        self._last_pill = None
        self._last_style = None
        self._last_pos = None
        self.glow_win.orderFrontRegardless()
        self.pill_win.orderFrontRegardless()
        self.target_win.orderFrontRegardless()

    def _window(self, rect, view_cls):
        AK = self.AppKit
        win = AK.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, AK.NSWindowStyleMaskBorderless, AK.NSBackingStoreBuffered, False)
        win.setOpaque_(False)
        win.setBackgroundColor_(AK.NSColor.clearColor())
        win.setHasShadow_(False)
        win.setIgnoresMouseEvents_(True)          # click through: never takes a click
        win.setLevel_(AK.NSScreenSaverWindowLevel)
        win.setCollectionBehavior_(
            AK.NSWindowCollectionBehaviorCanJoinAllSpaces | AK.NSWindowCollectionBehaviorStationary
            | AK.NSWindowCollectionBehaviorFullScreenAuxiliary | AK.NSWindowCollectionBehaviorIgnoresCycle)
        view = view_cls.alloc().initWithFrame_(((0, 0), (rect.size.width, rect.size.height)))
        try:   # redraw at the new size instead of stretching the old picture
            view.setLayerContentsRedrawPolicy_(AK.NSViewLayerContentsRedrawDuringViewResize)
        except Exception:  # noqa: BLE001
            pass
        win.setContentView_(view)
        return win, view

    def update(self, glow, state: str, progress: float, live: bool, reason: str = "") -> None:
        """Called once per camera frame. glow: controller.Glow; cursor in Quartz points
        (origin top left of the main screen)."""
        s = style(glow)
        sw, sh = self.screen_size
        # Quartz (top left origin) to Cocoa (bottom left origin) on the main screen.
        x = self.frame.origin.x + glow.x * self.frame.size.width / max(sw, 1)
        y = self.frame.origin.y + self.frame.size.height - glow.y * self.frame.size.height / max(sh, 1)
        pos = (round(x - GLOW_SIZE / 2), round(y - GLOW_SIZE / 2))
        if pos != self._last_pos:
            self.glow_win.setFrameOrigin_(pos)
            self._last_pos = pos
        if s != self._last_style:
            self.glow.s = s
            self.glow.setNeedsDisplay_(True)
            self._last_style = s
        tgt = glow.target if glow.state != "hidden" else None
        if tgt != self._last_target:
            # Live test 6: the Dock highlight looked distorted. Resizing a window stretches
            # its old picture until the next redraw (and Dock icons change size as the
            # cursor nears them), so the frame is resized and redrawn in the same step.
            self.target.on = tgt is not None
            if tgt is not None:
                tx, ty, tw, th = tgt
                kx, ky = self.frame.size.width / max(sw, 1), self.frame.size.height / max(sh, 1)
                x0 = self.frame.origin.x + tx * kx - TARGET_PAD
                y0 = self.frame.origin.y + self.frame.size.height - (ty + th) * ky - TARGET_PAD
                size = (tw * kx + 2 * TARGET_PAD, th * ky + 2 * TARGET_PAD)
                self.target.setFrame_(((0, 0), size))
                self.target_win.setFrame_display_(((x0, y0), size), True)
            else:
                self.target.setNeedsDisplay_(True)
                self.target.displayIfNeeded()
            self._last_target = tgt
        text, color = pill_text(state, progress, live, reason)
        key = (text, color, round(progress, 2))
        if key != self._last_pill:
            self.pill.text, self.pill.color, self.pill.progress = text, color, progress
            self.pill.setNeedsDisplay_(True)
            self._last_pill = key
        self.pump()

    def pump(self) -> None:
        """Let AppKit draw: handle pending events without waiting, then flush."""
        AK = self.AppKit
        from Foundation import NSDate  # type: ignore[import-not-found]
        while True:
            ev = self.app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                AK.NSEventMaskAny, NSDate.distantPast(), AK.NSDefaultRunLoopMode, True)
            if ev is None:
                break
            self.app.sendEvent_(ev)
        for w in (self.glow_win, self.pill_win, self.target_win):
            w.displayIfNeeded()
        try:
            from Quartz import CATransaction  # type: ignore[import-not-found]
            CATransaction.flush()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        for w in (self.glow_win, self.pill_win, self.target_win):
            try:
                w.orderOut_(None)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.pump()
        except Exception:  # noqa: BLE001
            pass

