"""Output backends for controller Actions.

DryRunOutput only remembers what it would do (shown on the HUD). QuartzOutput posts real
mouse events on macOS through Quartz (pyobjc-framework-Quartz), which needs Accessibility
permission for the app running Python (Terminal). Without it macOS silently drops the
events, so QuartzOutput checks first and refuses to start.
"""
from __future__ import annotations

import sys
from typing import List, Optional, Tuple

from .controller import Action

ACCESSIBILITY_HELP = """\
Live mode needs Accessibility permission for your terminal app.
  1. Open System Settings > Privacy & Security > Accessibility.
  2. Turn on Terminal (add it with + if it is missing).
  3. Quit Terminal completely (Cmd+Q), open it again, and rerun.
Running in dry run mode instead (nothing is clicked)."""

MODIFIERS = {"ctrl": "kCGEventFlagMaskControl", "alt": "kCGEventFlagMaskAlternate",
             "option": "kCGEventFlagMaskAlternate", "cmd": "kCGEventFlagMaskCommand",
             "shift": "kCGEventFlagMaskShift"}


def _main_screen() -> Optional[Tuple[float, float]]:
    """Main display size in points on macOS (so a dry run glow lands where it would click)."""
    if sys.platform != "darwin":
        return None
    try:
        import Quartz  # type: ignore[import-not-found]
        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        return float(b.size.width), float(b.size.height)
    except Exception:  # noqa: BLE001
        return None


class DryRunOutput:
    live = False

    def __init__(self, screen: Optional[Tuple[float, float]] = None):
        self._screen = screen or _main_screen() or (1470.0, 956.0)
        self.count = 0

    def screen_size(self) -> Tuple[float, float]:
        return self._screen

    def cursor(self) -> Optional[Tuple[float, float]]:
        return None

    def perform(self, actions: List[Action]) -> None:
        self.count += sum(a.kind not in ("move", "drag") for a in actions)

    def hotkey_down(self) -> bool:
        return False

    def close(self) -> None:
        pass


class QuartzOutput:
    live = True

    def __init__(self, hotkey: str = "ctrl+alt+cmd", prompt: bool = True):
        if sys.platform != "darwin":
            raise RuntimeError("live mode works on macOS only")
        try:
            import Quartz  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError("pyobjc is missing: run scripts/setup_mac.sh again") from e
        self.Q = Quartz
        if not self._trusted(prompt):
            raise RuntimeError(ACCESSIBILITY_HELP)
        self._mask = 0
        for name in hotkey.lower().replace(" ", "").split("+"):
            if name not in MODIFIERS:
                raise RuntimeError(f"unknown key '{name}' in emergency_hotkey (use {', '.join(MODIFIERS)})")
            self._mask |= getattr(Quartz, MODIFIERS[name])
        self.down = False
        self.count = 0

    @staticmethod
    def _trusted(prompt: bool) -> bool:
        try:
            from ApplicationServices import (  # type: ignore[import-not-found]
                AXIsProcessTrusted, AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt)
        except ImportError:
            return True  # cannot check; events will simply be dropped if not allowed
        if AXIsProcessTrusted():
            return True
        if prompt:
            AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        return False

    def screen_size(self) -> Tuple[float, float]:
        b = self.Q.CGDisplayBounds(self.Q.CGMainDisplayID())
        return float(b.size.width), float(b.size.height)

    def cursor(self) -> Optional[Tuple[float, float]]:
        p = self.Q.CGEventGetLocation(self.Q.CGEventCreate(None))
        return float(p.x), float(p.y)

    def hotkey_down(self) -> bool:
        flags = self.Q.CGEventSourceFlagsState(self.Q.kCGEventSourceStateCombinedSessionState)
        return (flags & self._mask) == self._mask

    def _post(self, kind, x: float, y: float, button, clicks: int = 1) -> None:
        Q = self.Q
        ev = Q.CGEventCreateMouseEvent(None, kind, (x, y), button)
        Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventClickState, clicks)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def perform(self, actions: List[Action]) -> None:
        Q = self.Q
        L, R = Q.kCGMouseButtonLeft, Q.kCGMouseButtonRight
        for a in actions:
            if a.kind == "move":
                self._post(Q.kCGEventMouseMoved, a.x, a.y, L)
            elif a.kind == "drag":
                self._post(Q.kCGEventLeftMouseDragged, a.x, a.y, L)
            elif a.kind == "down":
                self._post(Q.kCGEventLeftMouseDown, a.x, a.y, L)
                self.down = True
            elif a.kind == "up":
                self._post(Q.kCGEventLeftMouseUp, a.x, a.y, L)
                self.down = False
            elif a.kind == "click":
                if a.count == 2:  # a double click is down/up, then down/up with click state 2
                    self._post(Q.kCGEventLeftMouseDown, a.x, a.y, L, 2)
                    self._post(Q.kCGEventLeftMouseUp, a.x, a.y, L, 2)
                else:
                    self._post(Q.kCGEventLeftMouseDown, a.x, a.y, L, 1)
                    self._post(Q.kCGEventLeftMouseUp, a.x, a.y, L, 1)
            elif a.kind == "right_click":
                self._post(Q.kCGEventRightMouseDown, a.x, a.y, R)
                self._post(Q.kCGEventRightMouseUp, a.x, a.y, R)
            if a.kind not in ("move", "drag"):
                self.count += 1

    def close(self) -> None:
        if self.down:  # never leave the button held down
            x, y = self.cursor() or (0.0, 0.0)
            self._post(self.Q.kCGEventLeftMouseUp, x, y, self.Q.kCGMouseButtonLeft)
            self.down = False
