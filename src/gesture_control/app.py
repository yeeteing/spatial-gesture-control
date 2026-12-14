"""Phase 1 application loop: capture, detect, track, visualize. No system actions."""
from __future__ import annotations

import time
from collections import Counter, deque
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .config import PROJECT_ROOT, AppConfig
from .hand import RawHand
from .overlay import Stats, render
from .poses import Pose
from .recorder import LandmarkRecorder
from .tracking import HandTracker, TrackedHand

STILL_SPEED = 0.05  # palm speed (frame widths per second) below which a hand counts as still

# A step yields (ok, frame or None, timestamp, raw hands, inference ms)
Step = Tuple[bool, Optional[np.ndarray], float, List[RawHand], float]


class Summary:
    def __init__(self):
        self.frames = 0
        self.frames_with_hands = 0
        self.pose_frames: Counter = Counter()
        self.infer_ms: List[float] = []
        self.jitter_raw: List[float] = []
        self.jitter_smooth: List[float] = []
        self.render_ms: List[float] = []
        self.interval_ms: List[float] = []
        self.actions = 0
        self.start = time.monotonic()

    def add(self, hands: List[TrackedHand], infer_ms: float, width: int) -> None:
        self.frames += 1
        self.infer_ms.append(infer_ms)
        if hands:
            self.frames_with_hands += 1
        for h in hands:
            self.pose_frames[h.pose.value] += 1
            # Jitter only means something while the hand is held still: during deliberate
            # movement the second difference measures acceleration, not noise.
            if h.age > 5 and h.speed < STILL_SPEED:
                self.jitter_raw.append(h.jitter_raw * width)
                self.jitter_smooth.append(h.jitter_smooth * width)

    def report(self) -> str:
        wall = time.monotonic() - self.start
        lines = [
            f"frames processed     {self.frames}",
            f"frames with hands    {self.frames_with_hands}",
            f"wall clock fps       {self.frames / wall if wall > 0 else 0:.1f}",
        ]
        if self.infer_ms:
            lines.append(f"inference ms         mean {np.mean(self.infer_ms):.1f}  p95 {np.percentile(self.infer_ms, 95):.1f}")
        if self.interval_ms and self.render_ms:
            iv, inf, ren = np.median(self.interval_ms), np.median(self.infer_ms), np.median(self.render_ms)
            lines.append(f"frame time ms        {iv:.1f} = inference {inf:.1f} + drawing {ren:.1f}"
                         f" + camera wait/other {max(iv - inf - ren, 0):.1f}  (medians)")
        if self.jitter_raw:
            lines.append(f"jitter px (still)    raw {np.median(self.jitter_raw):.2f}  smoothed {np.median(self.jitter_smooth):.2f}"
                         f" (median over {len(self.jitter_raw)} still hand frames)")
        if self.pose_frames:
            lines.append("pose frames          " + ", ".join(f"{k}={v}" for k, v in self.pose_frames.most_common()))
        if self.actions:
            lines.append(f"control actions      {self.actions} (clicks, grabs, activations)")
        return "\n".join(lines)


def show(window: str, img: np.ndarray, width: int) -> None:
    """Display at a fixed width: pushing full size frames to a Retina window is slow."""
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
    cv2.imshow(window, img)


def run(cfg: AppConfig, steps: Iterable[Step], source_name: str, *, show_window: bool = True,
        recorder: Optional[LandmarkRecorder] = None, save_last: Optional[Path] = None,
        on_frame: Optional[Callable[[List[TrackedHand], float], None]] = None,
        blank_size: Tuple[int, int] = (1280, 720), output=None, overlay=None,
        finder=None) -> Summary:
    """Main loop. With `output` (a mouse.DryRunOutput or QuartzOutput) Phase 2 control runs.
    With `overlay` (glow.GlowOverlay) the on screen glow and status pill are drawn; without
    the debug window, state changes are also printed to the terminal."""
    tracker = HandTracker(cfg)
    stats = Stats(source=source_name, recording=recorder is not None, show_help=True)
    controller = None
    hotkey_was_down = False
    flash_text, flash_until = "", 0.0
    if output is not None:
        from .controller import Controller
        sw, sh = output.screen_size()
        controller = Controller(cfg, screen=(sw, sh), cursor=output.cursor() or (sw / 2, sh / 2))
        stats.control_mode = "live" if output.live else "dry_run"
        if finder is not None:     # magnetic snapping (snap.AXTargetFinder looks up the targets)
            from .snap import Snapper
            c = cfg.control
            controller.snapper = Snapper(c.snap_radius, c.snap_release, tuple(c.snap_max_size), int(c.snap_crowd))
    summary = Summary()
    frame_times: deque = deque(maxlen=30)
    last_vis = None
    last_loop = None
    window = cfg.debug.window_name
    if show_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        for ok, frame, t, raw, infer_ms in steps:
            if not ok:
                break
            if frame is None:  # replay without video: draw on a dark canvas
                frame = np.full((blank_size[1], blank_size[0], 3), 18, np.uint8)
            hands = tracker.update(raw, t)
            if recorder is not None:
                recorder.write(t, raw, (frame.shape[1], frame.shape[0]))
            summary.add(hands, infer_ms, frame.shape[1])
            if controller is not None:
                acts = []
                down = output.hotkey_down()
                if down and not hotkey_was_down:
                    acts += controller.resume() if controller.state.value == "stopped" else controller.emergency_stop()
                hotkey_was_down = down
                real = output.cursor()
                if real is not None:      # follow the real cursor (the trackpad may have moved it)
                    controller.cursor = real
                if finder is not None:
                    controller.snapper.set_targets(finder.targets())
                acts += controller.update(hands, t)
                if finder is not None:
                    finder.request(*(controller.raw_cursor or controller.cursor))
                output.perform(acts)
                summary.actions += sum(a.kind not in ("move", "drag") for a in acts)
                stats.control_state = controller.state.value
                stats.control_progress = controller.progress(t)
                stats.control_hint = controller.phase_hint(t)
                stats.control_hand_id = controller.control_id
                stats.control_ring = controller.grab_progress(t)
                names = {"click": "CLICK", "right_click": "RIGHT CLICK", "down": "GRAB", "up": "DROP"}
                for a in acts:
                    if a.kind in names:
                        flash_text = "DOUBLE CLICK" if a.kind == "click" and a.count == 2 else names[a.kind]
                        flash_until = time.monotonic() + 0.6
                if flash_until and time.monotonic() > flash_until:
                    flash_text, flash_until = "", 0.0
                stats.control_flash = flash_text
                stats.control_log = list(controller.log)
                if overlay is not None:
                    overlay.update(controller.glow(t), controller.state.value, controller.progress(t)
                                   if controller.state.value == "inactive" else 0.0, output.live,
                                   controller.pause_reason)
                if not show_window:
                    for a in acts:
                        if a.kind in ("activate", "deactivate", "stop", "resume"):
                            print(f"{time.strftime('%H:%M:%S')}  {a}")
            if on_frame:
                on_frame(hands, t)

            frame_times.append(time.monotonic())
            if len(frame_times) > 1:
                stats.fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)
            stats.infer_ms = infer_ms
            r0 = time.perf_counter()
            if show_window or save_last is not None:
                last_vis = render(frame, hands, stats, cfg)

            if show_window:
                show(window, last_vis, cfg.debug.display_width)
                key = cv2.waitKey(1) & 0xFF
                while True:
                    if key in (ord("q"), 27):
                        return summary
                    if key == ord("h"):
                        stats.show_help = not stats.show_help
                    elif key == ord("k"):
                        stats.show_skeleton = not stats.show_skeleton
                    elif key == ord("s"):
                        snap = PROJECT_ROOT / "recordings" / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                        snap.parent.mkdir(exist_ok=True)
                        cv2.imwrite(str(snap), last_vis)
                        print(f"saved {snap}")
                    elif key == ord(" "):
                        stats.paused = not stats.paused
                    elif key == ord("x") and controller is not None:
                        output.perform(controller.resume() if controller.state.value == "stopped"
                                       else controller.emergency_stop())
                        stats.control_state = controller.state.value
                    if not stats.paused:
                        break
                    show(window, render(frame, hands, stats, cfg), cfg.debug.display_width)
                    key = cv2.waitKey(50) & 0xFF
                # Closing the window with the red button also quits.
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return summary
            now = time.perf_counter()
            summary.render_ms.append((now - r0) * 1000)
            if last_loop is not None:
                summary.interval_ms.append((now - last_loop) * 1000)
            last_loop = now
    except KeyboardInterrupt:
        pass
    finally:
        if controller is not None:
            output.perform(controller._release_all())   # never leave the mouse button down
            output.close()
        if overlay is not None:
            overlay.close()
        if finder is not None:
            finder.close()
        if save_last is not None and last_vis is not None:
            Path(save_last).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_last), last_vis)
        if show_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
    return summary


def detector_steps(source, detector, max_frames: Optional[int] = None):
    """Yield steps by running the detector on each frame of a FrameSource."""
    n = 0
    while max_frames is None or n < max_frames:
        ok, frame, t = source.read()
        if not ok:
            yield False, None, t, [], 0.0
            return
        t0 = time.perf_counter()
        raw = detector.detect(frame, int(t * 1000))
        yield True, frame, t, raw, (time.perf_counter() - t0) * 1000
        n += 1


def replay_steps(path: Path, realtime: bool = False):
    from .recorder import read_recording
    start_wall, start_t = None, None
    for t, size, hands in read_recording(path):
        if realtime:
            if start_wall is None:
                start_wall, start_t = time.monotonic(), t
            delay = (t - start_t) - (time.monotonic() - start_wall)
            if delay > 0:
                time.sleep(delay)
        yield True, None, t, hands, 0.0
