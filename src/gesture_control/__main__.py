"""Command line entry point:  python -m gesture_control [options]"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

from .config import load_config

# MediaPipe/LiteRT print INFO lines and a harmless "engine already exists" error on start.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="gesture_control",
        description="Spatial Gesture Control, Phase 1: hand tracking with a visual debugger. "
                    "Observes only; never moves the cursor or sends input.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, help="camera index (default from config, 0 = built in)")
    src.add_argument("--video", type=Path, help="run on a video file instead of the camera")
    src.add_argument("--image", type=Path, help="run on a still image (repeated --frames times)")
    src.add_argument("--replay", type=Path, help="replay a landmark recording (.jsonl), no camera or model")
    p.add_argument("--config", type=Path, help="extra TOML config file to apply on top of the defaults")
    p.add_argument("--record", type=Path, help="record landmarks (no images) to this .jsonl file")
    p.add_argument("--headless", action="store_true", help="no window; print a summary at the end")
    p.add_argument("--frames", type=int, default=None, help="stop after N frames")
    p.add_argument("--save-last", type=Path, help="save the last annotated frame as an image")
    p.add_argument("--mirror", action="store_true", help="mirror video/image input (camera mirrors by config)")
    p.add_argument("--doctor", action="store_true", help="check dependencies, model and camera, then exit")
    p.add_argument("--list-cameras", action="store_true",
                   help="list working camera indices and their resolution (saves no images)")
    p.add_argument("--snapshots", action="store_true",
                   help="with --list-cameras: also save one still per camera to reports/ (opt in; stays local)")
    p.add_argument("--live", action="store_true",
                   help="Phase 2: control the real mouse (needs Accessibility permission for Terminal)")
    p.add_argument("--dry-run", action="store_true",
                   help="Phase 2: show what would be clicked on the HUD, without touching the mouse")
    p.add_argument("--debug", action="store_true",
                   help="also show the debug window (camera view, poses, action log); by default "
                        "control runs with the on screen glow only")
    p.add_argument("--observe", action="store_true", help="Phase 1 only: no control logic at all")
    p.add_argument("--calibrate", action="store_true",
                   help="guided calibration: follow the on screen prompts (about 45 s); writes config/calibration.toml")
    p.add_argument("--analyze-calibration", type=Path, metavar="FILE.jsonl",
                   help="re-analyze a saved calibration recording and rewrite config/calibration.toml")
    p.add_argument("--analyze", type=Path, metavar="FILE.jsonl",
                   help="print a text summary of a landmark recording (numbers only, safe to share)")
    return p.parse_args(argv)


def doctor(cfg) -> int:
    ok = True
    print(f"python       {sys.version.split()[0]}  ({platform.machine()}, {platform.platform()})")
    for mod in ("numpy", "cv2", "mediapipe"):
        try:
            m = __import__(mod)
            print(f"{mod:12} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{mod:12} MISSING ({e})")
    model = cfg.resolve(cfg.tracker.model_path)
    print(f"model        {'found' if model.exists() else 'MISSING'}  {model}")
    ok &= model.exists()
    try:
        from .sources import CameraSource
        cam = CameraSource(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps, cfg.camera.mirror)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:  # warm up: exposure and frame rate settle first
            cam.read()
        t0, n = time.monotonic(), 0
        while time.monotonic() - t0 < 3.0:
            n += cam.read()[0]
        fps = n / 3.0
        print(f"camera {cfg.camera.index}     OK  {cam.resolution[0]}x{cam.resolution[1]}  {fps:.0f} fps")
        if fps < 24:
            print("             low frame rate: macOS lowers the camera frame rate in dim light to expose"
                  " longer.\n             Add light in front of you (a desk lamp is enough) and run --doctor again.")
        if sys.platform == "darwin":
            print("             (if a nearby iPhone is used as a Continuity Camera, index 0 may be the phone;"
                  " run --list-cameras to check)")
        cam.close()
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"camera       FAILED: {e}")
    if ok and model.exists():
        import numpy as np
        from .detector import MediaPipeHandDetector
        import copy
        frame = np.zeros((720, 1280, 3), np.uint8)
        for want in ("cpu", "gpu"):
            tcfg = copy.copy(cfg.tracker)
            tcfg.delegate = want
            det = MediaPipeHandDetector(tcfg, model, video=True)
            if det.delegate != want:
                print(f"inference    {want}: not available")
                det.close()
                continue
            det.detect(frame, 0)
            t0 = time.perf_counter()
            for i in range(1, 31):
                det.detect(frame, i * 33)
            print(f"inference    {want}: {(time.perf_counter() - t0) / 30 * 1000:.1f} ms per frame"
                  f" (no hand in view: full image search, the slowest case)")
            det.close()
        print(f"             configured delegate: {cfg.tracker.delegate}  (set [tracker] delegate in config/local.toml)")
    print("\nRESULT:", "all checks passed" if ok else "some checks failed (see above)")
    return 0 if ok else 1


def main(argv=None) -> int:
    args = _parse(argv)
    cfg = load_config(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera
    if args.doctor:
        return doctor(cfg)
    if args.analyze_calibration or args.calibrate:
        # Start from the defaults, not from the previous calibration result.
        cfg = load_config(args.config, include_calibration=False)
        if args.camera is not None:
            cfg.camera.index = args.camera
    if args.analyze_calibration:
        from .calibrate import analyze_calibration, load_samples, write_calibration
        report, sugg = analyze_calibration(load_samples(args.analyze_calibration), cfg)
        write_calibration(sugg)
        print(report)
        return 0
    if args.calibrate:
        from .calibrate import run_calibration
        from .detector import MediaPipeHandDetector
        from .sources import CameraSource
        c = cfg.camera
        try:
            source = CameraSource(c.index, c.width, c.height, c.fps, c.mirror)
        except RuntimeError as e:
            print(e, file=sys.stderr)
            return 1
        detector = MediaPipeHandDetector(cfg.tracker, cfg.resolve(cfg.tracker.model_path), video=True)
        print("Calibration: follow the prompts at the bottom of the window. q cancels.")
        try:
            print(run_calibration(cfg, source, detector, show_window=not args.headless))
        finally:
            detector.close()
            source.close()
        return 0
    if args.analyze:
        from .analyze import analyze
        print(analyze(args.analyze, cfg))
        return 0
    if args.list_cameras:
        from .config import PROJECT_ROOT
        from .sources import probe_cameras
        cams = probe_cameras(snapshot_dir=PROJECT_ROOT / "reports" if args.snapshots else None)
        if not cams:
            print("No camera could be opened. Check camera permission for your terminal app.")
            return 1
        for c in cams:
            res = "x".join(map(str, c["resolution"])) if c["resolution"] else "no frames"
            print(f"camera {c['index']}: {res}   {c['snapshot'] or ''}")
        print("\nTo use another camera, set it in config/local.toml:\n  [camera]\n  index = N")
        return 0

    from . import app
    show = cfg.debug.show_window and not args.headless
    recorder = None
    if args.record:
        from .recorder import LandmarkRecorder
        recorder = LandmarkRecorder(args.record)

    detector = source = None
    try:
        if args.replay:
            steps = app.replay_steps(args.replay, realtime=show)
            if args.frames:
                import itertools
                steps = itertools.islice(steps, args.frames)
            name = f"replay {args.replay.name}"
        else:
            from .detector import MediaPipeHandDetector, ModelMissingError
            from .sources import CameraSource, ImageSource, VideoFileSource
            if args.video:
                source = VideoFileSource(args.video, mirror=args.mirror)
            elif args.image:
                source = ImageSource(args.image, frames=args.frames or 1, mirror=args.mirror)
            else:
                c = cfg.camera
                source = CameraSource(c.index, c.width, c.height, c.fps, c.mirror)
                print(f"camera {c.index} opened at {source.resolution[0]}x{source.resolution[1]}")
            try:
                detector = MediaPipeHandDetector(cfg.tracker, cfg.resolve(cfg.tracker.model_path), video=True)
            except ModelMissingError as e:
                print(e, file=sys.stderr)
                return 2
            steps = app.detector_steps(source, detector, args.frames)
            name = source.name
        output = None
        mode = "off" if args.observe else "live" if args.live else "dry_run" if args.dry_run else cfg.control.mode
        if args.replay and mode == "live":
            print("Replays never control the mouse: using dry run.")
            mode = "dry_run"
        if mode == "live":
            from .mouse import QuartzOutput
            try:
                output = QuartzOutput(cfg.control.emergency_hotkey)
            except RuntimeError as e:
                print(e, file=sys.stderr)
                mode = "dry_run"
        if mode == "dry_run":
            from .mouse import DryRunOutput
            output = DryRunOutput()
        overlay = None
        if output is not None and not args.replay and not args.headless and cfg.control.glow:
            from .glow import create_overlay
            overlay = create_overlay(output.screen_size())
            if overlay is not None and not args.debug:
                show = False      # the glow is the feedback; the debug window only with --debug
        finder = None
        if output is not None and not args.replay and cfg.control.snap and cfg.control.cursor_mode == "absolute":
            from .snap import create_finder
            finder = create_finder()
        if mode == "live":
            print("LIVE: gestures control the mouse. Emergency stop: hold "
                  f"{cfg.control.emergency_hotkey.replace('+', ' + ')}" + (" (or press x in the window)." if show else "."))
        elif mode == "dry_run":
            print("DRY RUN: nothing is clicked; the glow shows what would happen. Use --live to control the mouse.")
        print("Hold an open palm still to activate. "
              + ("Press q or Esc in the window (or Ctrl+C here) to quit." if show else
                 "Quit with Ctrl+C here. Add --debug for the debug window."))
        summary = app.run(cfg, steps, name, show_window=show, recorder=recorder, save_last=args.save_last,
                          output=output, overlay=overlay, finder=finder)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 1
    finally:
        if detector:
            detector.close()
        if source:
            source.close()
        if recorder:
            recorder.close()
            print(f"recorded {recorder.frames} frames of landmarks to {recorder.path}")
    print("\n--- session summary ---")
    print(summary.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
