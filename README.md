# Spatial Gesture Control for macOS

Control a Mac with natural hand gestures, using the built in camera. The long term goal is
a spatial interface for the JARVIS assistant (projectors, voice, several cameras), but this
code base stays independent of those parts.

**Current stage: Phase 1, hand tracking (observe only).** The app sees and understands your
hands but never moves the cursor or sends input.

All processing is local. No frames leave the Mac, and recordings store landmark numbers,
never images.

## Quick start (macOS)

```bash
cd spatial-gesture-control
./scripts/inspect_mac.sh      # read only report of your Mac (saved to reports/)
./scripts/setup_mac.sh        # creates .venv and installs Python packages there
./run.sh --doctor             # checks packages, model and camera
./run.sh --list-cameras       # optional: list camera indices (saves no images)
./run.sh --calibrate          # guided 45 s calibration for your hands (follow the prompts)
./run.sh                      # opens the hand tracking debugger
```

The first camera access makes macOS ask whether your terminal app (Terminal, iTerm,
VS Code...) may use the camera. Click **Allow**. If you denied it before, turn it on in
System Settings > Privacy & Security > Camera, then quit and reopen the terminal.

Keys in the debugger window: `q` or `Esc` quit, `space` pause, `k` skeleton on/off,
`s` save snapshot, `h` help. `Ctrl+C` in the terminal also quits.

## What the debugger shows

* Hand skeleton. Finger colors: cyan = extended, amber = partly bent, grey = curled.
* Label per hand: id, left/right, recognized pose and confidence.
* Glowing dot on the index fingertip while pointing (a preview of the Phase 2 cursor; it is
  drawn in the window only).
* Per hand panel: finger states and bend angles, pinch distance bars with their on/off
  thresholds, palm facing (palm/back/side), pointing direction, speed, and fingertip jitter
  before and after smoothing.
* Top bar: frames per second, model inference time, number of hands.

Poses recognized in Phase 1: `POINT`, `PINCH`, `PINCH x2 (secondary)`, `OPEN PALM`, `FIST`.

## Command line

```
./run.sh [--camera N | --video FILE | --image FILE | --replay FILE.jsonl]
         [--record FILE.jsonl] [--headless] [--frames N] [--save-last out.png]
         [--config extra.toml] [--doctor]
```

## Configuration

`config/default.toml` documents every threshold. Copy what you want to change into
`config/local.toml` (not tracked), for example:

```toml
[pose]
pinch_on_ratio = 0.27
[smoothing]
min_cutoff = 0.8
```

Distance thresholds are ratios of palm size, so they hold at any camera distance.

## Architecture

```
sources.py    camera / video / image input        (later: external, network, multi camera)
detector.py   MediaPipe HandLandmarker, on device  -> RawHand (21 landmarks, 2D + 3D)
features.py   finger bends, pinch ratios, palm normal, direction (scale invariant)
poses.py      pose rules + pinch hysteresis + temporal stabilizer
tracking.py   hand identity across frames, One Euro smoothing, velocity, jitter metric
overlay.py    debug HUD
recorder.py   landmark recording and replay
app.py        main loop          __main__.py  command line
```

Planned layers: `gestures/` (dynamic gestures: clicks, holds, swipes, zoom), `actions/`
(macOS Quartz events behind a safety gate), `status/` (top center indicator), `profiles/`
(per app mappings, e.g. Blender).

## Project documents

* `docs/REQUIREMENTS.md`  Notion requirements mapped to phases, plus open questions
* `docs/TESTING.md`       automated tests, replay, manual checklist
* `DEVLOG.md`             development log

## Roadmap

1. Phase 1: hand recognition and visual debugger (current)
2. Phase 2: cursor, click, double click, secondary click, grab and drag; emergency stop
3. Phase 3: one palm swipes (page navigation, scroll)
4. Phase 4: two palm swipes (desktops, Mission Control, App Exposé) and zoom
5. Phase 5: activation and deactivation with the top center status indicator
