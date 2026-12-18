# Spatial Gesture Control for macOS

Control a Mac with natural hand gestures, using the built in camera. The long term goal is
a spatial interface for the JARVIS assistant (projectors, voice, several cameras), but this
code base stays independent of those parts.

**Current stage: Phase 2, cursor and clicks.** By default the app runs in *dry run*: it shows
on the HUD what it would click, without touching the mouse. `./run.sh --live` controls the
real mouse (needs Accessibility permission for Terminal).

All processing is local. No frames leave the Mac, and recordings store landmark numbers,
never images.

## Demo

<!-- Replace this with the clip: drop the file in docs/media/ and reference it here.
     Keep it under about 10 seconds: activate, move the cursor, click, double click. -->

_Demo clip to be added._

## Requirements

macOS, Python 3.11 or newer (developed and tested on 3.13), and the built in camera.
Mouse output uses Quartz, so macOS is the only supported platform today; the gesture
logic itself has no platform specific code.

## Quick start (macOS)

```bash
cd spatial-gesture-control
./scripts/inspect_mac.sh      # read only report of your Mac (saved to reports/)
./scripts/setup_mac.sh        # creates .venv and installs Python packages there
./run.sh --doctor             # checks packages, model and camera
./run.sh --list-cameras       # optional: list camera indices (saves no images)
./run.sh --calibrate          # guided 45 s calibration for your hands (follow the prompts)
./run.sh                      # debugger + Phase 2 in dry run (nothing is clicked)
./run.sh --live               # Phase 2 controls the real mouse
```

### One click start from the Dock

Run this once on the Mac:

```bash
./scripts/make_launcher.sh
```

It creates `~/Applications/Spatial Gesture Control.app`; drag it into the Dock. Clicking it
opens Apple Terminal and runs `launch.command`, which pulls the latest version from GitHub
(fast forward only, it never overwrites local changes), refreshes `.venv` when the
requirements changed, and starts `./run.sh --live`. Because everything still runs inside
Terminal, the camera and Accessibility permissions Terminal already has keep working.
Quit with Control + C in that window; the emergency stop is Control + Option + Command.
You can also double click `launch.command` in Finder.

If you forked this repository, note that the launcher pulls from whatever `origin` your
clone points at, so a fork updates itself from your own fork, not from upstream.

The same script also creates **Spatial Gesture Control (test).app**. It runs the newest
`test/...` branch instead of main, so you can try a change before it goes into main; when
you quit, it switches the folder back to main (recordings are pushed from there). If
there is no test branch it runs main. Run `./scripts/make_launcher.sh` again once to get
the test app.

### Phase 2 gestures

| Gesture | Action |
|---|---|
| Open palm facing the camera, held still 0.7 s | activate (status turns ACTIVE) |
| Point with the index finger | the cursor goes where your fingertip is in the camera view (view edges = screen edges) |
| Quick pinch (thumb and index tips) and release | click |
| Two pinches (up to 1 s apart) | double click |
| Pinch, rest a moment (0.2 s), move the hand, release | drag and drop (a pinch held still is always a click; moving straight away, such as dropping the hand, stays a click) |
| Three pinches (up to 1 s apart) | secondary click |
| Lower your hand | pause (a held drag is dropped); raise it and point to continue at once, no palm hold. Control stays on until Control + Option + Command (`lower_hand = "off"` restores turning off after 1.5 s) |
| Hold Control + Option + Command, or `x` in the window | emergency stop (again to resume) |

### On screen feedback

The finished product shows no window. Feedback is drawn over everything, click through:
* **Glow at the cursor:** a ring appears the moment thumb and index start closing and closes
  in as they approach; it becomes a solid dot only when they touch (the only moment that
  counts as a pinch). Dots below it count the pinches of a double or triple pinch. The
  result (CLICK, DOUBLE CLICK, RIGHT CLICK, GRAB, DROP) appears separately once decided.
  A resting hand that is not pointing shows at most a faint grey ring.
* **Magnetic snapping:** near an icon, button, folder, link or list row the cursor snaps onto
  it and a blue frame highlights it, so hand shake does not matter (uses the macOS
  accessibility information; `snap = false` in `[control]` turns it off).
* **Status pill** at the top center: how to start, on, turning off, stopped.

`--debug` also shows the debug window (camera view, skeleton, poses and the action log).
Without the glow (not macOS, or `glow = false`) the window is shown as before.

Pointing and pinching are measured from the 3D hand model, so they also work with the index
pointing at the camera (see DEVLOG, hand angle test).

A pinch only counts when the fingers close quickly from apart, so a relaxed hand resting the
thumb on the index never clicks. The first live run makes macOS ask for Accessibility
permission: System Settings > Privacy & Security > Accessibility > Terminal on, then quit and
reopen Terminal.

The first camera access makes macOS ask whether your terminal app (Terminal, iTerm,
VS Code...) may use the camera. Click **Allow**. If you denied it before, turn it on in
System Settings > Privacy & Security > Camera, then quit and reopen the terminal.

Keys in the debugger window: `q` or `Esc` quit, `space` pause, `k` skeleton on/off,
`s` save snapshot, `x` emergency stop or resume, `h` help. `Ctrl+C` in the terminal also quits.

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
         [--config extra.toml] [--doctor] [--live | --dry-run | --observe]
         [--calibrate] [--analyze-calibration FILE.jsonl] [--analyze FILE.jsonl]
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
controller.py Phase 2 state machine: activation, cursor, clicks, grab (pure logic, tested)
mouse.py      output: dry run, or Quartz mouse events (live)
calibrate.py  guided calibration
overlay.py    debug HUD and status indicator
recorder.py   landmark recording and replay
app.py        main loop          __main__.py  command line
```

Planned: swipes and zoom (Phases 3 and 4), an on screen status indicator and cursor glow
as a transparent macOS overlay (Phase 5), per app profiles (e.g. Blender).

## Project documents

* `docs/REQUIREMENTS.md`  Notion requirements mapped to phases, plus open questions
* `docs/TESTING.md`       automated tests, replay, manual checklist
* `DEVLOG.md`             development log

## Roadmap

1. Phase 1: hand recognition and visual debugger (done)
2. Phase 2: cursor, click, double click, secondary click, grab and drag; emergency stop (current)
3. Phase 3: one palm swipes (page navigation, scroll)
4. Phase 4: two palm swipes (desktops, Mission Control, App Exposé) and zoom
5. Phase 5: activation and deactivation with the top center status indicator

## Contributing

See `CONTRIBUTING.md`. The logic tests run anywhere with numpy and pytest, no camera and
no macOS needed:

```bash
python -m pytest -q
```

## License

MIT. See `LICENSE`.
