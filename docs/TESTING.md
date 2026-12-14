# Testing

## 1. Automated tests (no camera needed)

```bash
source .venv/bin/activate
python -m pytest -q
```

They use a synthetic hand generator (`tests/synth.py`) to check pose rules, orientation,
scale invariance, pinch hysteresis, temporal stabilization, multi hand identity, velocity,
smoothing, recording/replay and the full app loop in headless mode.

## 2. Replay a recording

Recordings contain landmark coordinates only (no images):

```bash
./run.sh --record recordings/session1.jsonl     # live session, landmarks saved
./run.sh --replay recordings/session1.jsonl     # replay in the debugger, no camera
./run.sh --replay recordings/session1.jsonl --headless   # summary only
```

Use them to tune `config/local.toml` and to report problems: a recording reproduces exactly
what the tracker saw.

## 3. Guided calibration

```bash
./run.sh --calibrate
```

The window shows one prompt at a time (8 poses, about 45 s). It checks left/right and
palm/back against what you were asked to do and writes `config/calibration.toml`.
Paste the printed report when asking for help. Delete that file to undo.

## 4. Phase 1 manual checklist (on the Mac)

Run `./run.sh --record recordings/phase1_check.jsonl`, sit at your normal distance and go
through the list. Note anything that does not match.

| # | Do this | Expected in the debugger |
|---|---|---|
| 1 | Raise your right hand, open palm towards the camera | `Right`, `OPEN PALM`, palm facing: `palm`, all five boxes cyan |
| 2 | Turn the hand around (back to the camera) | palm facing: `back`, pose stays `OPEN PALM` |
| 3 | Same with the left hand | `Left` |
| 4 | Point with the index finger, move slowly | `POINT`, glowing dot on the fingertip; smoothed jitter well below raw |
| 5 | Hold the pointing hand still for 3 s | dot stays still, jitter readout under about 1 px smoothed |
| 6 | Pinch thumb and index | `PINCH` within about 0.1 s; `pinch idx` bar turns green |
| 7 | Pinch thumb with index and middle together | `PINCH x2 (secondary)` |
| 8 | Make a fist, thumb over the fingers | `FIST`, never `PINCH` |
| 9 | Peace sign | `-` (no pose), never `POINT` |
| 10 | Both hands up | two panels, ids stay the same while hands move |
| 11 | Cross hands over each other | ids may swap at the crossing; report how often |
| 12 | Step back to about 1.5 to 2 m | still detected? note the distance where it fails |
| 13 | Dim the room lights | note when detection starts dropping |
| 14 | Wave quickly | motion arrow follows; note any lost frames |

Afterwards, send me the terminal summary and the recording file.

## 4b. Phase 2 checklist (on the Mac)

First in dry run (`./run.sh`), then live (`./run.sh --live`). In live mode keep a hand on
the trackpad and the emergency hotkey in mind (hold Control + Option + Command).

| # | Do this | Expect |
|---|---|---|
| 1 | Point at the camera while INACTIVE | nothing happens |
| 2 | Open palm toward the camera, hold still | progress bar fills, ACTIVE after 0.7 s |
| 3 | Point and move the hand slowly, then fast | cursor follows, faster with faster moves; no jump when pointing starts |
| 4 | Point and hold still | cursor stays still (no jitter) |
| 5 | Quick pinch and release | one click; cursor does not drift during the pinch |
| 6 | Two quick pinches | double click (e.g. opens a Finder folder) |
| 7 | Relax the hand, thumb resting on the index | no click |
| 8 | Pinch and hold 1 s, move, release | drags a Finder file or a window, then drops it |
| 9 | Three finger pinch | context menu (secondary click) |
| 10 | Lower your hand, wait, raise it and point | pill says Paused, then control continues at once (no palm hold), cursor under the finger; a held drag is dropped |
| 11 | Hold Control + Option + Command | STOPPED; gestures do nothing until pressed again |
| 12 | Press q | app quits, mouse button never left held |

Record a session for tuning: `./run.sh --live --record recordings/phase2.jsonl`.

## 4c. Test six checklist (launcher, glow, snapping, hand angle)

Start from the Dock app (`./scripts/make_launcher.sh` once). No debug window appears;
add `--debug` to `./run.sh` (or `./launch.command --live --debug`) to see it.

| # | Do this | Expect |
|---|---|---|
| 1 | Click the Dock icon | Terminal opens, updates, starts; a pill at the top center says "Open palm to start" |
| 2 | Open palm, hold still | the pill fills, then "Gesture control on" |
| 3 | Point, then slowly close thumb and index | a ring at the cursor appears at once and closes in as the fingers approach |
| 4 | Let them touch | the ring turns into a solid white dot; on release "CLICK" shows |
| 5 | Two pinches | one dot, then two dots; "DOUBLE CLICK" shows about 1 s after the second release |
| 6 | Rest the hand, fingers loosely together, not pointing | at most a faint grey ring; nothing clicks |
| 7 | Move the cursor near a Dock icon, a Finder folder or a button | it jumps onto it and a blue frame highlights it; shaking stays on it |
| 8 | Pinch on a highlighted folder | it is clicked even if the hand shakes |
| 9 | Point the index straight at the camera and pinch | pointing and pinching still recognized (record it) |
| 10 | Control + C in Terminal | quits; the glow and pill disappear |

Record: `./launch.command --live --record recordings/phase2f.jsonl`, then send it with
`./scripts/push_recording.sh recordings/phase2f.jsonl "live test 6, what you saw"`.

## 5. Results so far

See `DEVLOG.md`.
