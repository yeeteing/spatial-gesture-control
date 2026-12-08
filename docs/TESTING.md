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

## 5. Results so far

See `DEVLOG.md`.
