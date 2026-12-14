# Development log

## 2026-12-08: Phase 1, hand tracking prototype

### Context
* Read the Notion project page (text and GIFs). Requirements and open questions:
  `docs/REQUIREMENTS.md`.
* The MacBook was not connected to the development session, so its hardware, macOS,
  Python, camera and permissions could not be inspected directly. `scripts/inspect_mac.sh`
  collects that information (read only) and `./run.sh --doctor` checks the camera.
* Development and testing happened in a Linux cloud container without a camera.

### Technical decisions
* **MediaPipe Tasks HandLandmarker** (VIDEO mode). MediaPipe 1.x removed the old
  `mp.solutions.hands` API, so the code uses the Tasks API, which works on 0.10.x and 1.x.
  Runs on device; the 7.5 MB model ships in `models/`.
* **Mirrored frames.** MediaPipe's left/right labels assume a selfie view; mirroring also
  makes on screen movement match hand movement.
* **3D world landmarks for features.** Finger bend angles and distance ratios (divided by
  palm size) are independent of camera distance.
* **Robust pinch = max(3D ratio, 2D ratio).** A real pinch is close in both views.
* **Pinch hysteresis** (on 0.30, off 0.42) prevents flicker at the threshold.
* **Temporal stabilizer.** A pose must persist for 3 frames (about 0.1 s at 30 fps) before it
  is reported; single glitch frames are ignored. Confidence = recent agreement x detector score.
* **One Euro filter** for positions: heavy smoothing when still (no jitter), light when
  moving fast (little lag).
* **Tracks by position, not by label.** Hand ids follow the nearest palm; the left/right label
  is a running vote, so one frame label flips are absorbed.
* **Landmark only recordings** (JSONL) for tuning and regression tests without storing video.
* Python 3.9 compatible (macOS's built in Python) through `from __future__ import annotations`
  and `tomli` on Python versions older than 3.11.

### Tests and results
* 29 automated tests, passing on Python 3.9, 3.11 and 3.13.
* Real detector on four real hand photos (MediaPipe sample images):
  * pointing hand: `POINT`; peace sign: no pose (correct, it must not count as POINT);
    thumbs up: `FIST` (fingers curled; thumb state shown separately);
    two raised hands: both detected with the correct left/right labels and "back" orientation.
* Moving real hand video (photo sliding across a 720p canvas for 2 s, then still):
  detected in 90/90 frames, one identity throughout, measured speed 240 px/s against 240 true,
  speed back to zero about 0.3 s after stopping, fingertip jitter 2.2 px raw versus 0.7 px
  smoothed. Pose `POINT` in 88/90 frames (the first 2 frames are the stabilizer delay).
* Inference in the container: about 30 to 35 ms per frame on a shared x86 CPU. Apple Silicon
  is expected to be much faster; to be measured with `--doctor`.

### Problems found and fixed
1. **False pinch from depth error.** On a raised hand with the thumb folded under,
   MediaPipe's 3D estimate put the thumb tip near the index tip in video mode (ratio 0.27).
   Fix: a pinch must be close in both 3D and image space.
2. **Secondary click conflict.** With the index pointing and the other fingers curled, the
   thumb rests on the middle finger (thumb to middle ratio 0.29), which, combined with an
   index pinch, would read as a secondary click. Fix: `PINCH_TWO` also requires the index and
   middle tips to be together (`pinch_two_max_gap`).
3. **Fist read as pinch.** In a fist with the thumb over the fingers, the curled index tip
   touches the thumb. Index reach (tip to wrist / palm size) separates them clearly: fist
   0.8 to 0.9 versus pinch about 1.4 versus open about 1.9. Fix: `pinch_min_index_reach = 1.1`.
4. **HUD overlap on small inputs.** Small frames are scaled up before drawing.
5. **Duplicate OpenCV.** MediaPipe pulls in `opencv-contrib-python`; requiring
   `opencv-python` as well would install two copies of `cv2`. Now only the contrib build.

### Known limitations
* Not yet run on the real Mac camera: lighting, distance, motion blur and real latency are
  untested.
* Palm orientation and left/right are verified on still photos and synthetic hands only;
  the manual checklist (docs/TESTING.md) confirms them live.
* Thresholds come from a handful of images; they will need tuning on your hands and recordings.
* The thumb state is unreliable when the thumb points at the camera (foreshortening).
* Crossing hands can swap ids (to be measured).
* No system actions yet, by design.

### Next
1. Run `inspect_mac.sh`, `setup_mac.sh`, `--doctor` and the Phase 1 checklist on the Mac.
2. Tune thresholds from recordings.
3. Answer the open questions in `docs/REQUIREMENTS.md`, then start Phase 2 with the
   emergency stop and a safety gate first, then cursor control.

## 2026-12-08: Mac environment received

Report from `scripts/inspect_mac.sh`:
* MacBook Air (Mac14,2), Apple M2, 8 cores (4 performance, 4 efficiency), 16 GB, arm64 native
* macOS 26.6.2 (25G83), 47% memory free
* Built in display 2560 x 1664 Retina (cursor coordinates in Phase 2 use points, not pixels)
* Cameras: FaceTime HD Camera, plus an iPhone available as a Continuity Camera
* Python 3.13.7 from Homebrew; Command Line Tools, Homebrew 4.6.11, git, VS Code present
* Terminal: Apple Terminal (it receives the camera, and later Accessibility, permission)

Assessment:
* The M2 is well suited: MediaPipe runs on the CPU (XNNPACK), expected well under 20 ms per
  frame, so 30 fps camera rate is the limit, not the model. 16 GB is plenty.
* No system installs needed: `setup_mac.sh` uses Homebrew Python 3.13 in a project `.venv`.
  Python 3.13 needs MediaPipe 0.10.30 or newer, which pip selects automatically.
* Risk: with the iPhone nearby, macOS can list the iPhone as a camera, and index 0 may not be
  the FaceTime camera. Added `./run.sh --list-cameras`, which lists working indices and saves
  one still per camera to `reports/` so the right one can be chosen in `config/local.toml`.
* Air has no fan: long sessions may throttle. Watch the fps readout during long tests.

## 2026-12-08: first run on the Mac

`./run.sh --doctor` on the MacBook Air M2 (macOS 26.6.2, Python 3.13.7, MediaPipe 1.3.0,
OpenCV 5.1.0): all checks passed. Camera 0 delivered 1280x720.
* Camera measured about 14 fps. Likely low light (macOS halves the frame rate to expose
  longer) plus warm up time included in the measurement. Doctor now warms up 1 s, measures
  3 s and explains low fps.
* Inference 26 ms per frame on an empty frame (palm search every frame, the slowest path).
  Fast enough for 30 fps; to be measured with a hand in view in the live debugger.
* MediaPipe 1.3 prints an "engine already exists" error and INFO lines at start; harmless.
  Now silenced through GLOG_minloglevel / TF_CPP_MIN_LOG_LEVEL.
* `--list-cameras` was not found: the Mac still had the first zip. Re-unzip needed.

* Privacy: `--list-cameras` no longer saves camera stills by default (user preference).
  Stills only with the explicit `--snapshots` flag. Camera check skipped on the Mac;
  camera 0 confirmed working by `--doctor`.


## 2026-12-08: first live session on the Mac, and fixes

Session summary (541 frames, about 45 s, hands in 425 frames):
* 12 fps wall clock, inference mean 43 ms (p95 63 ms)
* poses: none 283, pinch_two 84, pinch 34, fist 29. **POINT and OPEN PALM never recognized**
  although the user made them; pinch_two (secondary click) far too frequent.
* "jitter" 78 px raw / 40 px smoothed.

Diagnosis and fixes:
1. **Finger extension rule was wrong for real hands.** Breaking bends down per joint on
   real photos: the middle joint (PIP) separates cleanly (straight 2 to 36 deg, curled 72 to
   107 deg), while relaxed open hands bend 30 to 40 deg at the knuckles and the fingertip
   joint estimate jumps up to 51 deg on straight fingers. The summed rule pushed real open
   hands to "partial". Now: extended if PIP <= 45, curled if PIP >= 65. The open hand photo
   that was "none" is now OPEN PALM; point, fist and peace sign unchanged. Regression tests
   added for relaxed hands.
2. **Secondary pinch too loose.** A natural pinch brings the middle finger close. Thumb to
   middle now needs < 0.30 (was 0.36) and index to middle gap < 0.35 (was 0.45). To be
   verified on the next recording.
3. **Jitter metric measured movement.** Now only counted while the hand is still
   (speed < 0.05 frame widths/s); the HUD asks to hold still to measure.
4. **Speed.** Frames are downscaled to 640 px wide before detection (the model works at about
   200 px anyway); the glow is blurred on a small patch instead of the whole frame;
   optional GPU delegate (`[tracker] delegate = "gpu"`, falls back to CPU); the doctor
   now times both. Summary shows a frame time breakdown (inference, drawing, camera wait).
5. **Log noise.** Native stderr is muted while MediaPipe loads (env vars did not work).
6. New `--analyze FILE.jsonl` prints a text summary and per second timeline of a recording
   (numbers only), so recordings can be diagnosed without sending the file.

## 2026-12-08: GPU on the Mac

Project moved to GitHub (private): yeeteing/spatial-gesture-control; the Mac folder now
tracks it with git. `./run.sh --doctor` on the M2 with better lighting:
* camera 0: 1280x720 at 24 fps (was 14 fps in dim light)
* inference with no hand in view: CPU 21.6 ms, **GPU 5.9 ms** (3.7x faster)
* native log noise gone

Change: default `[tracker] delegate` is now "gpu"; it falls back to the CPU automatically
where no GPU service exists (Linux containers, older MediaPipe).

## 2026-12-08: second live session, guided calibration

Session 2 (112 s, version 4, analyzer output):
* **Fixed:** open_palm 320 frames and point 112 frames recognized (were 0); fist 69;
  pinch 54 (single pinch with other fingers open recognized at 46 s and 56 to 57 s);
  pinch_two nearly gone (2 raw frames).
* **Palm facing / handedness suspect:** open palms read "back" almost always, also in
  the "palm facing camera" step; labels were mostly Left. If the user mainly used the right
  hand, MediaPipe's labels are swapped, and since the palm normal sign depends on the label,
  facing flips with it. One cause would explain both. A sample photo showing the palm side
  is also reported "back".
* **Curled pinch looks like a fist:** a segment with pinch ratios 0.19 to 0.43 (probably
  the two finger pinch) has bends, gap and reach indistinguishable from the fist segment
  (reach 0.84 to 1.03 versus 0.82 to 0.95). With fingers curled that tightly, the two cannot
  be separated from landmarks; the pinch should be made with fingers more open.
* **Speed:** median frame gap 80 ms although GPU inference is 6 ms.

Changes:
1. `--calibrate`: guided calibration with on screen prompts (8 poses, 2.5 s get ready +
   3 s capture each, about 45 s). Because the prompted pose is known, it checks left/right
   labels and palm/back against ground truth, measures this user's pinch, fist, point and
   open hand, and writes suggested thresholds to `config/calibration.toml` (loaded after
   default.toml, before local.toml). Reports recognition per step before and after.
   Landmarks (no images) saved to recordings/ for re-analysis (`--analyze-calibration`).
2. New settings `[tracker] invert_handedness` and `[pose] invert_palm_facing`.
3. Window is displayed at 960 px wide (`[debug] display_width`): pushing full size frames
   to a Retina window is a likely cause of the 80 ms frame gap.
4. Tests: calibration detects swapped labels and leaves correct ones alone; suggested
   thresholds separate the synthetic poses; timing and save/load round trip. 35 tests.

## 2026-12-11 Calibration safeguards
First live calibration report showed three problems:
* Step 1 (right palm) captured 0 frames: the timer started before the hand was up.
  Now the calibration waits ("RAISE YOUR RIGHT HAND TO START") until a hand is seen.
* The single pinch never closed in view (pinch ratio median 0.42). Prompt changed to the
  OK sign: thumb and index tips touching, other fingers open, tips visible.
* Two finger pinch suggestions turned single pinches into secondary clicks (11% to 2%).
  Each threshold group (finger bend, pinch, reach, two finger pinch) is now applied only
  if no prompted step drops more than 5 points and the total does not drop. Rejected
  groups are listed in the report. Handedness and palm facing inversions are always kept.
Tests: 37 pass (new: waits for hand; rejects settings that make a step worse).
Follow up: re-analysis on the Mac still showed pinch 2% -> 2%. Cause: the baseline was
loaded with the previous config/calibration.toml, so "before" already had the harmful two
finger pinch values. Calibration and --analyze-calibration now load the baseline without
calibration.toml (load_config(include_calibration=False)). Tests: 38 pass.

## 2026-12-11 Second live calibration, analyzed from the recordings
The user pushed both calibration recordings (landmarks only) to recordings/.
* Labels: the right hand is labeled "Left" in 90 to 100% of frames and the left hand
  "Right" in 91 to 100%, in both sessions. The swap is real; the earlier "10% match"
  only looked odd because 7 of 8 steps use the right hand. invert_handedness now defaults
  to true, and the report shows the match per hand and requires both hands to agree.
* Facing: with corrected labels, right palm and right back are correct (100%, 81%), so no
  facing inversion. Session 1 said the opposite only because its steps were shifted (the
  timer started before the hand was up). A finger curl check (fingers bend toward the
  palm) agrees with the label based normal in every step, including left_palm, which
  suggests the back of the left hand was shown there.
* Point 40%: the hand was still open for the first two thirds of the capture; the last
  third is clean POINT. Get ready time raised from 2.5 s to 4 s.
* Two finger pinch 0%: the hand was curled like a fist with the thumb on the curled
  fingers (reach 0.8). Prompt rewritten: OK sign plus the middle tip.
* Relaxed 41%: the relaxed hand rested the thumb tip on the index tip (ratio 0.13 to 0.2)
  with the middle half bent. Geometrically a pinch. Not changed in Phase 1; for Phase 2
  a click should require a quick closing motion and active control (see REQUIREMENTS).
* Re-analysis of session 1 with the safeguard: two finger pinch settings are now rejected
  ("would lower 'pinch' from 11% to 2%").
config/calibration.toml is per machine and is now gitignored. Tests: 38 pass.

## 2026-12-11 Phase 2: cursor and clicks
Third calibration: every pose 90% or better (point 96%, two finger pinch 90%). Phase 1
tracking declared reliable; the user approved Phase 2 with: trackpad style cursor, open palm
held 0.7 s to activate, the proposed defaults, pyobjc in .venv and Accessibility for Terminal.
* controller.py: pure state machine (INACTIVE, ACTIVE, DEACTIVATING, STOPPED). Cursor follows
  the smoothed palm center (barely moves during a pinch) with acceleration and a dead zone.
  Click on pinch release; double click when the next pinch starts within 0.6 s; grab after
  1 s; three finger pinch = right click (cancels the primary click when the middle joins).
* Quick close rule: the fingers must be clearly apart (ratio >= 0.6) in 2+ frames within
  0.6 s before the pinch. Replaying the real relaxed step first produced a grab: one noisy
  frame at 0.54 passed the looser "above release threshold" rule. Now nothing fires there.
* Real data splice (point frames then pinch frames from the calibration recording): short
  pinch = click, held = down/up, two short = click then double click.
* mouse.py: DryRunOutput, QuartzOutput (CGEvent mouse events, click state for double click,
  Accessibility check with the system prompt, never leaves the button down on exit).
  Emergency hotkey: Control + Option + Command, polled with CGEventSourceFlagsState.
* HUD: top center status indicator, action log, DRY RUN or LIVE banner.
* Default mode is dry run; --live for the real mouse; replays never go live.
Not yet: the on screen glow at the real cursor (needs a transparent overlay window; Phase 5).
Tests: 49 pass. Quartz code is untested here (Linux); first live run on the Mac pending.

## 2026-12-11 First Phase 2 run on the Mac
21 fps, inference 8 ms, drawing 18.7 ms (largest share). Poses: open_palm 218,
pinch_two 39, fist 5, no point or pinch frames; 3 control actions. Likely cause of the
pinch_two frames: the third calibration wrote pinch_middle_on_ratio 0.79 and
pinch_two_max_gap 0.57 (its single pinch was an OK sign with the middle finger far away),
so an everyday pinch with a curled middle finger reads as a three finger pinch. Calibration
now keeps those thresholds close to the measured three finger pinch and caps them at 0.5
and 0.45. Waiting for the user's description and a recording to confirm.

## 2026-12-11 Phase 2 recording (recordings/phase2.jsonl, 19.5 s)
Replayed with the re-analyzed calibration (three finger pinch thresholds now capped).
* Activation at 3.3 s; pointing moved the cursor; no unintended clicks.
* One pinch held about 1.4 s: grab and drop, as specified (grab after 1 s). The user was not
  sure whether a click was intended. Added a hold progress bar and the hint "release now to
  click, keep holding to grab" in the status panel.
* Two attempts at the three finger pinch read as FIST: fingers curled, thumb on them,
  pinch idx 0.35 to 0.6, reach 0.8 to 0.9, the same numbers as a fist. Not separable by
  thresholds. The user wants a different secondary click gesture; open question in Notion.
* Hands were lost and re found several times (track ids 2 to 8), briefly showing
  DEACTIVATING. Harmless now, but it would drop a grab; watch in further tests.

## 2026-12-12 Second live Phase 2 test (about 2 minutes, 15 fps, dim light)
User feedback: quick pinches gave no visible feedback (the thin progress bar was missed);
a double pinch produced a secondary click; the cursor did not shake.
* [control] secondary_click = "off" by default: PINCH_TWO is treated as PINCH, so a curled
  middle finger near the thumb can no longer turn a click into a secondary click. The old
  three finger mapping stays available as "three_finger" until a new gesture is chosen.
* Feedback at the hand: a ring around the index tip fills while a pinch is held (full =
  grab), and CLICK / DOUBLE CLICK / GRAB / DROP flashes at the hand for 0.6 s.
* Camera wait 33 ms per frame (15 fps) and raw jitter 14 px: consistent with dim light.
Tests: 51 pass.
Replay of recordings/phase2b.jsonl (3 minutes): with the old three finger mapping it sent 5
secondary clicks (the user reported this). With the new default none. Pinch durations
(stable pose): 0.33 to 4.3 s, median about 1.5 s, so most pinches became grabs under the 1 s
rule; asked the user whether to keep 1 s now that the ring shows it. Three pinches started
from a half closed hand (ratio 0.4 before) and were ignored by the quick close rule, as
designed. Second pinch of a double click no longer needs the quick close (the fingers open
only to about 0.6 between the two). Tests: 52 pass.

## 2026-12-12 Third Phase 2 round: double pinch, triple pinch, absolute cursor
User feedback: double pinch not detected; wants three pinches for secondary click; with the
trackpad style cursor the hand ran out of the camera view, and the hand at the far left of
the view had the cursor at the far right of the screen (drift of relative mode).
* Pinch edges now come from the raw pose with a 2 frame debounce instead of the 3 frame pose
  stabilizer. At 15 fps the stabilizer needed 0.2 s at each edge and merged the two pinches
  of a double pinch. Chained pinches (press within 0.7 s of the last release) need no
  quick close.
* secondary_click = "triple_pinch": 1 pinch = click at once; 2 = double click held back
  0.7 s; 3 = secondary click instead. The first click already selects the item, as a real
  right click does.
* cursor_mode = "absolute" (new default): an area 0.45 x 0.4 of the frame, placed around
  the palm at activation so the hand maps to the current cursor (no jump), maps to the
  whole screen; outside it the cursor clamps to the edge. Extra One Euro smoothing in area
  units (absolute mode multiplies jitter by about 2.5).
* Recordings: in phase2b the pointing hand sat at x 0.6 to 0.85, y 0.55 to 0.75, so a fixed
  centered area would have been out of reach. Replay with the new logic: clicks are sent,
  but most of this user's pinches last over 1 s and become grabs; the ring should help.
  Some replay cursor positions clamp at the bottom: the working hand sits lower than the
  activation palm. Watch in the next test.
Tests: 58 pass.

## 2026-12-12 Third live Phase 2 test (recordings/phase2c.jsonl)
User: double and triple pinches not detected; cursor does not reach the screen edge.
* The user starts pinches from a fist or half closed hand (ratio 0.37 to 0.47 before), so
  the "clearly apart" quick close rule rejected them, including a double pinch at 22 s.
  Now a pinch is deliberate if it follows a clear pose (point, open palm, fist) or fingers
  clearly apart within 0.6 s. The relaxed calibration step (pose NONE before the pinch)
  still produces nothing. Replay: the double pinch at 22 s is now a click + double click.
* The absolute area reached x 0.935 after the first activation, but the palm center only
  gets to about 0.92 before the hand leaves the view. Area now 0.4 x 0.35 and kept 0.08 /
  0.12 inside the frame edges.
* Most pinches in this test were held 1 to 5 s and became grabs.
* Raw jitter 35 px in the summary; the pinch ratio itself stayed steady during holds.
Tests: 60 pass.

## 2026-12-12 Fourth live Phase 2 test (recordings/phase2d.jsonl)
User: double and triple pinch should be seamless, also when the finger is not fully
visible; a double click was taken as a grab; the cursor does not reach the screen edge
when the finger leaves the view; after lowering and raising the hand the cursor should
be where the finger is in the camera view.
* Rhythm in the recording: pinches 0.2 to 1.7 s long, about 1 to 1.5 s from one release
  to the next press. double_click_s 0.7 -> 1.0.
* grab_mode = "move" (new default): a pinch held still is a click however long it lasts;
  moving the palm 0.035 frame widths while pinched starts a drag from the press point.
  The cursor holds still during a pinch until a drag starts. "hold" keeps the old rule.
* cursor_box = "fixed", box 0.06..0.94 x 0.06..0.7, cursor_point = "fingertip": the
  fingertip, followed as palm + the fingertip offset learned while pointing (steady when
  the finger bends into a pinch or is briefly hidden). The fingertip's place in the view
  is the cursor's place on screen, so lowering and raising the hand needs no reset.
* Replay of phase2d: 11 clicks, 1 double click, 1 secondary click, no grabs (before: 6 of
  the pinches became grabs). Relaxed calibration step: still nothing.
Tests: 64 pass.

## 2026-12-12 Fifth live Phase 2 test (screenshot and feedback)
User: double click works sometimes, triple pinch not, a drag starts with the fingers apart
but close, the cursor does not stay on the folder while clicking. Screenshot: pose PINCH
with pinch idx 0.42 (fingers visibly apart) because the calibrated release point is 0.44.
* Pinch release is now relative: the fingers open release_rise (0.15) from their closest
  point in that pinch. Within a multi pinch, closing again by press_drop (0.12) is the next
  press. Follows the user's partial openings (0.42 to 0.5) between pinches.
* Clicks land where the cursor was click_lookback_s (0.3 s) before the press; the fingertip
  offset is learned only with the fingers apart (ratio >= 0.7).
* Drag starts after 0.06 frame widths of palm travel, and only while the fingers are still
  firmly together (the hand often moves while opening).
* double_click_max_move_px 15 -> 40 (hand jitter in dim light).
* Replays: phase2d 9 clicks, 3 double clicks, 1 secondary click, no drags; phase2b no
  accidental drags (before: four 0.07 s drags). Relaxed calibration step: nothing.
Tests: 66 pass.

## 2026-12-12 Decisions from a chat session: launcher, glow, snapping, hand angle
* **Launcher:** `launch.command` (pull fast forward only, refresh .venv when requirements
  change, `./run.sh --live`) and `scripts/make_launcher.sh`, which builds a small
  AppleScript app running `open -a Terminal launch.command`. Running inside Terminal keeps
  its camera and Accessibility permissions; Launch Services avoids an Automation prompt.
* **Glow:** `Controller.glow(t)` decides from the current frame only: ring level from the
  thumb to index ratio (0 at 0.6, 0.9 near the pinch threshold), 1.0 only while the pinch
  is on; result shown separately once decided; a hand that has not pointed within 0.6 s
  gets at most a faint hint. `glow.py` draws it in borderless, click through AppKit windows
  above everything (no images involved). Replays: the ring starts 0.07 to 0.14 s before a
  pinch registers. The debug window now only appears with `--debug` (or if the glow fails).
* **Snapping:** `snap.Snapper` (pure, with hysteresis 28/44 pt; axes snap only for targets
  under 240 x 120 pt, so a list row snaps vertically only) and `snap.AXTargetFinder`, which
  samples 9 points around the cursor with AXUIElementCopyElementAtPosition in a background
  thread and walks up to a clickable role. Clicks land on the target center.
* **Hand angle test:** rotated the real POINT and PINCH frames of phase2d/2e so the index
  points toward the camera and reprojected them. POINT held at every angle (3D joint
  angles do not change). PINCH collapsed: 100% at 30 degrees, 70% at 50, 10% at 70, 9% at
  90, because the image pinch ratio was divided by the 2D wrist to knuckle length, which
  foreshortens. Now the image scale comes from the least foreshortened palm segment:
  100% / 100% / 81% / 75%. Replays of the real sessions give identical actions. Limit: the
  simulation cannot show how MediaPipe itself copes when the thumb is hidden.
Tests: 76 pass.

## 2026-12-12 Recordings tracked on purpose, compressed
User decision: keep recordings in this repo, in recordings/, tracked properly instead of
force added against the ignore rule; revisit past about 100 MB.
* .gitignore now ignores recordings/* except *.jsonl.gz and README.md (plain files and
  snapshot images stay local).
* The 8 existing recordings were gzip compressed: 6.6 MB to 2.0 MB. Old history unchanged.
* Recorder, replay and calibration read and write .gz transparently; calibration now saves
  .jsonl.gz. scripts/push_recording.sh compresses, commits only that file, and pushes.
* Replays of phase2d.jsonl.gz and phase2e.jsonl.gz give the same actions as before.
Tests: 77 pass.

## 2026-12-14 Live test 6 (phase2f.jsonl.gz, 30 fps): pinch flicker
User: not sure the right clicks were intended. Replay: at 30 fps one or two noisy frames
(ratio 0.10, 0.37, 0.33, 0.10) ended a pinch, so one pinch counted as two and a double
pinch became a triple (right click).
* New release_min_s 0.06: an opening must last that long (3 frames at 30 fps, still 2 at
  15 fps) before the pinch ends.
* Replays: phase2f right clicks 4 to 1, clicks 19 to 18; phase2b to phase2e unchanged.
Tests: 78 pass.

## 2026-12-14 Live test 6: accidental drags
User: the drags were not intended. Replay of phase2f: all three started while the hand
was dropping with the fingers still together, moving from the press on.
* New drag_hold_s 0.2 and drag_still_travel 0.02: a drag can start only after the pinch has
  rested still that long; travel is measured from where it rested. A pinch that moves
  straight away stays a click.
* Replay phase2f: drags 3 to 1 (the one left started from a fist, low in the frame), clicks
  18 to 20, double clicks 3 to 4. phase2b to phase2e unchanged.
Tests: 79 pass.

## 2026-12-14 Live test 6: cursor moves while pinching and when lowering the hand
User: the cursor moves away when pinching (hard to click text in VS Code), and moves a
little when the hand goes down. Replay of phase2f:
* while the fingers closed the cursor drifted up to 234 px (p90 54 px);
* the click lookback could reach back before pointing restarted (167 s: 270 px jump to
  where the cursor had been before the hand came up);
* lowering the hand dragged the cursor 220 to 690 px down before control ended.
Changes:
* approach_drop 0.12 within approach_window_s 0.4: the cursor holds still while the pinch
  ratio falls from its recent widest. Cost: about 3 to 6% of pointing frames hold briefly
  without a pinch following (thumb movement).
* Lookbacks never reach before pointing (re)started.
* exit_drop 0.1 within exit_window_s 0.6: when the hand leaves after dropping, the cursor
  goes back to where it was before the drop.
Replay phase2f: drift while closing p90 54 to 1 px (max 234 to 50); cursor travel while
lowering 219 and 685 px to 0 and 15 px. Clicks unchanged (20 clicks, 4 double clicks,
1 right click, 1 drag); phase2b: two pinches now chain, steadier cursor (1 double click
and 1 right click instead of 2 double clicks). Tests: 82 pass.

## 2026-12-14 Live test 6: distorted Dock highlight
User: the light around a Dock icon looks distorted. Likely causes: the highlight window
was resized without redrawing (macOS stretches the old picture until the next draw), and
Dock icons change size as the cursor nears them, so the frame changes often.
* The highlight is resized and redrawn in one step, with redraw during resize.
* The snapped target follows the same element when its frame changes (overlap 50% or more).
Not verifiable here (macOS only); to check in live test 7. Tests: 83 pass.

## 2026-12-14 Live test 6: double click sent after the next click
Replay of phase2f at 188.8 s: a double click held back for a possible third pinch was
sent after the click of a new, unrelated pinch, and sending it reset the new pinch's
chain. Now the held double click goes out first, when the unrelated pinch starts.
Replays: phase2f double click at 188.6 s now precedes the click; the pinches after it
now chain (a triple, so 1 more right click: phase2f right clicks 1 to 2, phase2e 2 to 3).
Tests: 84 pass.

## 2026-12-14 Control stays on; lowering the hand pauses
User decision (live test 6): having to hold the palm again after every lowering is
annoying (replay: 5 deactivations in 228 s, about 30 s spent re-activating).
* New lower_hand = "pause" (default): with no raised hand the state is PAUSED (drag
  dropped, nothing clicks); a raised hand resumes at once and the cursor goes where the
  finger points. "off" keeps the old 1.5 s deactivation.
* Turning off is Control + Option + Command for now. An open palm hold was not reused as
  the off gesture: test 6 has 16 still open palm holds of 0.7 to 17 s during normal use.
* Replays now stay active through the old re-activation gaps, so counts are not
  comparable (phase2f: 1 activation, 19 clicks, 3 double clicks, 2 right clicks, 1 drag).
Tests: 85 pass.

## 2026-12-14 Test Dock app for trying branches
User approved: feature branches stay off main until tried, but the Dock app only ran main.
* launch.command --test runs the newest origin/test/... branch (by commit date), taken as
  it is on GitHub; at the end it switches back to main. Without a test branch it runs main.
* It now runs from a temporary copy, because switching branches rewrites the script while
  bash is reading it; Control + C stops gesture control without killing the launcher.
* launch_test.command and a second app, "Spatial Gesture Control (test)".
Checked with a simulated GitHub remote here: test branch run, back to main, main run.

## 2026-12-14 Live test 7: Paused flickers while pointing
Recording phase2g (live test 7 and 7.1). Pointing straight at the camera loses the hand
for 0.1 to 1.5 s at a time (16 gaps in 70 s; 10 of them 0.5 s or shorter). Each gap set
Paused at once, let go of a held drag and restarted the cursor.
* New pause_grace_s 0.6: with no raised hand, control holds still for this long before
  pausing; a hand back within it carries on (a held drag stays held).
* A lowered or paused hand no longer runs the cursor logic at all.
Replay phase2g: 34 pauses down to 8 (the rest are gaps of 0.8 s or more). phase2b to
phase2f clicks unchanged, phase2e double clicks 4 to 5. Tests: 86 pass.

## 2026-12-14 Live test 11: the cursor dives down before a click
Recording phase2k. "Clicks: the cursor moves downward." At 36 s the index swung from
pointing up to pointing down onto the thumb in 0.1 s; the closing hold waits for the ratio
to fall under 0.6, so the cursor dove 180 px first (the click itself still landed where
it pointed).
* New approach_fast_drop 0.15 within approach_fast_s 0.1: a fast fall holds the cursor at
  once, from any height.
Replay (round 11 code): largest dive before a click phase2k 214 to 157 px, phase2j 169 to
125, phase2i 340 to 249; pointing frames held 7 to 9% (phase2k). phase2b to phase2f
clicks unchanged. Tests: 86 pass.

## 2026-12-14 Experiment: precision when slow
User (live test 6): the cursor moves too fast with the pointing finger; text and small
targets are hard. Chosen to try: like a trackpad, slow movement moves the cursor less.
* precision_min_gain 0.4 up to precision_slow 0.3 screen widths per second, rising to full
  speed at precision_fast 1.2. Faster movement closes the gap to the finger
  (precision_realign 0.5); the gap never exceeds precision_max_gap 120 px. The cursor never
  moves on its own, and starts exactly under the finger when pointing (re)starts.
* A first version re-aligned during slow movement too, which undid most of the effect
  (median movement 4.8 to 4.2 px per frame); re-aligning only when fast gives 4.8 to 2.2.
* Replay phase2f: median cursor movement while pointing 4.8 to 2.2 px per frame, p90 25.8
  to 17.1; gap to the finger median 47 px. Clicks unchanged.
Experiment: on its branch until tried in live test 7. Tests: 88 pass.

## 2026-12-14 Live test 7: cursor jumps after a pinch
Recording phase2g. "When I point and then pinch, the cursor moves down before the fingers
meet." The click itself lands where the finger pointed (the lookback), but the cursor is
held during the pinch and while the fingers close, and when the hold ended it caught up
with the finger in one jump: 93 px down right after the click at 44.3 s, and a 78 px
slide before the next pinch from an earlier hold.
* With precision on, after a pinch or the closing hold the cursor carries on from where
  it is; the gap to the finger closes like any precision gap (only when moving fast, and
  never more than precision_max_gap). Pointing again after a pause, an open palm or a fist
  still starts right under the finger.
* Double and triple pinches are now judged by how far the finger moved between them, not
  the cursor (the cursor no longer moves after a click, which merged three slow pinches
  into a right click).
Replay phase2g: median cursor move in the 0.4 s after a click 87 to 9 px; 10 clicks and 1
double click (was 11 clicks). phase2d to phase2f unchanged. Tests: 89 pass.

## 2026-12-14 Experiment: distance based speed, too close pauses
User idea after live test 6: speed should depend on the distance from the camera, and
control should stop when too close to see well. Note: retest with the projector.
* The fixed camera area (`box`) scales with the apparent palm length (least foreshortened
  palm segment): 0.17 image widths (median at the MacBook in test 6) is the reference.
  Further away the area shrinks (down to 0.35 of `box`), so the same arm movement still
  crosses the screen. It cannot grow past `box`, which already fills the view at the
  MacBook, so closer is not slower there.
* too_close_palm 0.30: a hand that looks this big pauses control; the pill says "Too
  close to the camera". Paused states (lowered or too close) no longer move or click.
* Replay phase2f: area scale median 0.95 (p5 0.64), 10 of 6762 frames too close; clicks
  unchanged. Experiment until live test 7. Tests: 87 pass.

## 2026-12-14 Live test 7: false "too close" pauses
Recording phase2g. The apparent palm length jumps on single frames (0.27 to 0.45 in one
frame) while pointing normally, where it stays at 0.17 to 0.37 when smoothed; at 0.30
that paused control as "too close" again and again. Only at 64 to 67 s, when the user
leaned in, did it reach 0.6 to 0.7.
* too_close_palm 0.30 to 0.5, judged by the median over too_close_window_s 0.3, and it
  must last too_close_hold_s 0.5 before control pauses.
Replay phase2g: no false "too close" pauses (was 16). phase2b to phase2f unchanged.
Tests: 88 pass.

## 2026-12-14 Live test 8: precision cursor feels laggy
Recording phase2h. "The cursor is lagging." The time delay is only about one frame
(35 ms); what lags is distance: slow moves build up a gap between finger and cursor that
only fast moves close, so the cursor trailed the fingertip by a median 70 px, nearly
always at its limit (precision off: 20 px).
* precision_min_gain 0.4 to 0.6, precision_max_gap 120 to 40 px.
* A bigger gap left by a click (the hand moved while pinched) is allowed and closes by
  precision_catch_up 0.3 of each movement; clamping it to 40 px at once snapped the
  cursor 26 to 47 px (median) right after clicks.
Replay phase2h: cursor to fingertip median 70 to 51 px; largest one frame step in the
0.4 s after a click median 0 px. phase2b to phase2f clicks unchanged. Tests: 89 pass.

## 2026-12-14 Live test 8: relaxed pointing not recognised
Recording phase2h. "When I move my index finger to point left or right instead of moving
my hand, the cursor could not detect it." While active, 311 frames with a visible hand
(26%) were neither pointing nor any other pose, so the cursor froze. Most held the index
out and the middle curled, with ring and pinky only half curled (PIP about 57 to 60
degrees, short of the 65 for curled); a hand turned sideways also read the ring as out.
* POINT is now: index out, middle not out, and ring and pinky not both out (was: ring or
  pinky fully curled). Open palm, fist and pinch are unchanged.
Replay phase2h: such frames 311 to 22, pointing frames 875 to 1236. phase2b to phase2e
unchanged; phase2f one more click (69.2 s, a pinch from a relaxed point). Tests: 89 pass.

## 2026-12-14 Live test 8: turning only the finger did not move the cursor
Recording phase2h. The cursor follows the palm plus the fingertip's offset, learned only
while thumb and index are apart (ratio 0.7 or more). A quarter of the pointing frames had
the thumb resting near the index (0.5 to 0.7), which froze the offset: the cursor sat a
median 127 px off where the finger pointed.
* tip_learn_min_ratio 0.7 to 0.45; the offset follows faster (0.3 to 0.5 per frame).
  The closing hold and the click lookback still keep a pinch from dragging the cursor.
* For tip_reopen_s 0.3 after a pinch (unless the fingers are already 0.7 apart) the offset
  holds: the index lifts away from the thumb as the pinch opens, which otherwise moved
  the cursor after every click (19 px in the test).
Replay phase2h: pointer to real fingertip median 127 to 9 px (thumb near), 30 to 13 px
(thumb apart). phase2c to phase2f unchanged; phase2b 13 clicks, 3 double clicks, 1 right
click (was 15, 1, 1). Tests: 87 pass.

## 2026-12-14 Live test 9: holding a pinch over text could not select it
Recording phase2i. "When I click and hold still around text, I was intuitively trying to
select text but I cannot do it." Two pinches were held 3.9 s and 1.6 s; after resting,
the pinched fingertip moved 0.05 of the frame (palm only 0.03), short of the 0.06 of palm
travel a drag needed, so both were clicks.
* A drag now starts from palm or fingertip travel after the rest, drag_start_distance
  0.06 to 0.04.
* The drag moves from where the pinch pressed, including the movement since the rest
  (it leapt 400 px at the grab to where the pointer had drifted), and follows the
  pinched fingertip.
* When the fingers start to open the drag holds, so the drop lands where it was (the
  opening index flicked it 650 px up).
Replay phase2i: the 82 s pinch selects about 75 px downwards. Older recordings, from when
click pinches were held longer, gain drags (phase2b 4, phase2c 1, phase2e 3, phase2f 2,
was 0, 0, 0, 1). Tests: 86 pass.

## 2026-12-14 Live test 9: snapping feels stuck among many targets
"Where there are a lot of possible clicks to snap to, it gets laggy: it sticks to one
clickable item, then another." The snapper pulls the cursor onto the center of any target
within 28 points and holds it until 44 points away, so among close targets the cursor
hopped from center to center. (Recordings hold no screen targets, so this cannot be
replayed; checked with tests.)
* New snap_crowd 2: with two or more separate targets in reach (nested frames, like an
  icon in its cell, count once) the cursor moves freely and the target under it is only
  highlighted. A lone target still pulls as before.
Tests: 87 pass.

## 2026-12-14 Live test 10: cursor trails along the menu bar
Recording phase2j. Sweeping along the menu bar the cursor trailed the finger by about
38 px, close to one menu item, which read as lag.
* precision_max_gap 40 to 24 px.
Replay phase2j: cursor to fingertip median 46 to 36 px; one frame steps after clicks
unchanged; phase2b to phase2f clicks unchanged. Tests: 89 pass.

## 2026-12-14 Live test 10: text selection starts late
Recording phase2j. "When I pinch, hold still and move, it lags before the highlight." At
16 s the finger started moving at 16.1 s but the drag began at 16.7 s, once it had
travelled 0.04; nothing showed that a drag was coming.
* drag_start_distance 0.04 to 0.025.
* The glow turns amber once a pinch has rested and moving would drag (state "ready").
Replay: phase2j drags start 0.13 s and 1 s earlier; phase2i's first selection attempt
(65 s) now drags too; phase2h and phase2j clicks unchanged; phase2g one more drag (a
pinch while lowering the hand, 38 px at the screen bottom). Tests: 87 pass.

## 2026-12-14 Live test 10: snapping still stuck in the menu bar
Recording phase2j (59 to 70 s, along the macOS and Chrome menu bars). The crowd rule
never applied there: the lookup sampled only 26 pt around the cursor, so from the
middle of a 40 to 80 pt wide menu item it never saw the neighbours, and it counted
targets within the 28 pt snap radius, where neighbours 30 pt away did not count.
* The lookup samples two rings, 20 and 48 pt, left, right, up and down (9 points, as
  before).
* Targets count as crowded within the release distance (44 pt), not the snap radius.
Not replayable (recordings hold no screen targets); a menu bar test covers it.
Tests: 88 pass.

## 2026-12-14 Live test 11: cursor speed and slow text selection
Recording phase2k. The user wished the cursor moved "slightly more normal speed wise", and
selecting text (a drag) felt slow.
* precision_min_gain 0.6 to 0.8: a slow 100 px hand movement now moves the cursor about
  75 px instead of about 50.
* While dragging, the precision slowdown is off (gain 1): the selection follows the finger.

## 2026-12-14 Live test 11: the cursor dives down before a click
Recording phase2k. "Clicks: the cursor moves downward." At 36 s the index swung from
pointing up to pointing down onto the thumb in 0.1 s; the closing hold waits for the ratio
to fall under 0.6, so the cursor dove 180 px first (the click itself still landed where
it pointed).
* New approach_fast_drop 0.15 within approach_fast_s 0.1: a fast fall holds the cursor at
  once, from any height.
Replay (round 11 code): largest dive before a click phase2k 214 to 157 px, phase2j 169 to
125, phase2i 340 to 249; pointing frames held 7 to 9% (phase2k). phase2b to phase2f
clicks unchanged. Tests: 86 pass.

## 2026-12-14 Snapping off for now
User decision after live test 11: "it snaps between buttons... can we make it smoother and
maybe no snap for now?" snap true to false by default; `snap = true` turns it back on.
Tests: 85 pass.

## 2026-12-14 Round 12 replay: fast holds that are not pinches
Combined with the precision cursor, the fast fall hold fired 18 times in phase2k and only
5 were pinches. Each hold was treated like a click, so the cursor then caught up slowly and
trailed the finger (median 48 to 68 px).
* After a hold from a fast fall alone, the cursor follows the finger again at once.
Replay phase2k: cursor to fingertip median 68 to 36 px; dive before clicks p90 103 to 83 px
(phase2j 147 to 119 px) compared with no fast hold. Tests: 92 pass.
