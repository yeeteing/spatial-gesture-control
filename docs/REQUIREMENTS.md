# Requirements (from the Notion project page)

Source: Notion page "Project: Spatial Gesture Control for MacBook" (read 2026-12-08).
The Notion page is the primary source of truth. This file maps it to implementation
phases and lists ambiguities that need a decision **before** the affected phase is built.

## Gesture table

| # | Notion description | Hand pose (Phase 1 label) | Action | Phase |
|---|---|---|---|---|
| 1 | Point with index finger; small circular cursor brightens, follows the finger, freezes when you stop pointing | `POINT` | cursor control | 2 |
| 2a | Pinch index and thumb once | `PINCH` (brief) | left click | 2 |
| 2b | Pinch twice quickly | `PINCH` x2 | double click | 2 |
| 2c | Index and middle against thumb at once, then gently release | `PINCH_TWO` | secondary click | 2 |
| 3 | Hold pinch 1 s: grab, move to drag, release to drop | `PINCH` (held) | drag and drop | 2 |
| 4 | One palm swipe left/right | `OPEN_PALM` + horizontal motion | navigate pages | 3 |
| 5 | One palm swipe up/down | `OPEN_PALM` + vertical motion | scroll | 3 |
| 6 | Two palms swipe left/right | 2 x `OPEN_PALM` + same direction | switch full screen apps / desktops | 4 |
| 7 | Two palms swipe up | 2 x `OPEN_PALM` up | Mission Control | 4 |
| 8 | Two palms swipe down | 2 x `OPEN_PALM` down | App Exposé | 4 |
| 9 | Spread palms apart / bring together | 2 x `OPEN_PALM`, distance change | zoom in / out (app content, e.g. Blender viewport) | 4 |
| 10 | Lower hands | hands leave the upper frame | deactivate, show status pill | 5 |

What the GIFs show (checked frame by frame):
* Cursor GIF: a small dim dot sits still; the fingertip approaches it, the dot brightens with a
  short light trail, follows the finger, and returns to a small dim dot when the hand leaves.
* Deactivate GIF: the "Gesture Control Inactive" pill sits top center over Blender while both
  hands are raised and then lowered out of view.

## Decisions (2026-12-11, Phase 2)

* Cursor: trackpad style (question 1a). Activation: open palm held still 0.7 s (question 2).
* Questions 3, 4 and 10: proposed defaults accepted (cursor freeze 250 ms at pinch start;
  double click sent at once; a click needs a quick close).
* pyobjc installed into .venv; Accessibility permission for Terminal approved.
* Deactivation (question 9) uses the proposed default for now: no raised hand for 1.5 s.

## Decisions (2026-12-12, after two live tests)

* Secondary click: three quick pinches (replaces the three finger pinch, which reads as a fist).
  A double click is held back up to 0.7 s to see whether a third pinch follows.
* Cursor: the cursor should match the hand's position and stay controllable inside the
  camera view. Now absolute: an area around the hand at activation maps to the whole screen
  (trackpad style remains available as cursor_mode = "relative").
* After the fourth live test: the cursor maps the fingertip's place in (most of) the camera
  view to the screen, so re-raising the hand puts the cursor where the finger is. Grab is
  now "pinch and move" (like a mouse) instead of "hold 1 s", because the user's click
  pinches last about 1 s. Double and triple pinch accept up to 1 s between pinches.

## Decisions (2026-12-12, chat session)

* One click launcher: a Dock app pulls the latest version and starts live control in
  Terminal (keeps Terminal's camera and Accessibility permissions). Built first.
* Magnetic snapping onto nearby clickable targets (macOS accessibility information), with
  the target highlighted.
* Instant graded glow: reacts as soon as the fingers start closing, full only when they
  touch; the click result is shown separately once decided; a resting hand shows at most a
  faint hint. The debug window (with words like click) is debug output, now only with --debug.
* Pointing and pinching should work from any natural hand direction.
* Experiment (not a feature yet): eye tracking for the rough area, finger for fine position,
  pinch to click, starting with an accuracy measurement on the MacBook camera.
* Ideas only (Notion): depth or infrared camera for the dark room, Apple Watch double tap
  as click (dropped for now), HeyCyan glasses as a head mounted camera.

## Open questions (need your decision)

1. **"Pointing at it" (gesture 1).** The cursor activates "when the camera detects you pointing
   at it", and the GIF shows the fingertip meeting the dot. A laptop webcam cannot measure
   where on the screen a finger points without a calibration step. Options:
   a. *Relative (trackpad style, recommended for Phase 2):* point anywhere to engage; the cursor
      moves by how much the finger moves. Robust, works at any distance.
   b. *Absolute:* map a comfortable box in camera space to the whole screen. The cursor would
      jump to where the finger is when engaging.
   c. *Absolute with acquire:* like b, but the cursor only engages once the mapped fingertip
      comes near the current cursor position (closest to the GIF; the slowest to engage).
2. **What activates gesture control?** Notion says lowering hands deactivates, but not what
   activates. Proposal: raise an open palm and hold still for about 0.7 s.
3. **Pinch hold versus click.** Does the cursor freeze while a pinch is being held (to avoid
   the fingertip drift that pinching causes)? Proposal: freeze the cursor for the first
   250 ms of any pinch, and drive it from the knuckles (not the fingertip) while dragging.
4. **Double click latency.** To tell single from double, either wait about 300 ms before every
   single click, or send the first click immediately and mark the second as a double click
   (how a real mouse works). Proposal: immediate, no added latency.
5. **"Navigate pages" (gesture 4).** Browser back/forward (Cmd+[ / Cmd+])? Which swipe
   direction means back? Proposal: swipe right = back, like a trackpad page swipe.
6. **Scroll (gesture 5).** One fixed step per swipe, or continuous scrolling while the palm
   moves? Should it follow your "natural scrolling" setting?
7. **Desktops, Mission Control, App Exposé.** The simplest method sends the system keyboard
   shortcuts (Ctrl+Left/Right/Up/Down). They must be enabled in System Settings > Keyboard >
   Keyboard Shortcuts > Mission Control. Is it acceptable to rely on them?
8. **Zoom in Blender (gesture 9).** Most apps zoom with Cmd+= / Cmd+-; Blender's viewport zooms
   with the scroll wheel (or Ctrl+middle drag) with the pointer over the viewport, which
   changes the view and never the object's scale. The plan is per app profiles chosen by the
   frontmost app. Which apps besides Blender matter to you?
9. **Lowering one hand.** If one of two hands drops (to grab a coffee), should control stay
   active for the remaining hand? Proposal: deactivate only when no hand is raised for 1.5 s.
10. **Accidental pinch from a relaxed hand.** In calibration, a relaxed hand rested the thumb
    tip on the index tip, which looks exactly like a pinch. Proposal: a click needs a quick
    close (thumb and index going from apart to touching within about 250 ms) while control
    is active; slowly drifting together never clicks.

## Non functional requirements

* All camera processing is local. Nothing is uploaded. Recordings store landmark numbers only.
* Modular sources, detector, tracker, recognizer and action layers, ready for external cameras,
  projectors, voice and multiple displays later.
* No system actions until tracking is reliable (Phase 1 is observe only).
* Emergency keyboard shortcut to stop instantly (Phase 2, before any action ships).
