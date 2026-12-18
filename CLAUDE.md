# Instructions for Claude Code

## Source of truth: Notion
The project page is a private Notion page. Its link is in the Claude Code project
instructions, not in this repository, because this repository is public.

At the start of every session, read that page with the Notion connector, especially the
**Decisions and ideas** section:
* **Decisions** are requirements. Follow them.
* **Ideas** are not to be built until they move to Decisions.
* **Open questions** must not be answered by guessing. Ask the user, or use the
  recommended default and say so.
After meaningful progress, add a dated line to **Progress log** there, and record new
decisions the user makes in coding sessions under **Decisions**.

## Project rules
* Camera footage is processed locally only. Recordings store landmarks, never images.
* Do not save camera images unless the user explicitly asks.
* No system control (cursor, clicks, keys) until the user approves the phase that adds it.
* Do not install system software or change macOS settings without asking.
* Keep DEVLOG.md updated; run `python -m pytest -q` before delivering changes.
* The user's Mac: MacBook Air M2, 16 GB, macOS 26, Python 3.13 (Homebrew), Apple Terminal.

## Writing style
Do not use dash characters (-, –, —) in prose written to the user; rephrase instead.

## Git practice
Follow these rules for every change. No dash characters in messages or descriptions.

**Commit messages**
* Subject under about 70 characters with a type prefix: `feat`, `fix`, `test`, `docs`,
  `refactor` or `chore` (for example `fix: pinch release follows the user's own opening`).
* A blank line, then a body of two to five lines:
  * why: the problem the user reported or the test that failed;
  * what changed: name the setting or behaviour, with old and new values for numbers;
  * result: replay and test counts (clicks, double clicks, right clicks, drags detected;
    how many tests pass).
* Name the recording the change came from, when there is one, so a commit can be traced
  back to the session it fixed.
* Recording commits get real messages too: what the test was and what the user reported,
  e.g. `test: recording from live test 5, double clicks unreliable, triple pinch never
  fired, drags starting with fingers apart`.

**Branches**
* Main is always the working version: the launcher pulls it fast forward only.
* Never commit experiments straight to main. Each feature or fix gets its own short lived
  branch named after it (`feat/snapping`, `fix/pinch-release`), is built and tested there,
  and is merged into main only when it works.
* A feature that feels wrong in the user's test is abandoned on its branch; main stays clean.
* For the user's live test, combine the branches to try into a `test/<round>` branch (for
  example `test/round7`). The "(test)" Dock app runs the newest `test/` branch. Merge the
  feature branches into main only after the user says they work.

**Pull requests**
* Open one for each branch, describing what it does and why; give the user the link.
* Merge with squash, so main gets one clean commit per feature (the squash commit follows
  the message format above).

**Tags**
* Tag milestones once the user signs them off: `phase2-complete`, `phase3-complete`, and so on.

**Commit size**
* One commit is one complete idea, and the tests pass at that commit. Do not bundle
  unrelated changes.

**Recordings**
* Recordings live in `recordings/`, tracked on purpose and gzip compressed (`.jsonl.gz`);
  plain `.jsonl` files and images there stay ignored. Never force add. New ones go in with
  `scripts/push_recording.sh FILE "what was tested and seen"`.
* Revisit this (user decision 2026-12-12) only if the folder grows past about 100 MB.

**History**
* Never rewrite published history on main (no force push) without the user's explicit OK.

**End of session**
* At the end of every session, add a short summary to the Notion Progress log: what
  changed, what was tested, what is still open, so the next session and the user's chat
  sessions can catch up without copying anything by hand.
