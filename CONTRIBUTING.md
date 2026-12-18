# Contributing

This is an early, single author project. Issues, questions and pull requests are welcome,
with the caveats below.

## State of the project

Phase 2 (cursor and clicks) works on macOS and is still being tuned against live tests.
Phases 3 to 5 are not built. The camera and mouse layers are deliberately separated from
the gesture logic, so other input sources and other platforms can be added without
rewriting the recognizer.

macOS is the only supported platform today, because mouse output uses Quartz. A Linux or
Windows output module would only need to implement the same small interface as
`src/gesture_control/mouse.py`.

## Privacy rules

These are not negotiable, in any contribution:

* Camera frames are processed on the machine and never leave it.
* Recordings store hand landmark numbers only, never images or video.
* No camera stills are written unless the person explicitly asks for one.

## Setting up

```bash
./scripts/setup_mac.sh    # creates .venv and installs the runtime packages
./run.sh --doctor         # checks packages, model and camera
```

The logic tests need only numpy and pytest, with no camera and no macOS:

```bash
python -m pytest -q
```

Tests must pass before a pull request is opened. Changes to gesture behaviour should also
be checked by replaying an existing recording, which is how most tuning here is verified:

```bash
./run.sh --replay recordings/phase2k.jsonl.gz
```

## Pull requests

* One branch per feature or fix, named after it, for example `feat/scroll` or
  `fix/pinch-release`. Main is always the working version.
* One commit is one complete idea, and the tests pass at that commit.
* Commit subject under about 70 characters with a type prefix: `feat`, `fix`, `test`,
  `docs`, `refactor` or `chore`. Then a blank line, then a short body saying why the
  change was made, what changed (with old and new values for any numbers) and what the
  result was, including test counts.
* Name the recording a behaviour change came from, when there is one.

## Reporting a problem with the gestures

A description of what felt wrong is useful. A recording is far more useful, because it can
be replayed against the code:

```bash
./run.sh --live --record recordings/my_test.jsonl
```

Attach the resulting file to the issue, and say what you were trying to do and what
happened instead. The file contains landmark coordinates only.
