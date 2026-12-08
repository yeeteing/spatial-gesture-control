# Instructions for Claude Code

## Source of truth: Notion
Project page: https://app.notion.com/p/42e2ab6ff77781b195cbf6bddf90500a

At the start of every session, read the page with the Notion connector, especially the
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
