# Recordings

Hand landmark numbers from live tests and calibrations (one JSON line per camera frame).
No images: recordings never contain camera footage.

Files are stored gzip compressed (`.jsonl.gz`); the app reads both forms, e.g.
`./run.sh --replay recordings/phase2e.jsonl.gz`.

Add a new recording after a test:

```bash
./scripts/push_recording.sh recordings/phase2f.jsonl "live test 6, what you tried and what you saw"
```

It compresses the file, commits only that file with a `test:` message, and pushes.
Revisit where recordings live if this folder grows past about 100 MB (`du -sh recordings`).
