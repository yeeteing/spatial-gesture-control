import numpy as np

from gesture_control.calibrate import STEPS, Calibrator, analyze_calibration, load_samples, write_calibration
from gesture_control.config import AppConfig
from synth import FIST, OPEN, POINT, make_hand

POSES = {
    "right_palm": dict(curl=OPEN, handedness="Right", facing="palm"),
    "right_back": dict(curl=OPEN, handedness="Right", facing="back"),
    "left_palm": dict(curl=OPEN, handedness="Left", facing="palm"),
    "point": dict(curl=POINT, handedness="Right"),
    "pinch": dict(pinch="index", curl={"ring": 0.3, "pinky": 0.3}, handedness="Right"),
    "pinch_two": dict(pinch="two", curl={"ring": 1, "pinky": 1}, handedness="Right"),
    "fist": dict(curl=FIST, handedness="Right"),
    "relaxed": dict(curl={"index": 0.5, "middle": 0.5, "ring": 0.5, "pinky": 0.5}, handedness="Right"),
}


def fake_session(swap_labels: bool, n: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    samples = {}
    t = 0.0
    for step in STEPS:
        rows = []
        for _ in range(n):
            h = make_hand(noise=0.0008, rng=rng, **POSES[step.key])
            if swap_labels:  # what MediaPipe would report if its labels were swapped
                h.handedness = "Left" if h.handedness == "Right" else "Right"
            rows.append((t, h))
            t += 1 / 30
        samples[step.key] = rows
    return samples


def test_detects_swapped_labels_and_keeps_facing():
    report, sugg = analyze_calibration(fake_session(swap_labels=True), AppConfig())
    assert sugg["tracker"]["invert_handedness"] is True
    assert sugg["pose"]["invert_palm_facing"] is False
    assert "left/right" in report


def test_correct_labels_are_left_alone_and_thresholds_separate_poses():
    report, sugg = analyze_calibration(fake_session(swap_labels=False), AppConfig())
    p = sugg["pose"]
    assert sugg["tracker"]["invert_handedness"] is False
    assert p["finger_extended_max_pip_deg"] < p["finger_curled_min_pip_deg"]
    assert p["pinch_on_ratio"] < p["pinch_off_ratio"]
    after = report.split("before -> after")[1]
    for key in ("right_palm", "point", "pinch", "fist"):
        line = next(l for l in after.splitlines() if l.strip().startswith(key))
        # the first frames of a step are the stabilizer delay (3 frames), so 85% of 20 is the floor
        assert int(line.split("->")[1].strip().rstrip("%")) >= 85, line


def test_calibrator_timing_and_roundtrip(tmp_path):
    cal = Calibrator(ready_s=1.0, capture_s=1.0)
    t = 0.0
    hand = make_hand(OPEN)
    while not cal.update(t, [hand])["done"]:
        t += 0.1
    # only capture windows are collected: about 10 frames per step
    assert all(8 <= len(v) <= 11 for v in cal.samples.values())
    path = tmp_path / "cal.jsonl"
    cal.save(path)
    loaded = load_samples(path)
    assert {k: len(v) for k, v in loaded.items()} == {k: len(v) for k, v in cal.samples.items()}
    out = tmp_path / "calibration.toml"
    write_calibration({"tracker": {"invert_handedness": True}, "pose": {"pinch_on_ratio": 0.25}}, out)
    text = out.read_text()
    assert "invert_handedness = true" in text and "pinch_on_ratio = 0.25" in text


def test_waits_for_hand_before_first_step():
    cal = Calibrator(ready_s=1.0, capture_s=1.0)
    hand = make_hand(OPEN)
    for i in range(30):  # 3 s without a hand: nothing starts
        assert cal.update(i * 0.1, [])["phase"] == "waiting"
    st = cal.update(3.0, [hand])
    assert st["phase"] == "ready" and st["index"] == 0


def test_rejects_settings_that_make_a_step_worse():
    """Regression from the first live calibration: a 'pinch' step whose fingers never
    closed must not let two finger pinch settings swallow the single pinch."""
    samples = fake_session(swap_labels=False)
    rng = np.random.default_rng(5)
    # single pinch that only half closes and keeps the middle finger near the thumb
    samples["pinch"] = [(i / 30, make_hand(pinch="two", noise=0.0008, rng=rng)) for i in range(20)]
    report, sugg = analyze_calibration(samples, AppConfig())
    after = report.split("before -> after")[1]
    for line in after.splitlines()[1:]:
        if "->" in line:
            b, a = (int(x.strip().rstrip("%")) for x in line.split()[1:4:2])
            assert a >= b - 5, line


def test_calibration_baseline_ignores_previous_calibration(tmp_path, monkeypatch):
    from gesture_control import config as C
    cal = tmp_path / "calibration.toml"
    cal.write_text("[pose]\npinch_middle_on_ratio = 0.9\n")
    monkeypatch.setattr(C, "CALIBRATION_CONFIG", cal)
    monkeypatch.setattr(C, "LOCAL_CONFIG", tmp_path / "missing.toml")
    assert C.load_config().pose.pinch_middle_on_ratio == 0.9
    assert C.load_config(include_calibration=False).pose.pinch_middle_on_ratio != 0.9
