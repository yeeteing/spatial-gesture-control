import numpy as np
import pytest

from gesture_control.config import PoseConfig
from gesture_control.features import CURLED, EXTENDED, compute_features
from gesture_control.poses import PinchLatch, Pose, PoseStabilizer, classify
from synth import FIST, OPEN, POINT, make_hand

CFG = PoseConfig()


def pose_of(hand, cfg=CFG):
    f = compute_features(hand, cfg)
    idx = f.pinch_index < cfg.pinch_on_ratio
    mid = f.pinch_middle < cfg.pinch_middle_on_ratio
    return classify(f, idx, mid, cfg), f


@pytest.mark.parametrize("handedness", ["Right", "Left"])
@pytest.mark.parametrize("facing", ["palm", "back"])
def test_open_palm_all_fingers_extended(handedness, facing):
    pose, f = pose_of(make_hand(OPEN, handedness=handedness, facing=facing))
    assert all(f.fingers[x] == EXTENDED for x in ("index", "middle", "ring", "pinky"))
    assert pose == Pose.OPEN_PALM


@pytest.mark.parametrize("handedness", ["Right", "Left"])
@pytest.mark.parametrize("facing", ["palm", "back"])
def test_palm_orientation(handedness, facing):
    _, f = pose_of(make_hand(OPEN, handedness=handedness, facing=facing))
    assert f.facing == facing
    assert f.direction == "up"


def test_relaxed_open_hand_is_open_palm():
    """Regression from real photos and the first live run: relaxed open hands bend
    30 to 40 degrees at the knuckles and the fingertip joint estimate is noisy."""
    relaxed = {n: (38, 25, 45) for n in ("index", "middle", "ring", "pinky")}
    pose, f = pose_of(make_hand(OPEN, joints=relaxed))
    assert pose == Pose.OPEN_PALM


def test_point_with_relaxed_index():
    joints = {"index": (35, 20, 40)}
    pose, _ = pose_of(make_hand(POINT, joints=joints))
    assert pose == Pose.POINT


def test_fist():
    pose, f = pose_of(make_hand(FIST))
    assert all(f.fingers[x] == CURLED for x in ("index", "middle", "ring", "pinky"))
    assert pose == Pose.FIST


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_point(handedness):
    pose, f = pose_of(make_hand(POINT, handedness=handedness))
    assert f.fingers["index"] == EXTENDED
    assert pose == Pose.POINT


def test_victory_is_not_point():
    pose, _ = pose_of(make_hand({"ring": 1, "pinky": 1, "thumb": 1}))
    assert pose == Pose.NONE


def test_pinch_index():
    pose, f = pose_of(make_hand(pinch="index", curl={"ring": 1, "pinky": 1}))
    assert f.pinch_index < CFG.pinch_on_ratio
    assert pose == Pose.PINCH


def test_pinch_two():
    pose, f = pose_of(make_hand(pinch="two", curl={"ring": 1, "pinky": 1}))
    assert f.pinch_index < CFG.pinch_on_ratio and f.pinch_middle < CFG.pinch_middle_on_ratio
    assert pose == Pose.PINCH_TWO


def test_pinch_with_middle_near_thumb_but_apart_from_index_is_single_pinch():
    """Regression: a curled middle finger touching the thumb must not become a secondary click."""
    hand = make_hand(pinch="index", curl={"ring": 1, "pinky": 1})
    f = compute_features(hand, CFG)
    f.pinch_middle = 0.2          # middle tip near the thumb...
    f.index_middle_gap = 1.0      # ...but far from the index tip
    assert classify(f, True, True, CFG) == Pose.PINCH


def test_fist_with_thumb_over_fingers_is_not_a_pinch():
    """Regression: curled index tip touches the thumb in a fist."""
    hand = make_hand(FIST)
    f = compute_features(hand, CFG)
    assert f.index_reach < CFG.pinch_min_index_reach
    assert classify(f, True, False, CFG) == Pose.FIST


def test_features_are_scale_invariant():
    """Same pose near (big) and far (small) from the camera gives the same ratios."""
    a = compute_features(make_hand(pinch="index", scale=1.0), CFG)
    b = compute_features(make_hand(pinch="index", scale=0.4), CFG)
    assert a.pinch_index == pytest.approx(b.pinch_index, rel=1e-6)
    assert a.bends["index"] == pytest.approx(b.bends["index"], rel=1e-6)


def test_noisy_landmarks_still_classified():
    rng = np.random.default_rng(0)
    results = [pose_of(make_hand(POINT, noise=0.0015, rng=rng))[0] for _ in range(50)]
    assert results.count(Pose.POINT) >= 45


def test_pinch_latch_hysteresis():
    latch = PinchLatch(0.30, 0.42)
    seq = [0.5, 0.35, 0.29, 0.35, 0.40, 0.43, 0.31, 0.25]
    out = [latch.update(r) for r in seq]
    assert out == [False, False, True, True, True, False, False, True]


def test_stabilizer_requires_consecutive_frames():
    st = PoseStabilizer(stable_frames=3, window=10)
    assert st.update(Pose.POINT)[0] == Pose.NONE
    assert st.update(Pose.POINT)[0] == Pose.NONE
    assert st.update(Pose.POINT)[0] == Pose.POINT
    # A single glitch frame does not change the reported pose.
    assert st.update(Pose.FIST)[0] == Pose.POINT
    assert st.update(Pose.POINT)[0] == Pose.POINT
    pose, conf = st.update(Pose.POINT, quality=0.5)
    assert pose == Pose.POINT and 0 < conf < 0.5


def test_image_pinch_ratio_survives_hand_pointing_at_camera():
    """Hand angle test (2026-12-12): with the fingers pointing at the camera the 2D wrist to
    knuckle length shrinks, which used to inflate the image pinch ratio and lose the pinch."""
    import numpy as np
    from gesture_control.features import image_distance_ratio
    from gesture_control.hand import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP, THUMB_TIP, WRIST
    w = np.zeros((21, 3))
    w[WRIST] = (0, 0, 0)
    w[MIDDLE_MCP] = (0, -0.09, 0)
    w[INDEX_MCP] = (0.022, -0.085, 0)
    w[PINKY_MCP] = (-0.03, -0.075, 0)
    w[INDEX_TIP] = (0.02, -0.16, 0)
    w[THUMB_TIP] = (0.03, -0.155, 0)            # 3D ratio about 0.12: a clear pinch
    a = np.radians(80)                          # tip the fingers toward the camera
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rw = w @ R.T
    lm = np.zeros((21, 3))
    lm[:, :2] = 0.5 + rw[:, :2] * 3.0          # orthographic projection, square image
    size = (1000, 1000)
    r3 = np.linalg.norm(w[THUMB_TIP] - w[INDEX_TIP]) / np.linalg.norm(w[MIDDLE_MCP] - w[WRIST])
    old = image_distance_ratio(lm, size, THUMB_TIP, INDEX_TIP)
    new = image_distance_ratio(lm, size, THUMB_TIP, INDEX_TIP, rw)
    assert old > 0.3                            # the old measure no longer saw a pinch
    assert new <= r3 + 0.02                     # the new one stays at the true ratio


@pytest.mark.parametrize("ring,pinky", [("partial", "partial"), ("extended", "partial"),
                                        ("partial", "extended")])
def test_relaxed_point_with_ring_and_pinky_half_curled(ring, pinky):
    """Live test 8 (phase2h): a relaxed point holds ring and pinky half curled, and a hand
    turned sideways reads the ring as out; 26% of pointing frames were lost."""
    f = compute_features(make_hand(POINT), CFG)
    f.fingers.update(index=EXTENDED, middle=CURLED, ring=ring, pinky=pinky)
    assert classify(f, False, False, CFG) == Pose.POINT


def test_ring_and_pinky_out_is_not_point():
    f = compute_features(make_hand(POINT), CFG)
    f.fingers.update(index=EXTENDED, middle=CURLED, ring=EXTENDED, pinky=EXTENDED)
    assert classify(f, False, False, CFG) != Pose.POINT
