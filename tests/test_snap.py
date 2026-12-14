"""Magnetic snapping logic (decision 2026-12-12), without macOS."""
import numpy as np

from gesture_control.config import AppConfig
from gesture_control.controller import Controller
from gesture_control.poses import Pose
from gesture_control.snap import Snapper

from test_controller import DT, Script, hand

ICON = (100.0, 100.0, 64.0, 64.0)       # center 132, 132
ROW = (0.0, 300.0, 900.0, 22.0)         # a wide list row: center y 311


def test_snaps_to_center_when_close_and_releases_with_hysteresis():
    s = Snapper(radius=28, release=44)
    s.set_targets([ICON])
    assert s.apply(50, 132) == (50, 132)                  # 50 pt away: free
    assert s.apply(80, 132) == (132, 132)                 # 20 pt away: snapped to the center
    assert s.apply(64, 132) == (132, 132)                 # 36 pt away: still held (hysteresis)
    assert s.apply(50, 132) == (50, 132)                  # 50 pt away: released


def test_shake_inside_target_does_not_move_the_cursor():
    s = Snapper()
    s.set_targets([ICON])
    rng = np.random.default_rng(0)
    pts = {s.apply(132 + rng.normal(0, 15), 132 + rng.normal(0, 15)) for _ in range(50)}
    assert pts == {(132.0, 132.0)}


def test_wide_row_snaps_vertically_only():
    s = Snapper()
    s.set_targets([ROW])
    assert s.apply(450, 305) == (450, 311)


def test_moves_to_neighbour_target_when_clearly_inside_it():
    right = (240.0, 100.0, 64.0, 64.0)                     # 76 pt apart: not crowded
    s = Snapper()
    s.set_targets([ICON, right])
    assert s.apply(170, 132) == (132, 132)
    assert s.apply(245, 132) == (272, 132)                # inside the neighbour: switch
    assert s.current == right


def test_crowded_targets_only_highlight():
    """Live test 9: among close targets the cursor hopped from center to center and felt
    stuck. With two or more separate targets in reach it moves freely."""
    right = (170.0, 100.0, 64.0, 64.0)                     # 6 pt gap
    s = Snapper()
    s.set_targets([ICON, right])
    assert s.apply(150, 140) == (150, 140) and s.current == ICON
    assert s.apply(168, 140) == (168, 140) and s.current is None
    assert s.apply(180, 140) == (180, 140) and s.current == right


def test_an_icon_inside_its_cell_is_one_target():
    cell = (96.0, 96.0, 72.0, 72.0)                        # contains ICON
    s = Snapper()
    s.set_targets([ICON, cell])
    assert s.apply(80, 132) == (132, 132)                 # still snaps


def test_controller_clicks_the_snapped_target():
    sc = Script().activate()
    sc.c.screen = (1000.0, 1000.0)
    sc.c.snapper = Snapper()
    sc.c.snapper.set_targets([(480.0, 480.0, 60.0, 60.0)])   # center 510, 510
    # Finger near (but not on) the target center, shaking a little.
    box = sc.c.cfg.control.box
    def near(i, n, pinch=0.8, pose=Pose.POINT):
        u, v = 0.49 + 0.01 * np.sin(i), 0.49
        x = box[0] + u * (box[2] - box[0])
        y = box[1] + v * (box[3] - box[1])
        h = hand(pose, x=x, y=y, pinch=pinch)
        return h
    sc.run(1.0, near)
    assert sc.c.cursor == (510.0, 510.0)
    assert sc.c.glow(sc.t).target == (480.0, 480.0, 60.0, 60.0)
    sc.run(0.2, lambda i, n: near(i, n, 0.15, Pose.PINCH))
    sc.run(0.2, near)
    clicks = [a for a in sc.actions if a.kind == "click"]
    assert len(clicks) == 1 and (clicks[0].x, clicks[0].y) == (510.0, 510.0)


def test_follows_a_target_that_grows_like_a_magnified_dock_icon():
    """Live test 6: the Dock highlight looked distorted; Dock icons change size as the
    cursor nears them, so the snapped frame must follow the new size."""
    s = Snapper()
    s.set_targets([ICON])
    s.apply(132, 132)
    grown = (92.0, 84.0, 80.0, 80.0)
    s.set_targets([grown])
    assert s.apply(132, 132) == (132.0, 124.0) and s.current == grown


def test_menu_bar_items_count_as_crowded_from_their_middle():
    """Live test 10: in the menu bar the cursor still hopped from item to item. From the
    middle of a 60 pt item its neighbours are 30 pt away: crowded, so no pull."""
    items = [(x, 0.0, 60.0, 24.0) for x in (100.0, 160.0, 220.0)]
    s = Snapper()
    s.set_targets(items)
    assert s.apply(190, 14) == (190, 14) and s.current == items[1]
    assert s.apply(205, 14) == (205, 14) and s.current == items[1]
