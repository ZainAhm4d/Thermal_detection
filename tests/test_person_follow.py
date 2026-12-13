"""Unit tests for the scan / follow decision logic in scripts/person_follow.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
serial = pytest.importorskip("serial")  # pan_control imports pyserial

from person_follow import FOLLOW, SCAN, VERIFY, FollowConfig, FollowController, shift_tracks  # noqa: E402


def person(cx, w=20, y1=200, h=60):
    return {"id": 1, "bbox": [int(cx - w / 2), y1, int(cx + w / 2), y1 + h]}


def make(**kw):
    kw = {"scan_mode": "sweep", **kw}       # steps tests ask for steps explicitly
    cfg = FollowConfig(frame_width=640, hfov_deg=6.2, limit_deg=90, speed_deg_s=9.0, **kw)
    return FollowController(cfg)


def test_default_scan_is_sweep():
    assert FollowConfig().scan_mode == "sweep"


def test_scan_steps_right_then_reverses_at_limit():
    c = make(scan_mode="steps")
    d = c.update(10.0, 0.0, False, 0.0, [], None)
    assert c.mode == SCAN and d.move_deg == pytest.approx(c.cfg.scan_step_frac * 6.2)
    d = c.update(20.0, 89.0, False, 0.0, [], None)          # 1 deg left before limit
    assert d.move_deg == pytest.approx(1.0)                 # clamped to the limit
    d = c.update(30.0, 90.0, False, 0.0, [], None)
    assert d.move_deg < 0 and "reversing" in d.events[0]


def test_scan_waits_for_settle_and_dwell():
    c = make(scan_mode="steps")
    assert c.update(1.0, 0.0, False, 0.5, [], None).move_deg is None    # just stopped
    assert c.update(1.0, 0.0, True, 0.0, [], None).move_deg is None     # still moving


def test_person_stops_scan_and_follows_right():
    c = make()
    d = c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9)
    assert c.mode == FOLLOW
    ppd = 640 / 6.2
    assert d.move_deg == pytest.approx(0.8 * (500 - 320) / ppd, rel=1e-3)
    assert d.move_deg > 0                                    # person right of centre -> RIGHT


def test_follow_left_and_deadband():
    c = make()
    assert c.update(5.0, 0.0, False, 1.0, [person(100)], 4.9).move_deg < 0
    c2 = make()
    assert c2.update(5.0, 0.0, False, 1.0, [person(330)], 4.9).move_deg is None   # centred
    assert c2.mode == FOLLOW


def test_follow_ignores_frames_from_before_the_move_settled():
    c = make()
    c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9)
    # motor finished at 5.5; a detection from 5.6 is not settled yet (settle 0.4)
    assert c.update(5.7, 1.0, False, 5.5, [person(500)], 5.6).move_deg is None


def test_follow_acts_once_per_view():
    c = make()
    assert c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9).move_deg is not None
    assert c.update(5.05, 1.0, False, 1.0, [person(500)], 4.9).move_deg is None   # same view


def test_reversed_mount_flips_direction():
    c = make(view_sign=-1)
    assert c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9).move_deg < 0


def test_lost_person_returns_to_scan():
    c = make()
    c.update(5.0, 0.0, False, 1.0, [person(330)], 4.9)
    d = c.update(9.0, 0.0, False, 1.0, [], 8.9)
    assert c.mode == SCAN and any("lost" in e for e in d.events)


def test_limit_blocks_follow():
    c = make()
    d = c.update(5.0, 90.0, False, 1.0, [person(600)], 4.9)
    assert d.move_deg is None and any("limit" in e for e in d.events)


def test_keeps_same_target_among_several():
    c = make()
    c.update(5.0, 0.0, False, 1.0, [person(300)], 4.9)        # target near centre, no move
    d = c.update(7.0, 0.0, False, 1.0, [person(120), person(340)], 6.9)
    assert c.target_x == pytest.approx(340, abs=1)
    assert d.move_deg is None


def test_shift_tracks_moves_kalman_state():
    import numpy as np

    class S:
        def __init__(self):
            self.mean = np.array([100.0, 50, 0.5, 60, 0, 0, 0, 0])
            self._tlwh = np.array([90.0, 20, 20, 60])

    class T:
        tracked_stracks = [S()]
        lost_stracks = [S()]

    t = T()
    shift_tracks(t, -30)
    assert t.tracked_stracks[0].mean[0] == 70 and t.lost_stracks[0]._tlwh[0] == 60


def test_target_that_does_not_move_with_camera_is_ignored():
    c = make()
    d = c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9)      # follow: moves right
    assert d.move_deg > 0
    # after the move the box is still at x=500 on screen -> it is a HUD marking
    d = c.update(7.0, d.move_deg, False, 6.0, [person(500), person(200)], 6.9)
    assert any("on-screen marking" in e for e in d.events)
    assert (c.target_box[0] + c.target_box[2]) / 2 == pytest.approx(200, abs=1)  # real person
    assert d.move_deg < 0                                        # and turns left toward them
    d = c.update(9.0, 0.0, False, 6.0, [person(500)], 8.9)       # marking alone: ignored
    assert d.move_deg is None


def test_scan_reverses_when_remainder_is_too_small_for_the_motor():
    # regression: stuck at -89.65 asking for a 0.35 deg step the motor ignores
    c = make(scan_mode="steps")
    c.scan_dir = -1
    d = c.update(10.0, -89.65, False, 0.0, [], None)
    assert d.move_deg is not None and d.move_deg > 0
    assert any("reversing" in e for e in d.events)


def test_scan_goes_to_the_end_instead_of_leaving_a_tiny_remainder():
    c = make(scan_mode="steps")
    d = c.update(10.0, 88.0, False, 0.0, [], None)               # 2.0 left, step ~2.17
    assert d.move_deg == pytest.approx(2.0)


def test_small_follow_correction_is_rounded_up_to_motor_minimum():
    c = make()
    d = c.update(5.0, 0.0, False, 1.0, [person(380)], 4.9)      # 60 px off: 0.47 deg needed
    assert d.move_deg == pytest.approx(c.cfg.min_move_deg)


def test_no_signal_detection():
    import numpy as np
    from person_follow import is_no_signal

    blue = np.zeros((480, 640, 3), np.uint8)
    blue[..., 0] = 255
    grey = np.full((480, 640, 3), 110, np.uint8)
    assert is_no_signal(blue) and not is_no_signal(grey)


def test_ignored_marking_spot_is_forgotten_after_a_while():
    c = make()
    d = c.update(5.0, 0.0, False, 1.0, [person(500)], 4.9)
    c.update(7.0, d.move_deg, False, 6.0, [person(500)], 6.9)    # flagged as marking
    assert c.overlay_points
    c.update(50.0, 0.0, False, 40.0, [person(500)], 49.9)        # 43 s later: a person there counts
    assert c.mode == FOLLOW and c.last_seen == 49.9


# ---------------------------------------------------------------- continuous sweep mode
def cand(cx, conf=0.7):
    return ([int(cx - 10), 200, int(cx + 10), 260], conf)


def test_sweep_starts_and_holds_until_the_end():
    c = make()
    d = c.update(1.0, 0.0, False, 0.0, [], None)
    assert d.sweep == 1 and d.move_deg is None
    d = c.update(2.0, 9.0, False, 0.0, [], None, sweeping=1)     # running: nothing to do
    assert d.sweep is None and not d.stop


def test_sweep_reverses_at_the_end():
    c = make()
    d = c.update(1.0, 89.6, False, 0.0, [], None)                 # watchdog stopped it at the end
    assert d.sweep == -1 and any("reversing" in e for e in d.events)


def test_sweep_stops_on_a_possible_person_in_two_frames():
    c = make()
    d = c.update(1.0, 10.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=0.95)
    assert not d.stop                                            # one frame is not enough
    d = c.update(1.1, 11.0, False, 0.0, [], None, sweeping=1, cands=[cand(250)], cand_t=1.05)
    assert d.stop and c.mode == VERIFY


def test_sweep_ignores_weak_or_far_apart_candidates():
    c = make()
    c.update(1.0, 10.0, False, 0.0, [], None, sweeping=1, cands=[cand(300, 0.4)], cand_t=0.95)
    d = c.update(1.1, 11.0, False, 0.0, [], None, sweeping=1, cands=[cand(300, 0.4)], cand_t=1.05)
    assert not d.stop                                            # below cand_conf
    c.update(2.0, 12.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=2.0)
    d = c.update(3.0, 13.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=3.0)
    assert not d.stop                                            # 1 s apart: not within window


def test_verify_confirms_then_follows():
    c = make()
    c.update(1.0, 10.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=0.95)
    c.update(1.1, 11.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=1.05)
    # motor stopped at 1.15; settled frame at 1.6 shows a confirmed person on the right
    d = c.update(1.7, 11.2, False, 1.15, [person(500)], 1.6)
    assert c.mode == FOLLOW and d.move_deg is not None and d.sweep is None


def test_verify_times_out_and_sweep_resumes_ignoring_the_same_object():
    c = make()
    c.update(1.0, 10.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=0.95)
    c.update(1.1, 11.0, False, 0.0, [], None, sweeping=1, cands=[cand(300)], cand_t=1.05)
    assert c.update(2.0, 11.2, False, 1.15, [], 1.9).sweep is None          # still checking
    d = c.update(3.2, 11.2, False, 1.15, [], 3.1)                           # 0.3 + 1.5 s passed
    assert c.mode == SCAN and d.sweep == 1
    # the same false object is still in view right after resuming: ignored
    c.update(3.3, 11.5, False, 1.15, [], None, sweeping=1, cands=[cand(330)], cand_t=3.25)
    d = c.update(3.4, 12.0, False, 1.15, [], None, sweeping=1, cands=[cand(300)], cand_t=3.35)
    assert not d.stop


def test_sweep_is_stopped_if_running_while_following():
    c = make()
    c.mode = FOLLOW
    c.last_seen = 1.0
    assert c.update(1.5, 0.0, False, 0.0, [], None, sweeping=1).stop

def test_sweep_reverses_within_end_tolerance():
    # regression: the limit watchdog stops ~0.5 deg before the end; that must count as
    # "at the end" (it used to park there, asking for a sweep the motor refused)
    c = make()
    d = c.update(1.0, 89.2, False, 0.0, [], None)
    assert d.sweep == -1
    c2 = make()
    c2.scan_dir = -1
    assert c2.update(1.0, -89.4, False, 0.0, [], None).sweep == 1


# ---------------------------------------------------------------- tilt (up / down)
def tperson(cx, cy, w=20, h=60):
    return {"id": 1, "bbox": [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]}


def make_tilt(**kw):
    return make(**{"frame_height": 480, "tilt_view_sign": 1, "tilt_speed_deg_s": 5.0, **kw})


def test_tilt_off_without_calibration():
    c = make()                                                   # tilt_view_sign 0: unknown
    assert c.update(5.0, 0.0, False, 1.0, [tperson(320, 440)], 4.9).tilt_deg is None


def test_tilt_down_when_person_leaves_at_the_bottom():
    c = make_tilt()
    d = c.update(5.0, 0.0, False, 1.0, [tperson(320, 430)], 4.9)
    assert d.move_deg is None and d.tilt_deg is not None and d.tilt_deg < 0


def test_tilt_up_when_person_leaves_at_the_top():
    c = make_tilt()
    d = c.update(5.0, 0.0, False, 1.0, [tperson(320, 50)], 4.9)
    assert d.tilt_deg is not None and d.tilt_deg > 0
    assert d.tilt_deg <= c.cfg.tilt_max_deg


def test_no_tilt_when_vertically_centred_or_while_panning():
    c = make_tilt()
    assert c.update(5.0, 0.0, False, 1.0, [tperson(320, 260)], 4.9).tilt_deg is None
    c2 = make_tilt()
    d = c2.update(5.0, 0.0, False, 1.0, [tperson(560, 440)], 4.9)    # far right AND low
    assert d.move_deg is not None and d.tilt_deg is None             # pan first, tilt later


def test_tilt_reversed_mount_and_limit():
    c = make_tilt(tilt_view_sign=-1)
    assert c.update(5.0, 0.0, False, 1.0, [tperson(320, 50)], 4.9).tilt_deg < 0
    c2 = make_tilt()
    d = c2.update(5.0, 0.0, False, 1.0, [tperson(320, 50)], 4.9, tilt_angle=15.0)
    assert d.tilt_deg is None and any("tilt limit" in e for e in d.events)


# ---------------------------------------------------------------- never stuck
def test_target_that_never_moves_is_given_up_and_ignored():
    c = make(static_timeout_s=30.0)
    t = 5.0
    c.update(t, 0.0, False, 1.0, [person(330)], t - 0.1)
    while t < 40.0:
        t += 1.0
        d = c.update(t, 0.0, False, 1.0, [person(330)], t - 0.1)
        if c.mode == SCAN:
            break
    assert c.mode == SCAN and any("has not moved" in e for e in d.events)
    assert d.sweep is None                                       # starts sweeping next update
    # the same object at the same direction is ignored now: no stop, no follow
    d = c.update(t + 1, 0.0, False, 1.0, [person(330)], t + 0.9)
    assert c.mode == SCAN and d.sweep is not None
    # a person somewhere else is still followed
    d = c.update(t + 2, 0.0, False, 1.0, [person(560)], t + 1.9)
    assert c.mode == FOLLOW


def test_moving_person_is_not_given_up():
    c = make(static_timeout_s=30.0)
    for i in range(40):
        # person walks: the motor follows them, so the bearing keeps changing
        c.update(5.0 + i, i * 1.0, False, 1.0, [person(330)], 4.9 + i)
    assert c.mode == FOLLOW


def test_shift_tracks_moves_y_too():
    import numpy as np

    class S:
        def __init__(self):
            self.mean = np.array([100.0, 50, 0.5, 60, 0, 0, 0, 0])
            self._tlwh = np.array([90.0, 20, 20, 60])

    class T:
        tracked_stracks = [S()]
        lost_stracks = []

    t = T()
    shift_tracks(t, 0, 25)
    assert t.tracked_stracks[0].mean[1] == 75 and t.tracked_stracks[0]._tlwh[1] == 45


def test_thermal_picture_is_told_apart_from_webcam_colour():
    import numpy as np
    from person_follow import is_thermal_like

    rng = np.random.default_rng(0)
    g = rng.integers(40, 200, (480, 640), dtype=np.uint8)
    grey = np.dstack([g, g, g])
    colour = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert is_thermal_like(grey) and not is_thermal_like(colour)


def test_relay_off_is_retried_until_confirmed():
    import pan_control

    pc = pan_control.PanController.__new__(pan_control.PanController)
    pc.dry_run, pc.verbose = False, False

    class Ser:
        def reset_input_buffer(self):
            pass

    pc.ser = Ser()
    replies = iter(["Rel\x8ay 2 O", "", "garbage", "", "Relay 2 OFF"])
    sent = []

    def fake_send(cmd):
        sent.append(cmd)
        return "" if cmd == "alloff" else next(replies)

    pc._send = fake_send
    assert pc._ensure_off(2)
    assert sent.count("2off") == 5 and "alloff" in sent

def test_standing_person_is_followed_as_long_as_detected_by_default():
    # regression: a person standing still was dropped after 30 s ("has not moved")
    c = make()
    for i in range(240):                                         # 2 minutes, a view every 0.5 s
        t = 5.0 + i * 0.5
        d = c.update(t, 0.0, False, 1.0, [person(330)], t - 0.1)
        assert c.mode == FOLLOW and d.sweep is None and not d.stop
