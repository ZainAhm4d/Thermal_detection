"""Mount control against a simulated pan head.

The simulator turns at a fixed speed while a button is held (like the real
motor), and reports the content shift a camera-motion estimator would see.
A simulated person stands at a fixed world bearing.
"""
from types import SimpleNamespace

import pytest

from app.services.mount_controller import (
    MountCommand,
    MountConfig,
    MountController,
    MountMode,
    NullTransport,
)

FPS = 25.0


class SimMount:
    """Transport + physics: holds a button for its duration at fixed speed."""

    def __init__(self, speed_deg_s=7.5):
        self.speed = speed_deg_s
        self.angle = 0.0
        self.tilt = 0.0
        self.pressed = None
        self.until = -1.0
        self.now = 0.0
        self.sent = []

    def press(self, command, duration_s):
        self.pressed, self.until = command, self.now + duration_s
        self.sent.append((self.now, command, duration_s))

    def step(self, dt):
        moved = 0.0
        if self.pressed is not None and self.now < self.until:
            sign = {MountCommand.RIGHT: 1, MountCommand.LEFT: -1}.get(self.pressed, 0)
            moved = sign * self.speed * min(dt, self.until - self.now)
            self.angle += moved
        self.now += dt
        return moved


def motion(moved_deg, cfg, dt):
    ppd = cfg.frame_width_px / cfg.hfov_deg
    dx = -moved_deg * ppd                     # turning right slides content left
    return SimpleNamespace(reliable=True, dx=dx, dy=0.0, scale=1.0,
                           velocity_px_s=(dx / dt, 0.0))


def person(track_id, bearing_deg, mount_angle, cfg, width=10, height=28):
    ppd = cfg.frame_width_px / cfg.hfov_deg
    x = cfg.frame_width_px / 2 + (bearing_deg - mount_angle) * ppd
    if not (0 <= x < cfg.frame_width_px):
        return None
    return SimpleNamespace(track_id=track_id, state=SimpleNamespace(value="human"),
                           bbox=(int(x - width / 2), 200, int(x + width / 2), 200 + height))


def run(ctrl, sim, seconds, target_bearing=None, on_frame=None):
    cfg = ctrl.cfg
    dt = 1.0 / FPS
    statuses = []
    for _ in range(int(seconds * FPS)):
        moved = sim.step(dt)
        tracks = []
        if target_bearing is not None:
            p = person(7, target_bearing, sim.angle, cfg)
            if p is not None:
                tracks.append(p)
        if on_frame:
            on_frame(sim.now)
        statuses.append(ctrl.update(sim.now, motion(moved, cfg, dt), tracks))
    return statuses


def test_bearing_estimate_follows_the_mount():
    sim = SimMount()
    ctrl = MountController(sim, MountConfig(arc_left_deg=-10, arc_right_deg=10))
    run(ctrl, sim, 30)
    assert ctrl.bearing.bearing == pytest.approx(sim.angle, abs=0.05)


def test_scan_sweeps_and_reverses_within_the_arc():
    sim = SimMount()
    cfg = MountConfig(arc_left_deg=-10, arc_right_deg=10, scan_dwell_s=0.5)
    ctrl = MountController(sim, cfg)
    angles = []
    run(ctrl, sim, 60, on_frame=lambda t: angles.append(sim.angle))
    assert max(angles) >= 10 and min(angles) <= -10          # reached both ends
    assert max(angles) < 10 + 7.5 * cfg.scan_step_s + 0.1    # ...and turned back
    assert min(angles) > -10 - 7.5 * cfg.scan_step_s - 0.1


def test_scan_pauses_at_each_stop():
    sim = SimMount()
    cfg = MountConfig(scan_dwell_s=3.0)
    ctrl = MountController(sim, cfg)
    run(ctrl, sim, 20)
    starts = [t for t, _, _ in sim.sent]
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(g >= cfg.scan_step_s + cfg.scan_dwell_s - 0.05 for g in gaps)


def test_follow_recentres_a_confirmed_person_in_short_presses():
    sim = SimMount()
    cfg = MountConfig(scan_enabled=False)
    ctrl = MountController(sim, cfg)
    statuses = run(ctrl, sim, 10, target_bearing=2.0)        # 2 deg right: ~206 px off
    assert statuses[-1].mode == MountMode.FOLLOW
    assert all(cfg.follow_min_press_s <= d <= cfg.follow_max_press_s for _, _, d in sim.sent)
    assert all(c == MountCommand.RIGHT for _, c, _ in sim.sent)
    ppd = cfg.frame_width_px / cfg.hfov_deg
    assert abs((2.0 - sim.angle) * ppd) <= cfg.follow_deadband_frac * cfg.frame_width_px


def test_centred_person_is_left_alone():
    sim = SimMount()
    ctrl = MountController(sim, MountConfig(scan_enabled=False))
    run(ctrl, sim, 5, target_bearing=0.1)
    assert sim.sent == []


def test_lost_person_returns_to_scan():
    sim = SimMount()
    cfg = MountConfig(lost_s=2.0)
    ctrl = MountController(sim, cfg)
    run(ctrl, sim, 3, target_bearing=0.0)
    assert ctrl.mode == MountMode.FOLLOW
    statuses = run(ctrl, sim, 3)                             # nobody any more
    assert ctrl.mode == MountMode.SCAN
    assert any("back to scan" in e for s in statuses for e in s.events)


def test_operator_remote_takes_priority_for_the_hold_time():
    sim = SimMount()
    cfg = MountConfig(operator_hold_s=60.0)
    ctrl = MountController(sim, cfg)
    run(ctrl, sim, 2)
    ctrl.operator_heard(sim.now)
    n = len(sim.sent)
    statuses = run(ctrl, sim, 30, target_bearing=2.0)        # even with a person off-centre
    assert len(sim.sent) == n
    assert all(s.mode == MountMode.OPERATOR for s in statuses)
    assert not any(s.uncommanded_motion for s in statuses)
    run(ctrl, sim, 35)
    assert ctrl.mode in (MountMode.SCAN, MountMode.FOLLOW)
    assert len(sim.sent) > n


def test_picture_moving_without_a_command_is_flagged():
    cfg = MountConfig(scan_enabled=False)
    ctrl = MountController(NullTransport(), cfg)
    ppd = cfg.frame_width_px / cfg.hfov_deg
    s = None
    for i in range(50):
        m = SimpleNamespace(reliable=True, dx=-3 * ppd / FPS, dy=0.0, scale=1.0,
                            velocity_px_s=(-3 * ppd, 0.0))           # 3 deg/s, uncommanded
        s = ctrl.update(10 + i / FPS, m, [])
    assert s.uncommanded_motion
    assert any("no command" in e for e in s.events)


def test_own_presses_are_not_flagged_as_uncommanded():
    sim = SimMount()
    ctrl = MountController(sim, MountConfig(scan_dwell_s=0.5))
    statuses = run(ctrl, sim, 20)
    assert len(sim.sent) > 3
    assert not any(s.uncommanded_motion for s in statuses)


def test_disabled_controller_sends_nothing():
    sim = SimMount()
    ctrl = MountController(sim, MountConfig(enabled=False))
    statuses = run(ctrl, sim, 10, target_bearing=2.0)
    assert sim.sent == [] and statuses[-1].mode == MountMode.IDLE
