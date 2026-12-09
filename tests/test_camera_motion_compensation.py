"""Camera motion compensation: known synthetic motions must be recovered.

Synthetic scenes are smoothed noise (thermal-like: soft, low texture). Each
test moves the *camera* by a known transform and checks the estimate, or
checks that an impossible frame is flagged rather than guessed.
"""
import math

import cv2
import numpy as np
import pytest

from app.services.camera_motion_compensation import (
    CameraMotionCompensator,
    CameraState,
    CompensationConfig,
    align_previous,
)

H, W = 480, 640


def scene(seed=0, h=H * 2, w=W * 2):
    """A large soft-textured 'world' to point the camera at."""
    rng = np.random.default_rng(seed)
    base = rng.random((h // 8, w // 8)).astype(np.float32)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img += 0.15 * cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.5)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def view(world, cx, cy, scale=1.0, rot_deg=0.0):
    """What a camera centred on world point (cx, cy) sees."""
    m = cv2.getRotationMatrix2D((cx, cy), rot_deg, scale)
    m[0, 2] += W / 2 - cx
    m[1, 2] += H / 2 - cy
    return cv2.warpAffine(world, m, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def run(frames, fps=30.0, config=None):
    comp = CameraMotionCompensator(config)
    return [comp.update(f, i / fps) for i, f in enumerate(frames)]


def test_first_frame_is_init_and_not_reliable():
    out = run([view(scene(), 640, 480)])
    assert out[0].method == "init"
    assert out[0].reliable is False


def test_still_camera_reports_no_motion():
    world = scene()
    out = run([view(world, 640, 480)] * 10)
    m = out[-1]
    assert m.reliable
    assert abs(m.dx) < 0.2 and abs(m.dy) < 0.2
    assert m.state == CameraState.STATIONARY


@pytest.mark.parametrize("step", [3, 12, 40, 90])
def test_pan_is_recovered_at_small_and_large_steps(step):
    """Camera turns right by `step` px/frame: content slides left by `step`."""
    world = scene(1)
    frames = [view(world, 400 + i * step, 480) for i in range(6)]
    for m in run(frames)[1:]:
        assert m.reliable, m.to_dict()
        assert m.dx == pytest.approx(-step, abs=0.5)
        assert m.dy == pytest.approx(0.0, abs=0.5)


def test_pan_direction_is_named():
    world = scene(2)
    right = run([view(world, 400 + i * 10, 480) for i in range(15)])[-1]
    left = run([view(world, 900 - i * 10, 480) for i in range(15)])[-1]
    assert right.state == CameraState.PANNING_RIGHT
    assert left.state == CameraState.PANNING_LEFT


def test_tilt_direction_is_named():
    world = scene(3)
    up = run([view(world, 640, 700 - i * 8) for i in range(15)])[-1]
    down = run([view(world, 640, 300 + i * 8) for i in range(15)])[-1]
    assert up.state == CameraState.TILTING_UP
    assert down.state == CameraState.TILTING_DOWN


def test_smooth_zoom_is_recovered():
    world = scene(4)
    frames = [view(world, 640, 480, scale=1.0 + 0.01 * i) for i in range(12)]
    out = run(frames)
    for i, m in enumerate(out[1:], start=1):
        assert m.reliable
        assert m.scale == pytest.approx((1.0 + 0.01 * i) / (1.0 + 0.01 * (i - 1)), abs=0.003)
    assert out[-1].state == CameraState.ZOOMING_IN


def test_roll_is_recovered():
    world = scene(5)
    out = run([view(world, 640, 480), view(world, 640, 480, rot_deg=1.5)])
    assert out[1].reliable
    assert abs(out[1].rotation_deg) == pytest.approx(1.5, abs=0.15)


def test_digital_zoom_step_is_flagged_not_guessed():
    """A 2x digital zoom jump is not camera motion; it must not be trusted."""
    world = scene(6)
    out = run([view(world, 640, 480), view(world, 640, 480, scale=2.0)])
    assert out[1].reliable is False
    assert out[1].state == CameraState.LOST


def test_step_too_large_to_verify_is_flagged():
    """65% of the frame in one step: too little overlap to trust any match."""
    world = scene(13, h=H * 2, w=W * 3)
    out = run([view(world, 600, 480), view(world, 600 + 420, 480)])
    m = out[1]
    assert (not m.reliable) or abs(m.dx + 420) < 2.0


def test_featureless_frame_is_flagged_lost():
    flat = np.full((H, W), 120, np.uint8)
    out = run([flat, flat.copy()])
    assert out[1].reliable is False
    assert out[1].state == CameraState.LOST


def test_static_overlay_does_not_pin_the_estimate():
    """A burned-in crosshair must not make a panning camera look still."""
    world = scene(7)
    frames = []
    for i in range(5):
        f = view(world, 400 + i * 15, 480).copy()
        cv2.line(f, (200, 240), (440, 240), 255, 2)       # static reticle
        cv2.line(f, (320, 120), (320, 360), 255, 2)
        cv2.putText(f, "REC 00:01", (380, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
        frames.append(f)
    overlay = ((0.30, 0.48, 0.70, 0.52), (0.48, 0.24, 0.52, 0.76), (0.58, 0.78, 0.80, 0.86))
    out = run(frames, config=CompensationConfig(ignore_regions=overlay))
    for m in out[1:]:
        assert m.dx == pytest.approx(-15, abs=0.6)


def test_moving_object_does_not_drag_the_estimate():
    """A warm walker crossing a still scene is independent motion, not camera motion."""
    world = scene(8)
    frames = []
    for i in range(6):
        f = view(world, 640, 480).copy()
        cv2.rectangle(f, (100 + i * 20, 200), (140 + i * 20, 300), 250, -1)
        frames.append(f)
    for m in run(frames)[1:]:
        assert abs(m.dx) < 0.5 and abs(m.dy) < 0.5


def test_settling_after_a_pan_stops():
    """Stopped camera: SETTLING for about a second, then STATIONARY."""
    world = scene(9)
    frames = [view(world, 400 + i * 12, 480) for i in range(12)]
    frames += [frames[-1]] * 75                      # 2.5 s still
    out = run(frames)
    assert out[11].state == CameraState.PANNING_RIGHT
    still = [m.state for m in out[12:]]
    assert CameraState.SETTLING in still
    assert still[-1] == CameraState.STATIONARY
    # Stop is recognised promptly: panning ends within half a second.
    assert CameraState.PANNING_RIGHT not in still[15:]


def test_align_previous_cancels_the_pan():
    world = scene(10)
    a, b = view(world, 500, 480), view(world, 520, 480)
    comp = CameraMotionCompensator()
    comp.update(a, 0.0)
    m = comp.update(b, 1 / 30)
    aligned, valid = align_previous(a, m)
    v = valid > 0
    raw = np.abs(a.astype(int) - b.astype(int))[v].mean()
    fixed = np.abs(aligned.astype(int) - b.astype(int))[v].mean()
    assert fixed < raw * 0.1
    # The strip the camera has just turned onto has no previous data.
    assert not v[:, -15:].any()


def test_corrupt_and_resized_frames_do_not_crash():
    world = scene(11)
    comp = CameraMotionCompensator()
    comp.update(view(world, 640, 480), 0.0)
    assert comp.update(None, 0.03).reliable is False
    assert comp.update(np.zeros((0, 0), np.uint8), 0.06).reliable is False
    small = cv2.resize(view(world, 640, 480), (320, 240))
    assert comp.update(small, 0.09).method == "init"     # re-baselines, no crash


def test_motion_is_cheap_enough_for_real_time():
    world = scene(12)
    frames = [view(world, 400 + i * 5, 480) for i in range(30)]
    out = run(frames)
    times = sorted(m.elapsed_ms for m in out[1:])
    # Generous: a regression guard, not a benchmark (CI and shared machines are
    # noisy). Real timing is measured by scripts/eval_camera_motion.py.
    assert times[len(times) // 2] < 50.0       # median per 640x480 frame, CPU
