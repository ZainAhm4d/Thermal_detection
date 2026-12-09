"""Scene-motion analyzer: exact transforms between tracked frames, fusion with
YOLO tracks, epoch breaks, threading and config wiring. Synthetic frames."""
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.models.config import SceneMotionConfig
from app.services.scene_motion import (
    SceneMotionAnalyzer,
    SceneMotionSettings,
    settings_from_config,
)

FPS = 15.0
H, W = 240, 320


def texture(seed=0, h=H + 200, w=W + 600):
    rng = np.random.default_rng(seed)
    t = rng.normal(0, 1, (h, w)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 3)
    t = cv2.normalize(t, None, 40, 180, cv2.NORM_MINMAX)
    return t.astype(np.uint8)


def frame_at(bg, pan_x, blob_x=None, blob_y=120):
    f = bg[100:100 + H, 300 + pan_x:300 + pan_x + W].copy()
    if blob_x is not None:
        x = int(round(blob_x - pan_x))           # world position -> image
        cv2.rectangle(f, (x, blob_y), (x + 8, blob_y + 20), 250, -1)
    return f


def run(an, n, pan_per_frame=0, blob_speed=None):
    bg = texture()
    snaps = []
    for i in range(n):
        blob = None if blob_speed is None else 100 + blob_speed * i
        snaps.append(an.process(frame_at(bg, int(pan_per_frame * i), blob), i / FPS))
    return snaps


def test_transform_between_tracked_frames_is_the_sum_of_steps():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 20, pan_per_frame=3)
    m = SceneMotionAnalyzer.motion_between(snaps[5], snaps[17])
    assert m.reliable
    # content slides left 3 px per frame -> 12 frames = -36 px
    assert m.matrix[0][2] == pytest.approx(-36.0, abs=1.5)
    assert m.matrix[1][2] == pytest.approx(0.0, abs=1.0)


def test_first_frame_has_no_transform_and_same_frame_is_identity():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 3)
    assert SceneMotionAnalyzer.motion_between(None, snaps[0]) is None
    same = SceneMotionAnalyzer.motion_between(snaps[2], snaps[2])
    assert same.reliable and np.allclose(same.matrix, np.eye(3))


def test_lost_continuity_starts_a_new_epoch():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 5)
    blank = an.process(np.full((H, W), 90, np.uint8), 5 / FPS)   # featureless
    assert blank.epoch != snaps[-1].epoch
    m = SceneMotionAnalyzer.motion_between(snaps[-1], blank)
    assert m.reliable is False and m.matrix is None


def test_unexplained_mover_alerts_once_as_unidentified_movement():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 45, blob_speed=1.5)              # 3 s, 22 px/s
    alerts = an.after_inference(snaps[-1], [])
    assert [a.state.value for a in alerts] == ["unidentified_movement"]
    assert an.after_inference(snaps[-1], []) == []   # rate-limited


def test_mover_inside_a_yolo_track_is_explained_and_silent():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 45, blob_speed=1.5)
    x = 100 + 1.5 * 44
    yolo = [SimpleNamespace(track_id=1, state=SimpleNamespace(value="human"),
                            bbox=(int(x) - 2, 116, int(x) + 12, 144))]
    assert an.after_inference(snaps[-1], yolo) == []
    assert an._explained                          # stays explained afterwards
    assert an.after_inference(snaps[-1], []) == []


def test_static_scene_during_a_pan_raises_nothing():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 45, pan_per_frame=4)
    assert an.after_inference(snaps[-1], []) == []


def test_threaded_submit_processes_frames_and_stops():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS), "cam")
    bg = texture()
    an.start()
    try:
        t0 = time.time()
        for i in range(10):
            an.submit(frame_at(bg, i), t0 + i / FPS)
            time.sleep(0.03)
        deadline = time.time() + 2.0
        while an.latest() is None and time.time() < deadline:
            time.sleep(0.01)
        assert an.latest() is not None
    finally:
        an.stop()
    assert an._thread is None


def test_submit_decimates_to_analysis_fps():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=10.0))
    f = np.zeros((H, W), np.uint8)
    an.submit(f, 0.0)
    an._pending = None
    an.submit(f, 0.03)                               # too soon for 10 fps
    assert an._pending is None
    an.submit(f, 0.1)
    assert an._pending is not None


def test_config_defaults_off_and_builds_settings():
    cfg = SceneMotionConfig()
    assert cfg.enabled is False and cfg.mount_control == "off"
    s = settings_from_config(cfg)
    assert s.mount is None and s.overlay == "none"
    dry = settings_from_config(SceneMotionConfig(mount_control="dry_run", overlay="skua_lr",
                                                 half_resolution=True))
    assert dry.mount is not None and dry.mount_transport is None
    an = SceneMotionAnalyzer(dry)
    assert an.mount is not None and an.detector.config.work_scale == 0.5
    assert len(an.compensator.config.ignore_regions) > 0


def test_mount_dry_run_scans_without_tracks():
    an = SceneMotionAnalyzer(settings_from_config(SceneMotionConfig(mount_control="dry_run")))
    run(an, 30)
    assert an.mount.transport.sent                   # decided presses, sent nowhere


def test_movement_seen_during_a_pan_is_not_reported_by_default():
    an = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS))
    snaps = run(an, 45, pan_per_frame=3, blob_speed=4.5)     # mover while panning
    assert any(t.confirmed for t in an.tracker.tracks.values())
    assert an.after_inference(snaps[-1], []) == []
    loose = SceneMotionAnalyzer(SceneMotionSettings(analysis_fps=FPS, alerts_static_only=False))
    snaps = run(loose, 45, pan_per_frame=3, blob_speed=4.5)
    assert loose.after_inference(snaps[-1], [])
