"""Independent motion detection: camera motion removed, real movement kept.

Scenes are soft synthetic textures with sensor noise. The camera motion is
estimated by the real compensator (not handed in), so these are end-to-end
checks of compensation + detection together.
"""
import cv2
import numpy as np

from app.services.camera_motion_compensation import CameraMotionCompensator
from app.services.intrusion_motion_detector import (
    IndependentMotionDetector,
    MotionDetectorConfig,
)

H, W = 480, 640
RNG = np.random.default_rng(0)


def world(seed=0, h=H * 2, w=W * 3):
    rng = np.random.default_rng(seed)
    base = rng.random((h // 8, w // 8)).astype(np.float32)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.normalize(img, None, 20, 200, cv2.NORM_MINMAX)


def view(wld, cx, cy, scale=1.0, noise=2.0, blobs=()):
    m = cv2.getRotationMatrix2D((cx, cy), 0, scale)
    m[0, 2] += W / 2 - cx
    m[1, 2] += H / 2 - cy
    img = cv2.warpAffine(wld, m, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    for (x, y, bw, bh) in blobs:          # warm bodies, image coordinates
        cv2.ellipse(img, (int(x), int(y)), (int(bw / 2), int(bh / 2)), 0, 0, 360, 245, -1)
    img = img + RNG.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(frames, fps=30.0, gap=1):
    """Most scenes here move several px per frame, so a 1-frame gap suffices."""
    comp = CameraMotionCompensator()
    det = IndependentMotionDetector(MotionDetectorConfig(frame_gap=gap))
    out = []
    for i, f in enumerate(frames):
        m = comp.update(f, i / fps)
        out.append(det.update(f, m))
    return out


def near(cands, x, y, tol=25):
    return [c for c in cands if abs(c.centroid[0] - x) < tol and abs(c.centroid[1] - y) < tol]


def test_warmup_then_ok():
    wld = world()
    out = run([view(wld, 900, 480) for _ in range(4)])
    assert out[0].status == "warmup" and out[1].status == "warmup"
    assert out[3].status == "ok"


def test_still_camera_still_scene_gives_no_candidates():
    wld = world(1)
    out = run([view(wld, 900, 480) for _ in range(15)])
    assert all(len(r.candidates) == 0 for r in out[3:])


def test_panning_camera_empty_scene_gives_no_candidates():
    """Scenario D: camera rotates, nothing moves -> no motion."""
    wld = world(2)
    out = run([view(wld, 400 + i * 15, 480) for i in range(25)])
    assert sum(len(r.candidates) for r in out[3:]) == 0


def test_zooming_camera_empty_scene_gives_no_candidates():
    wld = world(3)
    out = run([view(wld, 900, 480, scale=1.0 + 0.01 * i) for i in range(20)])
    assert sum(len(r.candidates) for r in out[3:]) == 0


def test_walker_on_still_camera_is_found():
    wld = world(4)
    frames = [view(wld, 900, 480, blobs=[(200 + i * 4, 300, 12, 34)]) for i in range(15)]
    out = run(frames)
    for i in range(4, 15):
        assert near(out[i].candidates, 200 + i * 4, 300), (i, out[i].candidates)


def test_walker_during_pan_is_found_where_it_is():
    """Scenario A/B/C: camera rotating while something moves through the scene."""
    wld = world(5)
    frames = []
    for i in range(20):
        cam_x = 500 + i * 12                       # camera pans right
        body_world_x = 700 + i * 3                 # body walks right, slower
        frames.append(view(wld, cam_x, 480,
                           blobs=[(body_world_x - cam_x + W / 2, 300, 12, 34)]))
    out = run(frames)
    for i in range(4, 20):
        x = 700 + i * 3 - (500 + i * 12) + W / 2
        hits = near(out[i].candidates, x, 300)
        assert hits, (i, [c.centroid for c in out[i].candidates])
    # ...and nothing else in the frame is reported moving.
    assert all(len(r.candidates) <= 1 for r in out[4:])


def test_small_partial_body_is_found():
    """Only a head-and-shoulders patch shows above a bush: 6 x 8 px."""
    wld = world(6)
    frames = [view(wld, 900, 480, blobs=[(300 + i * 3, 250, 6, 8)]) for i in range(12)]
    out = run(frames)
    assert sum(1 for r in out[4:] if near(r.candidates, 300 + 3 * 8, 250, tol=40)) >= 4


def test_gain_change_does_not_flag_the_scene():
    """Thermal AGC: brightness and contrast shift between frames."""
    wld = world(7)
    frames = []
    for i in range(12):
        f = view(wld, 900, 480).astype(np.float32)
        frames.append(np.clip(f * (1 + 0.03 * i) + 2 * i, 0, 255).astype(np.uint8))
    out = run(frames)
    assert sum(len(r.candidates) for r in out[3:]) == 0


def test_whole_frame_flash_is_reported_not_turned_into_candidates():
    wld = world(8)
    frames = [view(wld, 900, 480) for _ in range(6)]
    flash = frames[-1].copy()
    flash[:, : W // 2] = 255 - flash[:, : W // 2]   # NUC-like disturbance
    frames.append(flash)
    out = run(frames)
    assert out[-1].candidates == []
    assert out[-1].status in ("global_change", "camera_lost")


def test_camera_lost_rewarms_instead_of_guessing():
    wld = world(9)
    frames = [view(wld, 900, 480) for _ in range(5)]
    frames.append(np.full((H, W), 120, np.uint8))     # featureless: motion lost
    frames += [view(wld, 900, 480) for _ in range(4)]
    out = run(frames)
    assert out[5].status == "camera_lost" and out[5].candidates == []
    assert out[6].status in ("camera_lost", "warmup")


def test_overlay_regions_are_ignored():
    wld = world(10)
    frames = []
    for i in range(10):
        f = view(wld, 900, 480)
        cv2.putText(f, f"REC 00:0{i}", (420, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
        frames.append(f)
    comp = CameraMotionCompensator()
    det = IndependentMotionDetector(MotionDetectorConfig(
        frame_gap=1, ignore_regions=((0.6, 0.75, 0.9, 0.9),)))
    res = [det.update(f, comp.update(f, i / 30)) for i, f in enumerate(frames)]
    assert sum(len(r.candidates) for r in res[3:]) == 0


def test_default_gap_warms_up_over_twice_the_gap():
    wld = world(11)
    comp, det = CameraMotionCompensator(), IndependentMotionDetector()
    gap = det.config.frame_gap
    res = [det.update(f, comp.update(f, i / 30))
           for i, f in enumerate([view(wld, 900, 480) for _ in range(2 * gap + 2)])]
    assert all(r.status == "warmup" for r in res[:2 * gap])
    assert res[2 * gap + 1].status == "ok"


def test_slow_distant_walker_needs_the_longer_gap():
    """0.4 px/frame -- a distant person at 30 fps. One frame apart it barely
    changes; 0.2 s apart it has moved several pixels."""
    wld = world(12)
    frames = [view(wld, 900, 480, noise=2.0, blobs=[(300 + i * 0.4, 260, 8, 22)])
              for i in range(40)]
    short = run(frames, gap=1)
    long_ = run(frames, gap=6)
    found_short = sum(1 for i, r in enumerate(short[14:], 14) if near(r.candidates, 300 + i * 0.4, 260))
    found_long = sum(1 for i, r in enumerate(long_[14:], 14) if near(r.candidates, 300 + i * 0.4, 260))
    assert found_long >= 20
    assert found_long > found_short


def test_attach_motion_evidence_marks_detections_and_returns_leftovers():
    from app.services.intrusion_motion_detector import MotionCandidate, attach_motion_evidence
    dets = [{"bbox": [100, 100, 120, 160]}, {"bbox": [300, 100, 320, 160]}]
    cands = [MotionCandidate((105, 110, 118, 150), 200, 2.0, (111, 130)),   # on det 0
             MotionCandidate((500, 300, 520, 320), 300, 1.5, (510, 310))]   # on nothing
    left = attach_motion_evidence(dets, cands)
    assert dets[0]["independent_motion"] is True
    assert dets[1]["independent_motion"] is False
    assert [c.bbox for c in left] == [(500, 300, 520, 320)]


def test_half_resolution_finds_the_walker_in_full_res_coordinates():
    """Raspberry Pi mode: a quarter of the pixels, same answers."""
    wld = world(13)
    frames = [view(wld, 900, 480, blobs=[(200 + i * 4, 300, 12, 34)]) for i in range(15)]
    comp = CameraMotionCompensator()
    det = IndependentMotionDetector(MotionDetectorConfig(frame_gap=1, work_scale=0.5))
    res = [det.update(f, comp.update(f, i / 30)) for i, f in enumerate(frames)]
    for i in range(4, 15):
        assert near(res[i].candidates, 200 + i * 4, 300), (i, [c.centroid for c in res[i].candidates])


def test_half_resolution_pan_still_gives_no_candidates():
    wld = world(14)
    frames = [view(wld, 400 + i * 15, 480) for i in range(25)]
    comp = CameraMotionCompensator()
    det = IndependentMotionDetector(MotionDetectorConfig(frame_gap=1, work_scale=0.5))
    res = [det.update(f, comp.update(f, i / 30)) for i, f in enumerate(frames)]
    assert sum(len(r.candidates) for r in res[3:]) == 0
