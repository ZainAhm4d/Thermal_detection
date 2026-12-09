"""Motion-only tracks: verified movement confirmed, vegetation and blips rejected."""
import math

from app.services.motion_tracker import MotionTracker, MotionTrackerConfig, MotionTrackState

FPS = 30.0


def cand(cx, cy, w=10, h=24, score=2.0):
    return {"bbox": (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)),
            "score": score}


def pan(dx):
    return [[1, 0, dx], [0, 1, 0], [0, 0, 1]]


def feed(seq, camera=None):
    mt = MotionTracker()
    out = []
    for i, cands in enumerate(seq):
        cm = camera(i) if camera else None
        out.append(mt.update(cands, i / FPS, camera_motion=cm))
    return mt, out


def test_steady_walker_is_confirmed_as_unidentified_movement():
    mt, out = feed([[cand(200 + i * 0.5, 300)] for i in range(75)])
    t = list(mt.tracks.values())[0]
    assert t.state == MotionTrackState.UNIDENTIFIED
    assert len(mt.tracks) == 1


def test_wide_low_mover_is_an_animal_candidate():
    mt, _ = feed([[cand(200 + i * 0.8, 300, w=30, h=14)] for i in range(75)])
    assert list(mt.tracks.values())[0].state == MotionTrackState.ANIMAL_CANDIDATE


def test_bush_swaying_in_place_is_never_confirmed():
    seq = [[cand(300 + 6 * math.sin(i / 3.0), 300 + 2 * math.cos(i / 4.0))] for i in range(150)]
    mt, _ = feed(seq)
    assert all(not t.confirmed for t in mt.tracks.values())


def test_single_frame_blips_are_never_confirmed():
    seq = [[cand(100 + (i * 97) % 400, 100 + (i * 61) % 300)] if i % 5 == 0 else []
           for i in range(150)]
    mt, _ = feed(seq)
    assert all(not t.confirmed for t in mt.tracks.values())


def test_too_young_is_not_confirmed():
    mt, _ = feed([[cand(200 + i * 2, 300)] for i in range(20)])     # 0.67 s
    assert all(not t.confirmed for t in mt.tracks.values())


def test_walker_survives_a_short_occlusion_with_same_id():
    seq = []
    for i in range(120):
        hidden = 50 <= i < 80                       # 1 s behind a bush
        seq.append([] if hidden else [cand(200 + i * 0.6, 300)])
    mt, out = feed(seq)
    ids = {t.track_id for frame in out for t in frame}
    assert len(ids) == 1
    assert list(mt.tracks.values())[0].confirmed


def test_camera_pan_does_not_create_travel():
    """A blob fixed in the world slides across the image as the camera pans."""
    seq = [[cand(500 - i * 4, 300)] for i in range(90)]
    mt, _ = feed(seq, camera=lambda i: pan(-4.0))
    t = list(mt.tracks.values())[0]
    assert not t.confirmed
    net, _ = t.path_stats(2.0, 89 / FPS)
    assert net < 2.0


def test_walker_during_pan_is_confirmed():
    seq = [[cand(500 - i * 4 + i * 0.6, 300)] for i in range(90)]   # pan + walk
    mt, _ = feed(seq, camera=lambda i: pan(-4.0))
    assert list(mt.tracks.values())[0].confirmed


def test_alert_once_then_rate_limited():
    mt = MotionTracker(MotionTrackerConfig(realert_s=60.0))
    n = 0
    for i in range(150):
        mt.update([cand(200 + i * 0.5, 300)], i / FPS)
        n += len(mt.alerts(i / FPS))
    assert n == 1


def test_lost_track_is_dropped_after_coast_time():
    mt = MotionTracker(MotionTrackerConfig(max_coast_s=1.0))
    mt.update([cand(200, 300)], 0.0)
    mt.update([], 0.5)
    assert len(mt.tracks) == 1
    mt.update([], 1.6)
    assert len(mt.tracks) == 0


def test_parallax_of_a_near_trunk_is_rejected():
    """Camera shifts content -4 px/frame; a near trunk shifts -5.5 px/frame:
    1.5 px/frame of world 'travel', all of it locked to the camera's motion."""
    seq = [[cand(500 - i * 5.5, 300)] for i in range(90)]
    mt, _ = feed(seq, camera=lambda i: pan(-4.0))
    assert all(not t.confirmed for t in mt.tracks.values())


def test_followed_walker_moving_against_the_flow_is_kept():
    """Operator pans to follow a walker: content shifts -4 px/frame, the walker
    stays near the centre, i.e. moves +4 px/frame in the world (k < 0)."""
    seq = [[cand(320 + i * 0.2, 300)] for i in range(90)]
    mt, _ = feed(seq, camera=lambda i: pan(-4.0))
    assert list(mt.tracks.values())[0].confirmed
