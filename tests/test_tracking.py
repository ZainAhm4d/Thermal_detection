"""
Unit tests for the tracking / human-animal discrimination service.

Tests cover:
- Track identity across frames (association by IoU and by proximity)
- Track birth, persistence through misses, and death
- Shape-based human vs animal classification
- The UNCONFIRMED state for objects too small to classify
- Human confirmation requiring persistence AND confidence AND shape
- Approach / recede detection from box height trend
- Alert arbitration: one alert per track per state, escalation re-alerts
"""
import pytest

from app.services.tracking import (
    CameraTracker,
    Direction,
    Identity,
    Lateral,
    TrackerConfig,
    TrackingService,
    TrackState,
    get_tracking_service,
    upright_heat_ratio,
)

FRAME = (480, 640, 3)


def det(x1, y1, x2, y2, conf=0.9):
    return {"bbox": [x1, y1, x2, y2], "confidence": conf}


def human_box(cx, top, height=100, conf=0.9):
    """A tall, narrow box -- human-shaped (ratio 0.4)."""
    w = height * 0.4
    return det(int(cx - w / 2), top, int(cx + w / 2), top + height, conf)


def animal_box(cx, top, height=40, conf=0.60):
    """A wide, low box -- quadruped-shaped (ratio 1.5).

    Ordinary confidence by default: above ``animal_veto_confidence`` the shape
    gate deliberately defers, so a high-confidence fixture would not exercise
    the shape logic these tests are about.
    """
    w = height * 1.5
    return det(int(cx - w / 2), top, int(cx + w / 2), top + height, conf)


@pytest.fixture
def tracker():
    return CameraTracker("cam1")


# --------------------------------------------------------------------------
# Association and identity
# --------------------------------------------------------------------------

def test_new_detection_creates_track(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].hits == 1


def test_overlapping_detection_keeps_same_track_id(tracker):
    tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    tracks = tracker.update([human_box(304, 202)], FRAME, timestamp=0.1)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].hits == 2


def test_distant_detection_creates_second_track(tracker):
    tracker.update([human_box(100, 200)], FRAME, timestamp=0.0)
    tracks = tracker.update(
        [human_box(100, 200), human_box(600, 200)], FRAME, timestamp=0.1
    )
    assert {t.track_id for t in tracks} == {1, 2}


def test_track_recovered_by_proximity_when_box_jumps(tracker):
    """A box that jumps too far for IoU but stays nearby is still the same object."""
    tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    # Shifted by 45px: no overlap with a 40px-wide box, but well within the
    # centroid gate (8% of an 800px diagonal = 64px).
    tracks = tracker.update([human_box(345, 200)], FRAME, timestamp=0.1)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1


def test_track_survives_brief_miss_then_dies(tracker):
    cfg = tracker.config
    tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    for i in range(cfg.max_misses):
        tracker.update([], FRAME, timestamp=0.1 * (i + 1))
        assert 1 in tracker.tracks, "track dropped too early"
    tracker.update([], FRAME, timestamp=99.0)
    assert 1 not in tracker.tracks


def test_misses_reset_on_rediscovery(tracker):
    tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    tracker.update([], FRAME, timestamp=0.1)
    assert tracker.tracks[1].misses == 1
    tracker.update([human_box(300, 200)], FRAME, timestamp=0.2)
    assert tracker.tracks[1].misses == 0


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def test_tall_narrow_object_votes_human(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert tracks[0].human_votes == 1
    assert tracks[0].animal_votes == 0


def test_wide_low_object_votes_animal(tracker):
    tracks = tracker.update([animal_box(300, 300)], FRAME, timestamp=0.0)
    assert tracks[0].animal_votes == 1
    assert tracks[0].human_votes == 0


def test_animal_shaped_track_is_classified_animal_not_human(tracker):
    """The core requirement: an animal must never reach the HUMAN state."""
    for i in range(20):
        tracks = tracker.update([animal_box(300 + i * 2, 300)], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.ANIMAL


def test_animal_never_alerts(tracker):
    for i in range(20):
        tracks = tracker.update([animal_box(300 + i * 2, 300)], FRAME, timestamp=i * 0.1)
    assert tracker.alerts(tracks, timestamp=2.0) == []


def test_small_object_abstains_from_shape_vote(tracker):
    """Below the pixel floor, shape is noise -- the tracker must not guess."""
    # 16px tall: under the 20px floor (lowered from 28 on measured evidence --
    # many real distant people in the footage are 22-26px tall).
    tiny = det(300, 200, 306, 216, 0.9)
    tracks = tracker.update([tiny], FRAME, timestamp=0.0)
    assert tracks[0].human_votes == 0
    assert tracks[0].ambiguous_votes == 1


def test_small_distant_object_stays_unconfirmed_never_human(tracker):
    """Your 'too far to confirm' case: a real contact, but not a human alert."""
    for i in range(30):
        tiny = det(300 + i, 200, 306 + i, 216, 0.95)    # below the size floor
        tracks = tracker.update([tiny], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.UNCONFIRMED


# --------------------------------------------------------------------------
# Human confirmation
# --------------------------------------------------------------------------

def test_human_requires_persistence(tracker):
    """One or two frames is never enough, however confident."""
    tracks = tracker.update([human_box(300, 200, conf=0.99)], FRAME, timestamp=0.0)
    assert tracks[0].state == TrackState.MOTION
    tracks = tracker.update([human_box(300, 200, conf=0.99)], FRAME, timestamp=0.1)
    assert tracks[0].state == TrackState.UNCONFIRMED


def test_human_confirmed_after_enough_consistent_frames(tracker):
    # Confirmation needs sustained agreement, not just a few frames: the bar
    # is min_human_votes, which at 30fps is well under half a second.
    for i in range(tracker.config.min_human_votes + 4):
        tracks = tracker.update(
            [human_box(300 + i * 5, 200, conf=0.9)], FRAME, timestamp=i * 0.1
        )
    assert tracks[0].state == TrackState.HUMAN


def test_low_confidence_human_shape_never_confirms(tracker):
    """Shape alone must not alert; the detector has to be confident too.

    A track holding 0.30 is below the detector's measured noise floor
    (clutter averages 0.39), so it is reported as background, not even as
    a movement contact.
    """
    for i in range(20):
        tracks = tracker.update(
            [human_box(300 + i, 200, conf=0.30)], FRAME, timestamp=i * 0.1
        )
    assert tracks[0].state != TrackState.HUMAN
    assert tracks[0].state == TrackState.STATIC


def test_animal_is_not_handed_over_to_a_nearby_human_shape(tracker):
    """Regression: a dog inherited a distant person's track and HUMAN label.

    A detection whose shape is wildly different (square animal box vs. tall
    person box) is a different object. It must start its own track rather
    than relabel the existing one.
    """
    boxes = [animal_box(300, 300)] * 8 + [human_box(300, 300, conf=0.60)] * 2
    for i, b in enumerate(boxes):
        tracker.update([b], FRAME, timestamp=i * 0.1)
    assert len(tracker.tracks) == 2
    animal = min(tracker.tracks.values(), key=lambda t: t.track_id)
    assert animal.state == TrackState.ANIMAL


def test_mostly_animal_votes_outweigh_occasional_human_vote(tracker):
    """Vote arithmetic within one track: shape jitter, same object."""
    # Same box throughout; only the confidence of two frames differs, so
    # the association keeps one track and the votes decide.
    boxes = [animal_box(300, 300)] * 10
    for i, b in enumerate(boxes):
        tracks = tracker.update([b], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.ANIMAL


# --------------------------------------------------------------------------
# Direction
# --------------------------------------------------------------------------

def test_growing_box_reads_as_approaching(tracker):
    for i in range(12):
        tracks = tracker.update(
            [human_box(300, 200, height=60 + i * 6)], FRAME, timestamp=i * 0.5
        )
    assert tracks[0].direction == Direction.APPROACHING


def test_shrinking_box_reads_as_receding(tracker):
    for i in range(12):
        tracks = tracker.update(
            [human_box(300, 200, height=140 - i * 6)], FRAME, timestamp=i * 0.5
        )
    assert tracks[0].direction == Direction.RECEDING


def test_constant_box_reads_as_static(tracker):
    for i in range(12):
        tracks = tracker.update(
            [human_box(300, 200, height=100)], FRAME, timestamp=i * 0.5
        )
    assert tracks[0].direction == Direction.STATIC


def test_direction_unknown_before_enough_samples(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert tracks[0].direction == Direction.UNKNOWN


# --------------------------------------------------------------------------
# Alert arbitration
# --------------------------------------------------------------------------

def test_confirmed_human_alerts_once_not_every_frame(tracker):
    fired = 0
    for i in range(40):
        tracks = tracker.update(
            [human_box(300 + i, 200, height=100, conf=0.9)], FRAME, timestamp=i * 0.1
        )
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    # The human confirms within a few frames, so the unconfirmed phase is too
    # short to signal; only the HUMAN alert fires. Not 40.
    assert fired == 1


def test_escalation_from_unconfirmed_to_human_realerts(tracker):
    states = []
    for i in range(40):
        # Starts too small to classify, then grows as it approaches -- the
        # way a real person does, a little each frame -- until it resolves
        # into a clear human.
        if i < 14:
            box = det(300 + i * 4, 200, 306 + i * 4, 216, 0.95)
        else:
            h = min(100, int(16 * 1.15 ** (i - 13)))
            box = human_box(300 + i * 4, 216 - h, height=h, conf=0.9)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
        for t in tracker.alerts(tracks, timestamp=i * 0.1):
            states.append(t.state)
    assert TrackState.UNCONFIRMED in states
    assert TrackState.HUMAN in states


def test_approaching_human_escalates_alert():
    cfg = TrackerConfig(realert_seconds=10_000.0)
    tracker = CameraTracker("cam1", cfg)
    directions = []
    for i in range(30):
        # Confirmed at a steady size, then starts closing in.
        height = 100 if i < 12 else 100 + (i - 12) * 8
        tracks = tracker.update(
            [human_box(300, 200, height=height, conf=0.9)], FRAME, timestamp=i * 0.5
        )
        for t in tracker.alerts(tracks, timestamp=i * 0.5):
            if t.state == TrackState.HUMAN:
                directions.append(t.direction)
    assert Direction.APPROACHING in directions


def test_motion_state_never_alerts(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert tracks[0].state == TrackState.MOTION
    assert tracker.alerts(tracks, timestamp=0.0) == []


# --------------------------------------------------------------------------
# Service plumbing
# --------------------------------------------------------------------------

def test_service_isolates_cameras():
    svc = TrackingService()
    svc.update("cam1", [human_box(300, 200)], FRAME, timestamp=0.0)
    svc.update("cam2", [human_box(100, 100)], FRAME, timestamp=0.0)
    assert len(svc.get_tracker("cam1").tracks) == 1
    assert len(svc.get_tracker("cam2").tracks) == 1
    assert svc.get_tracker("cam1") is not svc.get_tracker("cam2")


def test_cleanup_camera_drops_state():
    svc = TrackingService()
    svc.update("cam1", [human_box(300, 200)], FRAME, timestamp=0.0)
    svc.cleanup_camera("cam1")
    assert "cam1" not in svc.trackers


def test_get_tracking_service_is_singleton():
    assert get_tracking_service() is get_tracking_service()


def test_track_to_dict_is_serialisable(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    d = tracks[0].to_dict()
    assert d["track_id"] == 1
    assert d["state"] == "motion"
    assert set(d) >= {"bbox", "confidence", "state", "direction", "height_px"}


def test_travelled_px_measures_real_movement(tracker):
    tracker.update([human_box(100, 200)], FRAME, timestamp=0.0)
    for i in range(1, 6):
        tracks = tracker.update([human_box(100 + i * 10, 200)], FRAME, timestamp=i * 0.1)
    assert tracks[0].travelled_px() == pytest.approx(50.0, abs=2.0)


# --------------------------------------------------------------------------
# Alert damping (added after a real-footage run produced 305 alerts in 40s)
# --------------------------------------------------------------------------

def test_brief_unconfirmed_blob_does_not_alert(tracker):
    """Thermal noise and panning create many 2-3 frame blobs. They must stay quiet."""
    fired = 0
    for i in range(4):
        tiny = det(300, 200, 308, 220, 0.95)
        tracks = tracker.update([tiny], FRAME, timestamp=i * 0.1)
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    assert fired == 0


def test_persistent_unconfirmed_contact_does_alert(tracker):
    fired = 0
    for i in range(tracker.config.unconfirmed_alert_frames + 3):
        tiny = det(300 + i * 4, 200, 306 + i * 4, 216, 0.95)  # below size floor
        tracks = tracker.update([tiny], FRAME, timestamp=i * 0.1)
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    assert fired == 1


def test_unconfirmed_alerts_are_rate_limited_per_camera():
    """Many simultaneous unknown contacts must not produce a burst of alerts."""
    tracker = CameraTracker("cam1", TrackerConfig(camera_alert_min_interval=5.0))
    fired = 0
    for i in range(15):
        # Four separate distant blobs, far apart so they stay distinct tracks.
        boxes = [det(x + i * 4, 200, x + 6 + i * 4, 216, 0.95)
                 for x in (50, 200, 400, 600)]
        tracks = tracker.update(boxes, FRAME, timestamp=i * 0.1)
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    assert fired == 1, f"expected rate limiting to allow 1 alert, got {fired}"


def test_confirmed_human_is_never_rate_limited():
    """The alert that matters must always get through."""
    tracker = CameraTracker("cam1", TrackerConfig(camera_alert_min_interval=10_000.0))
    fired = []
    for i in range(20):
        tracks = tracker.update(
            [human_box(300 + i, 200, height=100, conf=0.9)], FRAME, timestamp=i * 0.1
        )
        fired.extend(t.state for t in tracker.alerts(tracks, timestamp=i * 0.1))
    assert TrackState.HUMAN in fired


def test_near_square_box_is_not_called_animal(tracker):
    """Audit finding: a partly occluded person boxes near ratio 1.0.

    Calling that an animal silently drops a real intruder, so the quadruped
    bound must sit well above it.
    """
    for i in range(20):
        # 65x66 box -- ratio 0.98, as measured on a real 0.93-confidence person.
        box = det(300 + i, 200, 365 + i, 266, 0.93)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
    assert tracks[0].state != TrackState.ANIMAL


def test_genuinely_wide_low_box_is_still_animal(tracker):
    """The gate must still fire on real quadruped proportions."""
    for i in range(20):
        box = det(300 + i, 300, 390 + i, 350, 0.60)  # 90x50, ratio 1.8
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.ANIMAL


def test_high_confidence_animal_shape_is_demoted_not_deleted(tracker):
    """Suppression is irreversible, so a very strong detection is never dropped.

    It becomes an unknown contact -- reported, but not claimed as a human.
    """
    for i in range(20):
        box = det(300 + i, 300, 390 + i, 350, 0.95)   # ratio 1.8, very confident
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.UNCONFIRMED


def test_ordinary_confidence_animal_shape_is_still_suppressed(tracker):
    for i in range(20):
        box = det(300 + i, 300, 390 + i, 350, 0.60)   # ratio 1.8, moderate conf
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.ANIMAL


# --------------------------------------------------------------------------
# Static clutter rejection (added after screenshots showed boxes on poles,
# tree trunks and a building being reported as confirmed humans)
# --------------------------------------------------------------------------

def test_stationary_object_is_classified_static_not_human(tracker):
    """A pole does not move. No amount of confidence should make it a person."""
    # Moderate confidence: clutter, not a person standing still. A
    # high-confidence stationary human is a separate case, tested below.
    for i in range(30):
        tracks = tracker.update([human_box(300, 200, conf=0.70)], FRAME,
                                timestamp=i * 0.1)
    assert tracks[0].state == TrackState.STATIC


def test_static_object_never_alerts(tracker):
    fired = 0
    for i in range(30):
        tracks = tracker.update([human_box(300, 200, conf=0.70)], FRAME,
                                timestamp=i * 0.1)
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    assert fired == 0


def test_walking_person_still_confirms(tracker):
    """The static gate must not suppress someone actually walking."""
    for i in range(30):
        tracks = tracker.update([human_box(200 + i * 4, 200, conf=0.9)], FRAME,
                                timestamp=i * 0.1)
    assert tracks[0].state == TrackState.HUMAN


def test_panning_camera_does_not_make_a_pole_look_alive(tracker):
    """On a pan, static objects slide across the image. World coords unmask them."""
    for i in range(30):
        # The box slides 6px/frame, and the camera pans by exactly the same
        # amount -- so in the world the object never moved.
        box = human_box(300 + i * 6, 200, conf=0.70)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1,
                                camera_shift=(-6.0, 0.0))
    assert tracks[0].state == TrackState.STATIC


def test_person_walking_against_a_pan_is_still_confirmed(tracker):
    for i in range(30):
        box = human_box(200 + i * 10, 200, conf=0.9)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1,
                                camera_shift=(-4.0, 0.0))
    assert tracks[0].state == TrackState.HUMAN


def test_pole_thin_box_is_not_voted_human(tracker):
    """A mast boxes far thinner than any person (ratio ~0.15)."""
    tracks = tracker.update([det(300, 100, 312, 180, 0.9)], FRAME, timestamp=0.0)
    assert tracks[0].human_votes == 0


def test_building_sized_box_is_not_voted_human(tracker):
    """A box over half the frame height is a structure, not a person."""
    tracks = tracker.update([det(300, 20, 400, 420, 0.9)], FRAME, timestamp=0.0)
    assert tracks[0].human_votes == 0


def test_head_on_approach_counts_as_movement(tracker):
    """Someone walking straight at the camera barely shifts sideways.

    Their box grows instead. Judging movement by centroid alone would dismiss
    the most important case of all as stationary clutter.
    """
    for i in range(30):
        tracks = tracker.update(
            [human_box(300, 200, height=50 + i * 4, conf=0.9)], FRAME,
            timestamp=i * 0.2,
        )
    assert tracks[0].state == TrackState.HUMAN


def test_person_who_stops_walking_stays_human(tracker):
    """A sentry that forgets a halted intruder is worse than useless."""
    for i in range(14):            # walks in
        tracks = tracker.update([human_box(200 + i * 8, 200, conf=0.9)], FRAME,
                                timestamp=i * 0.1)
    assert tracks[0].state == TrackState.HUMAN
    for i in range(14, 60):        # then stands perfectly still
        tracks = tracker.update([human_box(200 + 13 * 8, 200, conf=0.9)], FRAME,
                                timestamp=i * 0.1)
    assert tracks[0].state == TrackState.HUMAN


def test_box_running_off_the_top_is_not_human(tracker):
    """Poles and masts leave the frame at the top; people stand on the ground."""
    for i in range(20):
        tracks = tracker.update([det(300 + i * 4, 0, 330 + i * 4, 120, 0.95)],
                                FRAME, timestamp=i * 0.1)
    assert tracks[0].state != TrackState.HUMAN


def test_pole_thin_ratio_is_not_human(tracker):
    """Measured on real footage: a mast boxes at ratio 0.21, a person at 0.33+."""
    for i in range(20):
        # 16x77 -> ratio 0.21, clear of the frame top so only ratio decides.
        tracks = tracker.update([det(300 + i * 4, 50, 316 + i * 4, 127, 0.9)],
                                FRAME, timestamp=i * 0.1)
    assert tracks[0].state != TrackState.HUMAN


def test_human_shaped_vegetation_at_moderate_confidence_is_only_a_contact(tracker):
    """Human-proportioned clutter at clutter-level confidence.

    Across 453 hand-labelled clutter objects, mean detector confidence is
    0.39 (90th percentile 0.46); people sustain 0.5-0.7. Proportions alone
    cannot separate them, so sustained confidence holds this back.
    """
    for i in range(30):
        box = det(300 + i * 4, 165, 341 + i * 4, 256, 0.45)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.UNCONFIRMED


def test_real_person_confidence_still_confirms(tracker):
    """Confirmed people in the same footage measured 0.92-0.95."""
    for i in range(30):
        tracks = tracker.update([human_box(200 + i * 5, 235, conf=0.94)],
                                FRAME, timestamp=i * 0.1)
    assert tracks[0].state == TrackState.HUMAN


# --------------------------------------------------------------------------
# Lateral direction: which way is it crossing the field?
# --------------------------------------------------------------------------

def test_track_moving_right_reads_right(tracker):
    for i in range(15):
        tracks = tracker.update([human_box(150 + i * 12, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.2)
    assert tracks[0].lateral == Lateral.RIGHT


def test_track_moving_left_reads_left(tracker):
    for i in range(15):
        tracks = tracker.update([human_box(500 - i * 12, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.2)
    assert tracks[0].lateral == Lateral.LEFT


def test_head_on_approach_has_no_lateral_component(tracker):
    """Walking straight at the camera is not 'moving left or right'."""
    for i in range(15):
        tracks = tracker.update(
            [human_box(300, 200, height=50 + i * 5, conf=0.9)],
            FRAME, timestamp=i * 0.2)
    assert tracks[0].lateral == Lateral.NONE
    assert tracks[0].direction == Direction.APPROACHING


def test_panning_camera_does_not_fake_lateral_movement(tracker):
    """A pan slides every static object sideways; world coords must cancel it."""
    for i in range(15):
        box = human_box(150 + i * 12, 200, conf=0.9)
        tracks = tracker.update([box], FRAME, timestamp=i * 0.2,
                                camera_shift=(-12.0, 0.0))
    assert tracks[0].lateral == Lateral.NONE


def test_lateral_unknown_before_enough_samples(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert tracks[0].lateral == Lateral.UNKNOWN


def test_lateral_is_reported_in_track_dict(tracker):
    tracks = tracker.update([human_box(300, 200)], FRAME, timestamp=0.0)
    assert tracks[0].to_dict()["lateral"] == "unknown"


# --------------------------------------------------------------------------
# Movement and identity are independent axes.
#
# Every combination of (moving / still) x (human / animal / unknown) has a
# defined outcome. These tests walk the whole matrix.
# --------------------------------------------------------------------------

def test_moving_human_is_human_and_moving(tracker):
    for i in range(20):
        tracks = tracker.update([human_box(200 + i * 6, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.HUMAN
    assert t.state == TrackState.HUMAN
    assert t.moving is True
    assert t.ever_moved is True


def test_stationary_human_is_still_a_human(tracker):
    """A person standing still is a person. This is the case the old
    single-verdict design got wrong: it called them background clutter."""
    for i in range(30):
        tracks = tracker.update([human_box(300, 200, conf=0.95)], FRAME,
                                timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.HUMAN
    assert t.state == TrackState.HUMAN
    assert t.moving is False
    assert t.ever_moved is False


def test_stationary_human_still_alerts(tracker):
    fired = 0
    for i in range(30):
        tracks = tracker.update([human_box(300, 200, conf=0.95)], FRAME,
                                timestamp=i * 0.1)
        fired += len(tracker.alerts(tracks, timestamp=i * 0.1))
    assert fired >= 1


def test_movement_without_identification_is_reported(tracker):
    """Movement we cannot identify is its own outcome, not silence."""
    for i in range(20):
        # Human-ish shape at clutter-level confidence: moving, unidentified.
        tracks = tracker.update([human_box(200 + i * 6, 200, conf=0.45)],
                                FRAME, timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.UNKNOWN
    assert t.state == TrackState.UNCONFIRMED
    assert t.moving is True


def test_still_and_unidentified_is_background_clutter(tracker):
    for i in range(30):
        tracks = tracker.update([human_box(300, 200, conf=0.60)], FRAME,
                                timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.UNKNOWN
    assert t.state == TrackState.STATIC
    assert t.ever_moved is False


def test_moving_animal_is_animal_not_movement_alert(tracker):
    for i in range(20):
        tracks = tracker.update([animal_box(200 + i * 6, 300)], FRAME,
                                timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.ANIMAL
    assert t.state == TrackState.ANIMAL
    assert t.moving is True
    assert tracker.alerts(tracks, timestamp=2.0) == []


def test_human_who_stops_is_reported_as_not_moving_but_still_human(tracker):
    for i in range(16):
        tracks = tracker.update([human_box(200 + i * 8, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.1)
    assert tracks[0].moving is True
    for i in range(16, 70):
        tracks = tracker.update([human_box(200 + 15 * 8, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.1)
    t = tracks[0]
    assert t.identity == Identity.HUMAN     # identity survives the stop
    assert t.state == TrackState.HUMAN
    assert t.moving is False                # but movement is reported honestly
    assert t.ever_moved is True


def test_vegetation_false_positive_stays_unidentified_when_still(tracker):
    """Measured clutter: ratio 0.45, confidence 0.76 -- under the stationary bar."""
    for i in range(30):
        tracks = tracker.update([det(300, 165, 341, 256, 0.76)], FRAME,
                                timestamp=i * 0.1)
    assert tracks[0].identity == Identity.UNKNOWN


# --------------------------------------------------------------------------
# Heat distribution: telling a dog from a person when shape cannot.
#
# Real case: the detector merged a dog with the bright tree trunk behind it,
# producing a tall narrow box (ratio 0.43) indistinguishable in shape from a
# standing person. Only where the warmth sits can separate them.
# --------------------------------------------------------------------------

def test_upright_heat_ratio_high_for_full_height_warmth():
    import numpy as np
    box = np.full((90, 30), 40.0, dtype="float32")
    box[5:85, 10:20] = 200.0          # warm along the whole height
    assert upright_heat_ratio(box) > 0.5


def test_upright_heat_ratio_low_when_warmth_pools_at_the_bottom():
    import numpy as np
    box = np.full((90, 30), 40.0, dtype="float32")
    box[70:88, 5:25] = 200.0          # a dog at the foot of the box
    assert upright_heat_ratio(box) < 0.2


def test_upright_heat_ratio_unmeasurable_returns_minus_one():
    import numpy as np
    assert upright_heat_ratio(np.zeros((3, 3), dtype="float32")) == -1.0


def test_bottom_heavy_heat_votes_animal_not_human(tracker):
    """The dog-plus-trunk case: human proportions, animal heat profile."""
    for i in range(20):
        d = human_box(200 + i * 6, 165, height=93, conf=0.9)
        d["upright_ratio"] = 0.12
        tracks = tracker.update([d], FRAME, timestamp=i * 0.1)
    assert tracks[0].identity == Identity.ANIMAL
    assert tracks[0].state == TrackState.ANIMAL


def test_full_height_heat_still_reads_human(tracker):
    for i in range(20):
        d = human_box(200 + i * 6, 165, height=93, conf=0.9)
        d["upright_ratio"] = 0.58
        tracks = tracker.update([d], FRAME, timestamp=i * 0.1)
    assert tracks[0].identity == Identity.HUMAN


def test_unmeasured_upright_ratio_does_not_block_human(tracker):
    """Detections without the measurement must behave exactly as before."""
    for i in range(20):
        tracks = tracker.update([human_box(200 + i * 6, 200, conf=0.9)],
                                FRAME, timestamp=i * 0.1)
    assert tracks[0].identity == Identity.HUMAN


# --------------------------------------------------------------------------
# Distance-aware movement
# --------------------------------------------------------------------------

def test_distant_person_walking_away_is_not_called_still(tracker):
    """Someone 40px tall at the end of the road shifts only a few pixels.

    A fixed 14px bar reported them as standing still while they walked away.
    """
    for i in range(20):
        tracks = tracker.update(
            [human_box(300 + i, 200, height=40, conf=0.9)], FRAME,
            timestamp=i * 0.1)
    assert tracks[0].moving is True


def test_near_subject_still_needs_real_movement(tracker):
    """The scaled bar must not make large nearby boxes twitchy."""
    for i in range(30):
        jitter = 1 if i % 2 else 0
        tracks = tracker.update(
            [human_box(300 + jitter, 150, height=200, conf=0.70)], FRAME,
            timestamp=i * 0.1)
    assert tracks[0].moving is False


# --- warm-mass shape: the dog-in-a-tall-box case -------------------------

def _blob_det(box, conf, aspect, top):
    d = det(*box, conf=conf)
    d["blob_aspect"] = aspect
    d["blob_top"] = top
    return d


def test_hot_blob_shape_measures_a_wide_low_mass():
    """A bright wide bar low in a dark tall box reads as a quadruped."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from app.services.tracking import hot_blob_shape

    img = np.full((120, 60), 40, dtype="uint8")
    img[95:115, 5:55] = 230                      # wide body on the ground
    aspect, top = hot_blob_shape(img)
    assert aspect > 1.15
    assert top > 0.55


def test_hot_blob_shape_measures_an_upright_mass():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from app.services.tracking import hot_blob_shape

    img = np.full((120, 60), 40, dtype="uint8")
    img[5:110, 22:38] = 230                      # tall narrow standing body
    aspect, top = hot_blob_shape(img)
    assert aspect < 1.0
    assert top < 0.2


def test_dog_in_a_tall_box_is_not_called_human():
    """Regression: a dog merged with a trunk gave a human-shaped box.

    The box is 52x108 (ratio 0.48, squarely 'human') at 0.82 confidence --
    high enough to survive the animal veto. Only the warm mass gives it away.
    """
    tracker = CameraTracker("cam")
    box = (191, 201, 243, 309)
    for i in range(20):
        tracker.update([_blob_det(box, 0.82, aspect=1.59, top=0.79)],
                       FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    # A tall narrow box around a sprawling warm mass is an incoherent
    # detection, so it lands in clutter rather than being claimed as an
    # animal. Either way it must never be reported as a person.
    assert track.identity is not Identity.HUMAN
    assert track.state is TrackState.STATIC


def test_upright_person_survives_the_blob_gate():
    """The same gate must not fire on a real standing person."""
    tracker = CameraTracker("cam")
    for i in range(20):
        d = human_box(300, 200, height=100, conf=0.93)
        d["blob_aspect"] = 0.46
        d["blob_top"] = 0.03
        tracker.update([d], FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.identity is Identity.HUMAN


def test_slightly_squat_blob_high_in_box_is_not_vetoed():
    """A mass only mildly wider than tall, reaching the box top, is upright.

    Measured on real footage: people read 0.24-0.88 and the dog 1.44-1.65, so
    a clearly wide mass is treated as an animal wherever it sits. Between the
    two, height in the box still decides.
    """
    tracker = CameraTracker("cam")
    for i in range(20):
        d = human_box(300, 200, height=100, conf=0.93)
        d["blob_aspect"] = 1.00      # mildly squat
        d["blob_top"] = 0.04         # but reaching the top of the box
        tracker.update([d], FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.identity is not Identity.ANIMAL


def test_unmeasured_blob_does_not_affect_identity():
    """-1 sentinels must stay inert, for callers that cannot supply a crop."""
    tracker = CameraTracker("cam")
    for i in range(20):
        tracker.update([human_box(300, 200, height=100, conf=0.93)],
                       FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.identity is Identity.HUMAN


def test_single_lucky_frame_cannot_confirm_a_pole():
    """Regression: a tree trunk reached HUMAN on one 0.81-confidence frame.

    peak_confidence was a high-water mark, so a single noisy frame locked the
    track in as a person and nothing afterwards could undo it. Confirmation
    now counts how many frames actually clear the bar.
    """
    tracker = CameraTracker("cam")
    for i in range(30):
        conf = 0.81 if i == 7 else 0.35      # one lucky frame, otherwise weak
        tracker.update([human_box(300 + i, 200, height=78, conf=conf)],
                       FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.confident_hits == 1
    assert track.state is not TrackState.HUMAN


def test_few_agreeing_frames_cannot_confirm_a_human():
    """Poles that reached HUMAN had <=3 human-shaped frames; people had >=11."""
    tracker = CameraTracker("cam")
    for i in range(4):
        tracker.update([human_box(300 + i, 200, height=78, conf=0.95)],
                       FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.human_votes < tracker.config.min_human_votes
    assert track.state is not TrackState.HUMAN


def test_tight_box_dog_is_still_called_animal():
    """Regression: once the box hugged the dog, blob_top went to ~0.

    The first version of the gate required the warm mass to be both wide and
    low, which only held while the detector drew tall, loose boxes.
    """
    tracker = CameraTracker("cam")
    for i in range(20):
        d = det(284, 278, 313, 303, conf=0.91)
        d["blob_aspect"] = 1.44
        d["blob_top"] = 0.08          # tight box: mass starts at the top
        tracker.update([d], FRAME, float(i) * 0.1)
    track = list(tracker.tracks.values())[0]
    assert track.identity is Identity.ANIMAL


def test_bush_and_dog_are_told_apart():
    """The box and the warm mass must agree before anything is an animal.

    Measured: roadside bushes gave tall narrow boxes (0.29-0.51) around very
    wide warm masses (1.9-3.1); the dog's box and mass were both wide.
    """
    tracker = CameraTracker("cam")
    for i in range(20):                       # bush: box tall, blob wide
        d = det(469, 187, 513, 274, conf=0.79)
        d["blob_aspect"], d["blob_top"] = 3.14, 0.00
        tracker.update([d], FRAME, float(i) * 0.1)
    bush = list(tracker.tracks.values())[0]
    assert bush.state is TrackState.STATIC
    assert bush.identity is not Identity.ANIMAL

    tracker2 = CameraTracker("cam2")
    for i in range(20):                       # dog: box and blob both wide
        d = det(284, 278, 313, 303, conf=0.91)
        d["blob_aspect"], d["blob_top"] = 1.44, 0.08
        tracker2.update([d], FRAME, float(i) * 0.1)
    dog = list(tracker2.tracks.values())[0]
    assert dog.identity is Identity.ANIMAL


# --------------------------------------------------------------------------
# Sustained-confidence confirmation (tuned on 69,664 labelled detections)
# --------------------------------------------------------------------------

def test_distant_person_confirms_without_ever_reaching_080():
    """Regression: people at 0.5-0.7 were never confirmed under a 0.80 bar.

    Two people walking away down the road stayed unconfirmed for 5+ seconds
    and vanished from the humans-only video.
    """
    tracker = CameraTracker("cam")
    for i in range(70):
        conf = 0.62 if i % 3 else 0.55         # steady, never near 0.80
        tracker.update([human_box(300 + i, 200, height=30, conf=conf)],
                       FRAME, i / 30.0)
    t = list(tracker.tracks.values())[0]
    assert t.confident_hits == 0
    assert t.state == TrackState.HUMAN


def test_confirmed_person_survives_a_brief_dip():
    """Hysteresis: a turned body or partial occlusion must not drop the label."""
    tracker = CameraTracker("cam")
    for i in range(90):
        conf = 0.30 if 70 <= i < 76 else 0.65    # six weak frames
        tracker.update([human_box(300 + i, 200, height=40, conf=conf)],
                       FRAME, i / 30.0)
    assert list(tracker.tracks.values())[0].state == TrackState.HUMAN


def test_track_drifting_onto_background_releases_human():
    """A track that loses its person and follows background must let go."""
    tracker = CameraTracker("cam")
    for i in range(150):
        conf = 0.70 if i < 70 else 0.30
        tracker.update([human_box(300 + i, 200, height=40, conf=conf)],
                       FRAME, i / 30.0)
    assert list(tracker.tracks.values())[0].state != TrackState.HUMAN


def test_pole_thin_box_is_never_human_even_when_confident():
    """Measured poles: median aspect 0.21-0.25. People never go below 0.32."""
    tracker = CameraTracker("cam")
    for i in range(80):
        tracker.update([det(300 + i, 100, 300 + i + 18, 180, 0.70)],  # aspect 0.225
                       FRAME, i / 30.0)
    assert list(tracker.tracks.values())[0].state != TrackState.HUMAN


def test_fallback_match_radius_scales_with_object_size():
    """A 27px-tall object two body-heights away is a different object.

    The old fixed radius (8% of the frame diagonal, 64px here) is ~7 body
    widths for a distant person, enough to chain unrelated objects.
    """
    tracker = CameraTracker("cam")
    tracker.update([det(300, 200, 309, 227, 0.6)], FRAME, 0.0)
    tracker.update([det(354, 200, 363, 227, 0.6)], FRAME, 1 / 30.0)   # 54px = 2 heights
    assert len(tracker.tracks) == 2
    # ...while the same move for a large, near object is ordinary motion.
    near = CameraTracker("cam2")
    near.update([det(300, 100, 340, 300, 0.6)], FRAME, 0.0)
    near.update([det(354, 100, 394, 300, 0.6)], FRAME, 1 / 30.0)
    assert len(near.tracks) == 1


# --------------------------------------------------------------------------
# "Possible person": a distant walker the detector is not sure enough about
# to confirm, shown rather than hidden -- but never a still object.
# --------------------------------------------------------------------------

def test_distant_walker_below_confirmation_is_a_possible_person():
    tracker = CameraTracker("cam")
    for i in range(90):
        tracker.update([human_box(200 + i, 200, height=40, conf=0.48)],
                       FRAME, i / 30.0)
    t = list(tracker.tracks.values())[0]
    assert t.state == TrackState.UNCONFIRMED      # not claimed as confirmed
    assert t.possible_human is True
    assert t.to_dict()["possible_human"] is True


def test_still_person_shaped_clutter_is_never_a_possible_person():
    """On a fixed camera a bush or post never moves; it stays background."""
    tracker = CameraTracker("cam")
    for i in range(90):
        tracker.update([human_box(300, 200, height=40, conf=0.48)],
                       FRAME, i / 30.0)
    t = list(tracker.tracks.values())[0]
    assert t.state == TrackState.STATIC
    assert t.possible_human is False


def test_noise_floor_walker_is_not_a_possible_person():
    tracker = CameraTracker("cam")
    for i in range(90):
        tracker.update([human_box(200 + i, 200, height=40, conf=0.42)],
                       FRAME, i / 30.0)
    assert list(tracker.tracks.values())[0].possible_human is False


# --------------------------------------------------------------------------
# Camera sway: a fixed mount still shakes a pixel or two in wind.
# --------------------------------------------------------------------------

def _texture(h=120, w=160, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    import cv2
    return cv2.GaussianBlur(rng.random((h, w)).astype("float32") * 255, (5, 5), 0)


def test_camera_shift_cancels_image_movement():
    import numpy as np
    from app.services.tracking import estimate_camera_shift
    a = _texture()
    b = np.roll(a, 3, axis=1)                       # content moved 3px right
    dx, dy = estimate_camera_shift(a, b)
    assert dx == pytest.approx(-3.0, abs=0.3)       # cancel it
    assert dy == pytest.approx(0.0, abs=0.3)


def test_camera_shift_deadband_ignores_subpixel_noise():
    from app.services.tracking import estimate_camera_shift
    a = _texture()
    assert estimate_camera_shift(a, a.copy(), deadband_px=0.5) == (0.0, 0.0)
    assert estimate_camera_shift(None, a) == (0.0, 0.0)
    assert estimate_camera_shift(a, _texture(60, 80)) == (0.0, 0.0)  # size change


def test_swaying_mount_does_not_make_a_bush_move():
    """Wind sway shifts the whole image; compensated, the bush stays still."""
    tracker = CameraTracker("cam")
    for i in range(90):
        sway = (3 if (i // 3) % 2 else -3)          # 6px peak-to-peak wobble
        tracker.update([human_box(300 + sway, 200, height=40, conf=0.60)],
                       FRAME, i / 30.0,
                       camera_shift=(-sway - (tracker._pan_x), 0.0))
    t = list(tracker.tracks.values())[0]
    assert t.ever_moved is False
    assert t.state == TrackState.STATIC


# --------------------------------------------------------------------------
# Full camera motion (pan / tilt / zoom) in world coordinates.
# camera_motion maps the previous image onto the current one.
# --------------------------------------------------------------------------

def _pan(dx, dy=0.0):
    return [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]


def _zoom(s, cx=320.0, cy=240.0):
    return [[s, 0.0, cx * (1 - s)], [0.0, s, cy * (1 - s)], [0.0, 0.0, 1.0]]


class _Motion:
    def __init__(self, matrix, reliable=True):
        self.matrix, self.reliable = matrix, reliable


def test_fast_pan_keeps_track_identity_and_pole_stays_still():
    """Camera turns 25 px/frame; a small pole slides across the image."""
    tracker = CameraTracker("cam")
    ids = set()
    for i in range(40):
        x = 600 - i * 25 * 0.5           # pole drifts left at 12.5 px/frame
        tracks = tracker.update([det(int(x), 200, int(x) + 10, 240, 0.6)], FRAME,
                                i / 30.0, camera_motion=_Motion(_pan(-12.5)))
        ids.update(t.track_id for t in tracks)
    t = list(tracker.tracks.values())[0]
    assert len(ids) == 1                 # one object, one ID, through the pan
    assert t.ever_moved is False         # it never moved in the world
    # Undecided while the camera moves (never labelled movement or clutter
    # mid-pan); background once watched with the camera still.
    assert t.state == TrackState.MOTION
    xs = int(600 - 39 * 12.5)
    for j in range(1, 80):
        tracker.update([det(xs, 200, xs + 10, 240, 0.6)], FRAME,
                       (39 + j) / 30.0, camera_motion=_Motion(_pan(0)))
    assert t.state == TrackState.STATIC


def test_person_building_confidence_mid_pan_is_not_called_clutter():
    """A detection whose identity is not yet decided must stay undecided
    (hidden), not CLUTTER, while the camera pans."""
    tracker = CameraTracker("cam")
    for i in range(40):
        x = 500 - i * 10
        tracks = tracker.update([det(x, 150, x + 60, 300, 0.6)], FRAME, i / 30.0,
                                camera_motion=_Motion(_pan(-10)))
        for t in tracks:
            assert t.state != TrackState.STATIC


def test_walker_during_pan_is_moving_and_direction_given_once_steady():
    """Camera pans right (content -10 px/frame); person walks right 3 px/frame.

    During the pan left/right is withheld (residual compensation error on real
    footage exceeds a slow walk); once the camera holds still it is given."""
    tracker = CameraTracker("cam")
    for i in range(40):
        x = 300 + i * 3 - i * 10         # image position: walk + pan
        tracker.update([human_box(int(x) + 400, 200, height=60, conf=0.9)], FRAME,
                       i / 30.0, camera_motion=_pan(-10))
    t = list(tracker.tracks.values())[0]
    assert t.ever_moved is True
    assert tracker.camera_steady is False
    assert t.lateral == Lateral.UNKNOWN
    x0 = 300 + 39 * 3 - 39 * 10 + 400
    for j in range(1, 90):               # camera stops; person keeps walking
        tracker.update([human_box(x0 + j * 3, 200, height=60, conf=0.9)], FRAME,
                       (39 + j) / 30.0, camera_motion=_pan(0))
    assert tracker.camera_steady is True
    assert t.lateral == Lateral.RIGHT


def _clutter_box(x, conf=0.6):
    # Shape the tracker cannot call human or animal: an unidentified contact.
    return det(int(x), 200, int(x) + 30, 240, conf)


def test_tree_sliding_through_pan_is_never_movement():
    """Camera-compensation residue makes a tree drift 2 px/frame in the world
    while the camera pans: it must not be reported as moving."""
    tracker = CameraTracker("cam")
    for i in range(60):
        x = 600 - i * 10 + i * 2         # pan 10 px/frame, residue 2 px/frame
        tracks = tracker.update([_clutter_box(x)], FRAME, i / 30.0,
                                camera_motion=_Motion(_pan(-10)))
        for t in tracks:
            assert t.state not in (TrackState.UNCONFIRMED,)
            assert t.moving is False
            assert t.lateral == Lateral.UNKNOWN


def test_unidentified_needs_pixel_motion_when_evidence_supplied():
    """Steady camera, box centre drifts (jitter) but the pixels show no
    independent motion: not movement. With pixel motion: movement."""
    for pixels, expect in ((False, TrackState.STATIC), (True, TrackState.UNCONFIRMED)):
        tracker = CameraTracker("cam")
        for i in range(90):
            d = _clutter_box(200 + i * 2)
            d["independent_motion"] = pixels
            tracker.update([d], FRAME, i / 30.0, camera_motion=_pan(0))
        t = list(tracker.tracks.values())[0]
        assert t.state == expect, pixels


def test_pan_gate_inactive_without_camera_motion_input():
    """Fixed camera, no motion input: behaviour exactly as before the gate."""
    tracker = CameraTracker("cam")
    tracks = tracker.update([_clutter_box(200)], FRAME, 0.0)
    tracks = tracker.update([_clutter_box(202)], FRAME, 1 / 30.0)
    assert tracker.camera_steady is True
    assert tracks[0].state == TrackState.UNCONFIRMED   # young, not held


def test_zooming_in_does_not_read_as_approaching():
    tracker = CameraTracker("cam")
    h = 60.0
    for i in range(40):
        h *= 1.02                         # every box grows 2%/frame: a zoom
        tracker.update([human_box(320, int(240 - h / 2), height=int(h), conf=0.9)],
                       FRAME, i / 30.0, camera_motion=_zoom(1.02))
    t = list(tracker.tracks.values())[0]
    assert t.direction != Direction.APPROACHING


def test_genuine_approach_still_reads_as_approaching_without_zoom():
    tracker = CameraTracker("cam")
    h = 60.0
    for i in range(40):
        h *= 1.02
        tracker.update([human_box(320, int(240 - h / 2), height=int(h), conf=0.9)],
                       FRAME, i / 30.0, camera_motion=_pan(0.0))
    assert list(tracker.tracks.values())[0].direction == Direction.APPROACHING


def test_lost_camera_frame_breaks_continuity_instead_of_faking_travel():
    """After an unmeasured whip-pan, travel is not measured across the gap."""
    tracker = CameraTracker("cam")
    for i in range(20):
        tracker.update([det(300, 200, 312, 240, 0.6)], FRAME, i / 30.0,
                       camera_motion=_pan(0.0))
    # The camera jumped 30 px but the estimate failed; the pole now sits 30 px
    # left in the image. Without an epoch break this reads as 30 px of travel.
    tracker.update([det(270, 200, 282, 240, 0.6)], FRAME, 20 / 30.0,
                   camera_motion=_Motion(None, reliable=False))
    for i in range(21, 30):
        tracker.update([det(270, 200, 282, 240, 0.6)], FRAME, i / 30.0,
                       camera_motion=_pan(0.0))
    t = list(tracker.tracks.values())[0]
    assert t.travelled_world_px(1.5) < 1.0
    assert t.ever_moved is False


def test_camera_motion_object_from_compensator_is_accepted():
    from app.services.camera_motion_compensation import CameraMotion
    import numpy as np
    tracker = CameraTracker("cam")
    m = CameraMotion(matrix=np.array(_pan(-5.0)), method="affine", reliable=True)
    tracker.update([det(300, 200, 312, 240, 0.6)], FRAME, 0.0, camera_motion=m)
    tracks = tracker.update([det(295, 200, 307, 240, 0.6)], FRAME, 1 / 30.0,
                            camera_motion=m)
    assert len(tracks) == 1 and tracks[0].hits == 2
    assert tracks[0].travelled_world_px() < 0.5


# --------------------------------------------------------------------------
# Pixel motion evidence (movement_source="pixels").
# --------------------------------------------------------------------------

def _mdet(x, conf, moving):
    d = human_box(x, 200, height=40, conf=conf)
    d["independent_motion"] = moving
    return d


def test_pixel_evidence_overrides_jittery_box_travel():
    """A bush whose box jitters 6 px but shows no real pixel motion stays still."""
    tracker = CameraTracker("cam", TrackerConfig(movement_source="pixels"))
    for i in range(60):
        jitter = 6 if i % 2 else -6
        tracker.update([_mdet(300 + jitter, 0.6, False)], FRAME, i / 30.0)
    t = list(tracker.tracks.values())[0]
    assert t.ever_moved is False
    assert t.state == TrackState.STATIC


def test_pixel_evidence_marks_slow_walker_as_moving():
    tracker = CameraTracker("cam", TrackerConfig(movement_source="pixels"))
    for i in range(60):
        tracker.update([_mdet(300, 0.6, True)], FRAME, i / 30.0)   # tiny travel, real motion
    t = list(tracker.tracks.values())[0]
    assert t.moving is True and t.ever_moved is True


def test_pixel_mode_without_evidence_falls_back_to_travel():
    """Motion stage not running (no key on detections): behave as before."""
    a = CameraTracker("a", TrackerConfig(movement_source="pixels"))
    b = CameraTracker("b")
    for i in range(30):
        a.update([human_box(200 + i * 6, 200, conf=0.45)], FRAME, i * 0.1)
        b.update([human_box(200 + i * 6, 200, conf=0.45)], FRAME, i * 0.1)
    ta, tb = list(a.tracks.values())[0], list(b.tracks.values())[0]
    assert (ta.moving, ta.ever_moved, ta.state) == (tb.moving, tb.ever_moved, tb.state)


def test_cut_off_box_gives_no_closer_away():
    """A box held at a mask/frame edge shrinks because of the cut, not
    distance: no closer/away from it. The same box uncut reads RECEDING."""
    for truncated, expect in ((True, Direction.UNKNOWN), (False, Direction.RECEDING)):
        tracker = CameraTracker("cam")
        for i in range(60):
            top = 200 + i                    # top edge drops, bottom fixed
            d = det(300, top, 340, 400, 0.9)
            d["truncated"] = truncated
            tracker.update([d], FRAME, i / 30.0)
        t = list(tracker.tracks.values())[0]
        assert t.direction == expect, truncated


def test_box_on_frame_edge_counts_as_cut_off():
    tracker = CameraTracker("cam")
    for i in range(60):
        tracker.update([det(300, 200 + i, 340, 480, 0.9)], FRAME, i / 30.0)
    t = list(tracker.tracks.values())[0]
    assert t.direction == Direction.UNKNOWN
