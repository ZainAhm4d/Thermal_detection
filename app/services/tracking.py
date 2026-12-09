"""Multi-object tracking, human/animal discrimination and alert arbitration.

Why this exists
---------------
The detector is single-class (``person``). It answers "is there a warm,
person-shaped object", and it answers ``person`` for *everything* it fires on --
a deer, a dog, a sun-warmed rock. It cannot say "not human". So the decision
"should we alert a human?" cannot be made from one detection in one frame; it
has to be made from an object's behaviour over time.

This module turns a stream of per-frame boxes into persistent *tracks*, and
each track into one of four states:

    MOTION     something is there, too new to judge          -> no signal
    UNCONFIRMED  a real object, but too small/far to classify -> low-priority
    ANIMAL     shape says quadruped                           -> suppressed
    HUMAN      shape + confidence + persistence agree          -> ALERT

It also reports whether a track is closing on the camera or walking away,
which for a fixed camera follows from the box height: height is inversely
proportional to distance, so a growing box means an approaching subject.

Deliberately dependency-free (no ByteTrack/``lap``): greedy IoU association is
sufficient for a fixed camera watching a sparse landscape, and it is
deterministic, which makes it testable.
"""
from __future__ import annotations

import itertools
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class TrackState(str, Enum):
    """What we currently believe a track is."""

    MOTION = "motion"
    STATIC = "static_object"
    UNCONFIRMED = "unconfirmed"
    ANIMAL = "animal"
    HUMAN = "human"


class Direction(str, Enum):
    """Where a track is going, relative to the camera."""

    APPROACHING = "approaching"
    RECEDING = "receding"
    STATIC = "static"
    UNKNOWN = "unknown"


class Identity(str, Enum):
    """What a track is, independent of whether it is moving.

    Identity and movement are separate questions. A person standing still is
    still a person; a moving thing is not necessarily a person. Collapsing the
    two into one label meant a stationary human was dismissed as clutter and a
    moving unknown had nothing to report.
    """

    HUMAN = "human"
    ANIMAL = "animal"
    UNKNOWN = "unknown"


class Lateral(str, Enum):
    """Which way a track is crossing the field of view."""

    LEFT = "left"
    RIGHT = "right"
    NONE = "none"
    UNKNOWN = "unknown"


# Shape priors. A standing/walking human is tall and narrow; a quadruped is
# wide and low. At long range this is the single most reliable discriminator
# available without a trained classifier, because it survives the loss of all
# texture detail that makes distant thermal blobs otherwise unidentifiable.
HUMAN_MAX_RATIO = 0.65      # width/height at or below this -> human-shaped
# A real quadruped measures roughly 1.3-2.0 wide-to-tall. Boxes near 1.0 are
# usually a partially occluded or merged *person*, not an animal -- an audit of
# real footage found a 0.93-confidence person at ratio 0.98 being suppressed
# here. Anything between the two bounds stays ambiguous and is never silently
# dropped; it just has to earn confirmation like any other track.
ANIMAL_MIN_RATIO = 1.30     # width/height at or above this -> quadruped-shaped


@dataclass
class TrackerConfig:
    """Tunables. Defaults chosen for a fixed camera on a long open landscape."""

    # --- association ---
    iou_match_threshold: float = 0.25
    max_centroid_distance_ratio: float = 0.08   # of frame diagonal
    max_misses: int = 12                        # frames held before a track dies
    # A track may only absorb a detection of broadly the same size and shape.
    # Without this a 9x27px distant person was handed over to a 25x31px dog
    # passing nearby, and the dog inherited the person's HUMAN label. Ratio
    # limit on both height and aspect between track and detection; 0 = off.
    max_shape_change: float = 2.5               # aspect-ratio change limit
    max_height_change: float = 0.0              # height change limit; 0 = same as above
    shape_gate_on_overlap: bool = True          # also gate IoU (overlapping) matches
    # Fallback (non-overlapping) match radius in body heights; 0 = use only
    # the frame-diagonal limit above, which is ~7 body widths for a distant
    # person and lets unrelated objects be chained together.
    centroid_radius_heights: float = 1.5
    min_centroid_radius_px: float = 8.0

    # --- classification ---
    human_max_ratio: float = HUMAN_MAX_RATIO
    animal_min_ratio: float = ANIMAL_MIN_RATIO
    min_classify_height_px: int = 20            # below this, shape is unreliable
    # Below this share of warm pixels in the upper two-thirds, the heat sits
    # along the bottom of the box: a quadruped, not an upright person.
    min_upright_ratio: float = 0.30
    # The warm mass itself, measured independently of the box the detector
    # drew. A dog merged with a cold tree trunk yields a tall box, but its
    # body is still wider than it is tall and still sits on the ground.
    animal_blob_aspect: float = 1.25            # blob wider than tall = quadruped
    animal_blob_top: float = 0.55               # all warmth below mid-box = on the ground
    animal_low_blob_aspect: float = 0.90        # ...or merely squat, if it also sits low
    # An animal's box and its warm mass agree in shape: both are wide. When a
    # tall narrow box contains a very wide warm mass the detection contradicts
    # itself -- measured on roadside bushes (box 0.29-0.51, blob 1.9-3.1)
    # against the dog (box 1.16, blob 1.44). That is clutter, not an animal.
    min_animal_box_aspect: float = 0.90
    # A single lucky frame must not confirm a person. These require the
    # evidence to be *sustained*, which warm clutter cannot manage.
    min_human_votes: int = 10                   # decisive human-shaped frames
    min_confident_hits: int = 3                 # frames at or above the confidence bar
    # Sustained confidence. Measured against 271 hand-labelled people and 453
    # clutter tracks: a distant person rarely touches 0.80 but holds 0.5-0.7
    # for seconds, while poles, trunks and bushes average 0.39. The rolling
    # mean over the last confirm_window frames is the strongest separator
    # available; motion is not, because camera shake moves everything.
    # Tuned against 69,664 hand-labelled detections (271 people, 453 clutter
    # objects incl. one dog) from the scope footage: 92.9% of frames with a
    # person present report HUMAN; 5 frames in 10.5 min show a false HUMAN;
    # the dog is never reported as a person.
    confirm_window: int = 60                    # frames averaged (2 s at 30 fps)
    confirm_mean_conf: float = 0.52             # rolling mean needed to confirm
    release_mean_conf: float = 0.45             # ...and to stay confirmed (hysteresis)
    stationary_mean_conf: float = 0.85          # bar for something never seen moving
    # Below this rolling mean a track is the detector's noise floor, not a
    # contact: it is reported as background rather than as movement.
    candidate_mean_conf: float = 0.40
    hold_until_judged: bool = False   # unidentified tracks stay MOTION until static_min_frames
    # "Possible person": person-shaped and holding above-noise confidence, but
    # short of confirmation -- typically someone too far away for the
    # detector to be sure. Lets a display show *something* rather than
    # nothing, without claiming a confirmed human.
    possible_mean_conf: float = 0.45
    possible_min_votes: int = 10
    # ...and it must have actually moved. On a fixed camera the background
    # never moves, so this alone removes poles, bushes and warm rocks.
    possible_requires_motion: bool = True
    # Shape is judged on the median of the last shape_window detections, not
    # on a single frame: single-frame boxes jitter enough to flip a person to
    # ANIMAL for a frame, or let a pole slip through as human.
    shape_window: int = 15
    pole_max_ar: float = 0.27         # median box aspect below this = pole/trunk; 0 = off
    max_human_ar: float = 9.0         # median aspect at/above this is not a standing person
    animal_box_ar: float = 9.0        # median box aspect at/above this...
    animal_med_blob: float = 0.85     # ...with a warm mass at least this wide = quadruped
    min_blob_area_frac: float = 0.015           # below this the blob is noise
    human_min_ratio: float = 0.28               # thinner than this = pole, not person
    reject_top_edge: bool = True                # boxes running off the top are structures
    max_height_ratio: float = 0.55              # taller than this share of frame = structure
    min_world_travel_px: float = 14.0           # a person moves; a tree does not
    # ...but 14px is a lot for someone 40px tall at the end of the road, who
    # shifts only a few pixels per second. The bar scales with apparent size so
    # distant subjects are not written off as stationary.
    travel_height_fraction: float = 0.16        # of box height
    min_travel_floor_px: float = 4.0            # never below this
    travel_window_seconds: float = 1.5          # measure travel over a short window
    min_height_rate: float = 0.08               # steady growth per second = approach
    static_min_frames: int = 8                  # observe this long before calling it static
    # --- independent-motion evidence ---
    # What counts as "the object moved":
    #   travel  -- its box centre travelled in world coordinates (no extra stage)
    #   pixels  -- the motion detector saw camera-compensated pixel change on it
    #              (detections carry ``independent_motion``)
    #   either  -- whichever says so
    # Box centres jitter on clutter, so travel alone cannot separate a bush from
    # a slow walker on hand-held footage; pixel evidence can.
    movement_source: str = "travel"
    pixel_motion_window_s: float = 1.0
    pixel_motion_min_share: float = 0.3
    # Whatever movement_source says, an UNIDENTIFIED box (not a confirmed
    # person) counts as moving only with pixel evidence too, when the motion
    # stage supplies it. Box centres of trees and poles drift by a few px a
    # frame on a moving camera; their pixels do not move against the
    # compensated background (measured: 6% of clutter detections vs 21% of
    # people's). Confirmation of people is unaffected.
    unidentified_needs_pixels: bool = True
    animal_veto_confidence: float = 0.85        # shape gate defers above this
    # A person who is standing still has never moved, so the movement test
    # cannot vouch for them. Only a very confident, human-shaped detection is
    # accepted on appearance alone -- the measured vegetation false positive
    # sat at 0.76, well under this bar.
    stationary_confirm_confidence: float = 0.88
    vote_window: int = 30

    # --- human confirmation ---
    confirm_frames: int = 5                     # hits required before alerting
    confirm_confidence: float = 0.80            # peak confidence required
    # 0.80, not 0.55: on real footage the detector fires at 0.76 on a patch of
    # warm vegetation whose box proportions (0.45) are indistinguishable from a
    # person's, so no shape or motion rule can reject it. Confirmed people in
    # the same frames measured 0.92-0.95. Anything below this bar is reported
    # as an unidentified contact rather than claimed as a human.
    confirm_human_vote_ratio: float = 0.6       # share of votes that must be human

    # --- direction ---
    direction_min_samples: int = 6
    direction_min_rate: float = 0.015           # relative height change per second
    lateral_min_rate_px: float = 8.0            # world px per second to call left/right
    # Boxes within this many px of the frame edge are cut off: their height
    # is not used for closer/away. 0 disables.
    edge_margin_px: float = 2.0

    # --- camera pan gate ---
    # While the camera pans, compensation leaves residual motion of a few px
    # per frame (parallax, blur, box jitter) -- more than a slow walker. Then
    # an unidentified box (tree, pole) cannot prove it moved, and no track's
    # left/right can be trusted. Camera speed is a smoothed velocity in frame
    # widths per second, so hand tremor (which reverses) averages out and a
    # sustained pan does not. 0 disables the gate.
    pan_gate_speed: float = 0.15
    pan_gate_smoothing_s: float = 0.5
    # After a pan, the camera must have held still this long before an
    # unidentified box's movement counts (default: the travel window).
    pan_gate_settle_s: float = 0.0

    # --- alert arbitration ---
    realert_seconds: float = 60.0               # per track, per state
    unconfirmed_alert_frames: int = 10          # hits before an unknown contact signals
    camera_alert_min_interval: float = 3.0      # min gap between low-priority alerts


@dataclass
class Track:
    """One tracked object and everything we have learned about it."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    confidence: float
    first_seen: float
    last_seen: float
    peak_confidence: float = 0.0
    hits: int = 1
    misses: int = 0
    state: TrackState = TrackState.MOTION
    direction: Direction = Direction.UNKNOWN
    lateral: Lateral = Lateral.UNKNOWN
    identity: Identity = Identity.UNKNOWN
    # Movement is reported on its own axis, for both humans and unknowns.
    upright_ratio: float = -1.0  # heat distribution; -1 = not measured
    blob_aspect: float = -1.0    # warm-mass width/height; -1 = not measured
    blob_top: float = -1.0       # warm-mass top edge as a fraction of box height
    confident_hits: int = 0      # frames at/above confirm_confidence
    # Per-detection shape measurements: (box aspect, blob aspect, blob top,
    # upright ratio). Medians over a window drive every shape decision.
    shape_hist: Deque[Tuple[float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    strong_hits: int = 0         # frames at/above stationary_confirm_confidence
    possible_human: bool = False  # person-shaped contact, not yet confirmed
    moving: bool = False        # moving right now (within the recent window)
    ever_moved: bool = False    # has moved at some point since first seen
    # Moved while the camera was steady: the only movement evidence trusted
    # for something the detector could not identify.
    steady_moved: bool = False
    # Frames seen while the camera was steady. Calling something background
    # clutter needs it watched still for a while: during a pan every box is
    # undecided, and a person whose confidence is still building must not be
    # labelled CLUTTER meanwhile.
    steady_hits: int = 0
    pixel_moved: bool = False   # independent pixel motion seen at some point
    # (timestamp, centre x, centre y, width, height, confidence)
    history: Deque[Tuple[float, float, float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=120)
    )
    # Camera motion removed: (timestamp, world x, world y, world height,
    # epoch). Only samples from the latest epoch are comparable.
    world_history: Deque[Tuple[float, float, float, float, int]] = field(
        default_factory=lambda: deque(maxlen=120)
    )
    # Best windowed travel ever observed. Kept as a high-water mark so someone
    # who walks into view and then stands still stays a human instead of
    # decaying into "static clutter" -- a sentry that forgets a stopped
    # intruder is worse than useless.
    peak_world_travel: float = 0.0
    # Someone walking straight at the camera hardly moves across the frame --
    # their box grows instead. Without this, a head-on approach (the case that
    # matters most) would be dismissed as stationary clutter.
    peak_height_rate: float = 0.0
    # (timestamp, independent motion seen on this object this frame)
    motion_obs: Deque[Tuple[float, bool]] = field(
        default_factory=lambda: deque(maxlen=120)
    )
    human_votes: int = 0
    animal_votes: int = 0
    ambiguous_votes: int = 0
    # Last state we raised an alert for, and when.
    alerted_state: Optional[TrackState] = None
    alerted_direction: Optional[Direction] = None
    alerted_at: float = 0.0

    # -- geometry helpers -------------------------------------------------
    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def aspect_ratio(self) -> float:
        """Width / height. Guarded against degenerate boxes."""
        h = self.height
        return self.width / h if h > 0 else 0.0

    @property
    def age_seconds(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def total_votes(self) -> int:
        return self.human_votes + self.animal_votes + self.ambiguous_votes

    def travelled_px(self) -> float:
        """Straight-line distance between the first and last known centre."""
        if len(self.history) < 2:
            return 0.0
        _, x0, y0, _, _, _ = self.history[0]
        _, x1, y1, _, _, _ = self.history[-1]
        return math.hypot(x1 - x0, y1 - y0)

    def travelled_world_px(self, window_seconds: float = 0.0) -> float:
        """Distance travelled with camera panning removed.

        This is what separates a walking person from a tree trunk: on a panning
        camera both slide across the image, but only one of them actually moves
        through the world.

        ``window_seconds`` bounds how far back to look. Camera-shift estimates
        carry a small per-frame error, so measuring from a track's first
        sighting lets that error accumulate until a stationary pole looks like
        it crossed the field. A short window keeps the drift bounded.
        """
        pts = self.world_samples()
        if len(pts) < 2:
            return 0.0
        if window_seconds > 0:
            t_end = pts[-1][0]
            recent = [p for p in pts if t_end - p[0] <= window_seconds]
            pts = recent if len(recent) >= 2 else pts[-2:]
        return math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])

    def pixel_motion_share(self, window_seconds: float) -> Optional[float]:
        """Share of recent frames with independent motion on this object.

        None when no motion evidence was supplied (motion stage not running).
        """
        if not self.motion_obs:
            return None
        t_end = self.motion_obs[-1][0]
        recent = [m for t, m in self.motion_obs if t_end - t <= window_seconds]
        return sum(recent) / len(recent) if recent else None

    def world_samples(self) -> List[Tuple[float, float, float, float, int]]:
        """World-frame samples since the last break in camera continuity."""
        if not self.world_history:
            return []
        epoch = self.world_history[-1][4]
        out = []
        for p in reversed(self.world_history):
            if p[4] != epoch:
                break
            out.append(p)
        out.reverse()
        return out

    def height_rate(self, window_seconds: float = 0.0) -> float:
        """Signed trend in box height, as a fraction of height per second.

        A least-squares slope, not a spread: clutter boxes jitter in size by
        tens of percent from frame to frame while trending nowhere, so spread
        cannot tell a wobbling pole from an approaching person. A slope can.
        """
        # World heights: a zoom changes every box's size equally and must not
        # read as someone approaching.
        pts = [(t, hh) for t, _, _, hh, _ in self.world_samples() if hh > 0]
        if window_seconds > 0:
            t_end = pts[-1][0] if pts else 0.0
            recent = [p for p in pts if t_end - p[0] <= window_seconds]
            pts = recent if len(recent) >= 4 else pts
        if len(pts) < 4:
            return 0.0
        n = len(pts)
        mean_t = sum(t for t, _ in pts) / n
        mean_h = sum(hh for _, hh in pts) / n
        var_t = sum((t - mean_t) ** 2 for t, _ in pts)
        if var_t <= 1e-9 or mean_h <= 0:
            return 0.0
        slope = sum((t - mean_t) * (hh - mean_h) for t, hh in pts) / var_t
        return slope / mean_h

    def recent_shape(self, window: int) -> Tuple[float, float, float, float]:
        """Medians of (box aspect, blob aspect, blob top, upright) over the
        last ``window`` detections. Unmeasured values (-1) are ignored; a
        component with no measurements comes back as -1."""
        rows = list(self.shape_hist)[-window:]
        if not rows:
            return (self.aspect_ratio, self.blob_aspect, self.blob_top,
                    self.upright_ratio)

        def med(vals: List[float]) -> float:
            vals = sorted(v for v in vals if v >= 0.0)
            if not vals:
                return -1.0
            mid = len(vals) // 2
            return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])

        return (med([r[0] for r in rows]), med([r[1] for r in rows]),
                med([r[2] for r in rows]), med([r[3] for r in rows]))

    def recent_mean_confidence(self, window: int) -> float:
        """Mean detector confidence over the last ``window`` observations."""
        if not self.history:
            return 0.0
        recent = list(self.history)[-window:]
        return sum(h[5] for h in recent) / len(recent)

    def travel_bar(self, cfg: "TrackerConfig") -> float:
        """How far this particular track must move to count as moving.

        Proportional to its apparent size, because pixels-per-step shrinks with
        distance: a far subject crossing real ground moves a handful of pixels
        while a near one moves dozens.
        """
        return max(
            cfg.min_travel_floor_px,
            min(cfg.min_world_travel_px, cfg.travel_height_fraction * self.height),
        )

    def is_moving(self, min_travel: float, min_height_rate: float) -> bool:
        """Has this track ever shown real movement, across or toward camera?"""
        return (
            self.peak_world_travel >= min_travel
            or self.peak_height_rate >= min_height_rate
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable summary, for events, MQTT and the UI."""
        return {
            "track_id": self.track_id,
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 4),
            "peak_confidence": round(self.peak_confidence, 4),
            "confident_hits": self.confident_hits,
            "strong_hits": self.strong_hits,
            "state": self.state.value,
            "direction": self.direction.value,
            "lateral": self.lateral.value,
            "identity": self.identity.value,
            "upright_ratio": round(self.upright_ratio, 3),
            "blob_aspect": round(self.blob_aspect, 3),
            "blob_top": round(self.blob_top, 3),
            "possible_human": self.possible_human,
            "moving": self.moving,
            "ever_moved": self.ever_moved,
            "steady_moved": self.steady_moved,
            "hits": self.hits,
            "age_seconds": round(self.age_seconds, 2),
            "aspect_ratio": round(self.aspect_ratio, 3),
            "height_px": int(self.height),
            "human_votes": self.human_votes,
            "animal_votes": self.animal_votes,
            "travelled_px": round(self.travelled_px(), 1),
            "peak_world_travel_px": round(self.peak_world_travel, 1),
            "peak_height_rate": round(self.peak_height_rate, 3),
        }


def upright_heat_ratio(gray) -> float:
    """Share of a box's warm pixels that sit in its upper two-thirds.

    Shape cannot separate a dog from a person when the detector merges the
    animal with a bright tree trunk behind it -- the merged box is tall and
    narrow, exactly like a standing human. Heat distribution can: a person's
    warmth runs the height of the box (head, torso, legs), whereas a dog's
    sits entirely along the bottom.

    Returns 0.0-1.0, or -1.0 when there is nothing to measure.
    """
    try:
        import numpy as np
    except Exception:          # pragma: no cover - numpy is a hard dependency
        return -1.0
    arr = np.asarray(gray).astype("float32")
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] < 6:
        return -1.0
    # "Warm" means clearly above this box's own background, so the measure is
    # independent of the scene's overall brightness.
    thresh = float(arr.mean()) + 0.5 * float(arr.std())
    hot = arr > thresh
    total = float(hot.sum())
    if total <= 0:
        return -1.0
    cut = max(1, int(round(arr.shape[0] * 2.0 / 3.0)))
    return float(hot[:cut].sum()) / total


def hot_blob_shape(gray) -> Tuple[float, float]:
    """Shape and placement of the warm mass inside a box.

    ``upright_heat_ratio`` asks how warmth is spread over the box, which fails
    when the detector wraps a tall, empty region around a small animal: the
    dog sits low, but enough stray warmth above it keeps the ratio in human
    range. Measuring the warm mass *itself* avoids depending on the box at
    all. A standing person's body is taller than wide and reaches the top of
    its box; a dog's is wider than tall and sits on the ground.

    Returns ``(aspect, top_fraction)`` where aspect is blob width / height and
    top_fraction is where the blob begins as a share of box height, or
    ``(-1.0, -1.0)`` when there is nothing measurable.
    """
    try:
        import numpy as np
        import cv2
    except Exception:          # pragma: no cover - both are hard dependencies
        return (-1.0, -1.0)
    arr = np.asarray(gray)
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] < 12 or arr.shape[1] < 6:
        return (-1.0, -1.0)
    # Threshold halfway up the box's own warm range. Taking a plain high
    # percentile instead would select nothing on a crisply bimodal crop --
    # a bright body on flat cold ground -- because the percentile lands on
    # the body's own value. This is also independent of absolute temperature.
    base = float(np.percentile(arr, 50))
    peak = float(np.percentile(arr, 99))
    if peak - base < 8.0:
        return (-1.0, -1.0)        # no warm object here, just texture
    mask = (arr > base + 0.5 * (peak - base)).astype("uint8")
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count < 2:
        return (-1.0, -1.0)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[idx][:5])
    if h <= 0 or area < 12:
        return (-1.0, -1.0)
    return (float(w) / float(h), float(y) / float(arr.shape[0]))


def estimate_camera_shift(prev_gray, gray,
                          deadband_px: float = 0.0) -> Tuple[float, float]:
    """Per-frame camera displacement, by phase correlation.

    Returned as the shift to ADD to an image coordinate to cancel the camera's
    own movement, so a stationary object keeps a constant world position.

    Even a camera on a fixed mount sways a pixel or two in wind or when a
    truck passes; uncorrected, that makes poles and bushes register as
    "moving". ``deadband_px`` zeroes sub-pixel estimates, which on a steady
    mount are correlation noise, so they do not accumulate as drift.
    """
    if prev_gray is None or gray is None:
        return (0.0, 0.0)
    try:
        import cv2
        import numpy as np

        a = np.asarray(prev_gray, dtype=np.float32)
        b = np.asarray(gray, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 2:
            return (0.0, 0.0)
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
    except Exception:
        return (0.0, 0.0)
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return (0.0, 0.0)
    if math.hypot(dx, dy) < deadband_px:
        return (0.0, 0.0)
    # phaseCorrelate reports how far the CONTENT moved between frames. To hold
    # a stationary object at a fixed world position we must cancel that, hence
    # the negation -- adding it instead doubles the apparent motion and makes
    # poles look like the fastest-moving things in the scene.
    return (-float(dx), -float(dy))


Mat3 = Tuple[Tuple[float, float, float], Tuple[float, float, float],
             Tuple[float, float, float]]
_IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _mat_mul(a, b) -> Mat3:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))  # type: ignore[return-value]


def _mat_inv(m) -> Optional[Mat3]:
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    inv = (
        ((e * i - f * h), -(b * i - c * h), (b * f - c * e)),
        (-(d * i - f * g), (a * i - c * g), -(a * f - c * d)),
        ((d * h - e * g), -(a * h - b * g), (a * e - b * d)),
    )
    return tuple(tuple(v / det for v in row) for row in inv)  # type: ignore[return-value]


def _mat_apply(m, x: float, y: float) -> Tuple[float, float]:
    w = m[2][0] * x + m[2][1] * y + m[2][2]
    if abs(w) < 1e-12:
        return x, y
    return ((m[0][0] * x + m[0][1] * y + m[0][2]) / w,
            (m[1][0] * x + m[1][1] * y + m[1][2]) / w)


def _mat_scale(m) -> float:
    """Isotropic scale of the linear part (zoom factor)."""
    return math.sqrt(abs(m[0][0] * m[1][1] - m[0][1] * m[1][0])) or 1.0


def _as_mat3(matrix) -> Optional[Mat3]:
    try:
        rows = [[float(v) for v in r] for r in matrix]
    except (TypeError, ValueError):
        return None
    if len(rows) == 2:
        rows.append([0.0, 0.0, 1.0])
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        return None
    if not all(math.isfinite(v) for r in rows for v in r):
        return None
    return tuple(tuple(r) for r in rows)  # type: ignore[return-value]


class WorldFrame:
    """Maps current-image coordinates into a fixed reference ("world") frame.

    Every frame the camera's motion ``M`` (previous image -> current image) is
    folded in, so a scene point keeps one world position however the camera
    pans, tilts or zooms. Heights are scaled into world units too, so zooming
    in does not look like someone approaching.

    A frame whose camera motion could not be estimated breaks continuity: the
    ``epoch`` advances, and movement is never measured across epochs. That is
    what stops one missed whip-pan from making every pole "travel".
    """

    def __init__(self) -> None:
        self.to_world: Mat3 = _IDENTITY
        self.epoch = 0

    def advance(self, matrix: Optional[Mat3], reliable: bool = True) -> None:
        inv = _mat_inv(matrix) if (reliable and matrix is not None) else None
        if inv is None:
            self.epoch += 1
            self.to_world = _IDENTITY
            return
        self.to_world = _mat_mul(self.to_world, inv)

    def point(self, x: float, y: float) -> Tuple[float, float]:
        return _mat_apply(self.to_world, x, y)

    @property
    def scale(self) -> float:
        return _mat_scale(self.to_world)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class CameraTracker:
    """Tracks and classifies objects for a single camera."""

    def __init__(self, camera_id: str, config: Optional[TrackerConfig] = None):
        self.camera_id = camera_id
        self.config = config or TrackerConfig()
        self.tracks: Dict[int, Track] = {}
        self._ids = itertools.count(1)
        self._last_alert_ts: float = float("-inf")
        self._frame_h: float = 0.0
        # Running camera displacement, so world coordinates stay comparable
        # across a pan. Zero for a fixed camera, which is the deployed case.
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self.world = WorldFrame()
        # Smoothed camera velocity (frame widths / s) for the pan gate.
        self._cam_vel: Tuple[float, float] = (0.0, 0.0)
        self._cam_ts: Optional[float] = None
        self._steady_since: Optional[float] = None
        self._gate_active = False
        self.camera_steady: bool = True

    def _update_camera_speed(self, ts: float, w: float,
                             matrix: Optional[Mat3], reliable: bool,
                             given: bool) -> None:
        """Track whether the camera is panning; see ``pan_gate_speed``."""
        cfg = self.config
        prev_ts, self._cam_ts = self._cam_ts, ts
        self._gate_active = cfg.pan_gate_speed > 0 and given
        if not self._gate_active:
            # No camera-motion input at all: a fixed camera.
            self.camera_steady = True
            if self._steady_since is None:
                self._steady_since = ts
            return
        if not reliable or matrix is None:
            # Lost the camera (whip-pan, blur): certainly not steady.
            self._cam_vel = (float("inf"), float("inf"))
        elif prev_ts is not None and ts > prev_ts:
            dt = ts - prev_ts
            vx = matrix[0][2] / max(w, 1.0) / dt
            vy = matrix[1][2] / max(w, 1.0) / dt
            px, py = self._cam_vel
            if not (math.isfinite(px) and math.isfinite(py)):
                px, py = vx, vy
            a = min(1.0, dt / max(cfg.pan_gate_smoothing_s, 1e-6))
            self._cam_vel = (px + a * (vx - px), py + a * (vy - py))
        speed = math.hypot(*self._cam_vel)
        steady = math.isfinite(speed) and speed < cfg.pan_gate_speed
        if steady and not self.camera_steady:
            self._steady_since = ts
        elif not steady:
            self._steady_since = None
        elif self._steady_since is None:
            self._steady_since = ts
        self.camera_steady = steady

    def _world_height(self, track: Track, det: Dict[str, Any], w: float, h: float,
                      world_scale: float) -> float:
        """Box height for the closer/away trend; 0 (= not measured) when cut off.

        A box cut by the frame edge, or by a masked overlay (the caller sets
        ``truncated``), changes height because of the cut, not distance: on
        the scope footage a person beside a car read "GOING AWAY" while the
        box bottom sat fixed on the masked menu bar.
        """
        m = self.config.edge_margin_px
        x1, y1, x2, y2 = track.bbox
        cut = (bool(det.get("truncated", False))
               or (m > 0 and (x1 <= m or y1 <= m or x2 >= w - m or y2 >= h - m)))
        return 0.0 if cut else track.height * world_scale

    def _settled(self, ts: float) -> bool:
        """Steady for long enough that a travel window holds no pan."""
        cfg = self.config
        if not self._gate_active:
            return True
        if not self.camera_steady or self._steady_since is None:
            return False
        settle = cfg.pan_gate_settle_s or cfg.travel_window_seconds
        return ts - self._steady_since >= settle

    # -- association ------------------------------------------------------
    def _match(
        self,
        detections: Sequence[Dict[str, Any]],
        frame_diagonal: float,
    ) -> Tuple[Dict[int, int], List[int]]:
        """Greedily pair tracks to detections.

        Returns ``(track_id -> detection index, unmatched detection indices)``.
        Pairs are taken best-IoU-first, so a confident overlap wins over a
        merely-nearby box. Falls back to centroid proximity, which is what
        recovers a track whose box momentarily collapses or jumps.
        """
        cfg = self.config
        max_dist = cfg.max_centroid_distance_ratio * frame_diagonal

        candidates: List[Tuple[float, int, int]] = []
        for tid, track in self.tracks.items():
            for di, det in enumerate(detections):
                box = det["bbox"]
                compatible = self._shape_compatible(track.bbox, box)
                iou = _iou(track.bbox, box)
                if iou >= cfg.iou_match_threshold:
                    if compatible or not cfg.shape_gate_on_overlap:
                        candidates.append((iou, tid, di))
                    continue
                if not compatible:
                    continue
                tcx, tcy = track.centroid
                dcx = (box[0] + box[2]) / 2.0
                dcy = (box[1] + box[3]) / 2.0
                dist = math.hypot(dcx - tcx, dcy - tcy)
                radius = max_dist
                if cfg.centroid_radius_heights > 0.0:
                    size = max(track.height, float(box[3] - box[1]))
                    radius = min(max_dist, max(cfg.min_centroid_radius_px,
                                               cfg.centroid_radius_heights * size))
                if dist <= radius:
                    # Score below any real IoU match so overlap is preferred.
                    candidates.append((max(1e-6, 0.2 * (1.0 - dist / max_dist)), tid, di))

        candidates.sort(key=lambda c: -c[0])
        pairs: Dict[int, int] = {}
        used_dets: set = set()
        for _, tid, di in candidates:
            if tid in pairs or di in used_dets:
                continue
            pairs[tid] = di
            used_dets.add(di)

        unmatched = [i for i in range(len(detections)) if i not in used_dets]
        return pairs, unmatched

    def _shape_compatible(self, a: Sequence[float], b: Sequence[float]) -> bool:
        """Could detection ``b`` plausibly be the same object as track box ``a``?"""
        cfg = self.config
        limit = cfg.max_shape_change
        if limit <= 0.0:
            return True
        hlimit = cfg.max_height_change or limit
        ah, bh = max(1.0, a[3] - a[1]), max(1.0, b[3] - b[1])
        aar = max(1.0, a[2] - a[0]) / ah
        bar = max(1.0, b[2] - b[0]) / bh
        return max(ah / bh, bh / ah) <= hlimit and max(aar / bar, bar / aar) <= limit

    # -- classification ---------------------------------------------------
    def _vote(self, track: Track) -> None:
        """Cast one shape vote for this frame's box."""
        cfg = self.config
        if track.height < cfg.min_classify_height_px:
            # Too few pixels for shape to mean anything. Explicitly abstain
            # rather than guessing -- a wrong guess here is a false alarm or a
            # missed intruder.
            track.ambiguous_votes += 1
            return
        if cfg.reject_top_edge and track.bbox[1] <= 2:
            # Masts, poles and trees extend past the top of the frame; a person
            # standing on the ground never does. Measured on real clutter that
            # defeated every motion- and shape-based test.
            track.ambiguous_votes += 1
            return
        if self._frame_h and track.height > cfg.max_height_ratio * self._frame_h:
            # Taller than half the frame: a building edge or a whole tree, not
            # a person standing in the scene.
            track.ambiguous_votes += 1
            return
        if 0.0 <= track.upright_ratio < cfg.min_upright_ratio:
            # Warmth pooled at the bottom of the box: four legs, not two.
            track.animal_votes += 1
            return
        if self._blob_says_animal(track):
            # The warm body itself is wider than tall and sits on the ground,
            # however tall the box around it happens to be.
            track.animal_votes += 1
            return
        if self._blob_says_clutter(track):
            # Incoherent detection: never a person, but not an animal either.
            track.ambiguous_votes += 1
            return
        ratio = track.aspect_ratio
        if ratio < cfg.human_min_ratio:
            # Far thinner than any human silhouette -- a pole, a trunk, a mast.
            track.ambiguous_votes += 1
        elif ratio <= cfg.human_max_ratio:
            track.human_votes += 1
        elif ratio >= cfg.animal_min_ratio:
            track.animal_votes += 1
        else:
            track.ambiguous_votes += 1

    def _count_confidence(self, track: Track, conf: float) -> None:
        """Tally how often this track actually clears the confidence bars."""
        cfg = self.config
        if conf >= cfg.confirm_confidence:
            track.confident_hits += 1
        if conf >= cfg.stationary_confirm_confidence:
            track.strong_hits += 1

    def _blob_says_clutter(self, track: Track) -> bool:
        """True when the box and the warm mass inside it disagree in shape.

        A tall, narrow box wrapped around a sprawling warm mass is not a
        coherent object at all -- it is the detector latching onto warm
        roadside vegetation. Reporting it as an animal would be wrong in a way
        a viewer can see; reporting it as clutter is both accurate and honest.
        """
        cfg = self.config
        ar, blob, _top, _up = track.recent_shape(cfg.shape_window)
        if blob < 0.0:
            return False
        return blob >= cfg.animal_blob_aspect and ar < cfg.min_animal_box_aspect

    def _blob_says_animal(self, track: Track) -> bool:
        """True when the warm mass is a ground-hugging quadruped silhouette.

        Both conditions must hold. Width alone would catch a person with arms
        outstretched or two people merged into one box; a low blob alone would
        catch anyone whose head is cut off by the top of the box. Together
        they describe only an animal standing on the ground.
        """
        cfg = self.config
        ar, blob, top, _up = track.recent_shape(cfg.shape_window)
        if blob < 0.0:
            return False                      # not measured
        # A body clearly wider than it is tall is a quadruped wherever it sits
        # in the box. Requiring it to *also* sit low only worked while the
        # detector drew tall, loose boxes; once the box hugs the animal, the
        # mass starts at the top and a low-blob requirement can never fire.
        if blob >= cfg.animal_blob_aspect:
            return ar >= cfg.min_animal_box_aspect
        # Short of that, a merely squat mass still reads as an animal when all
        # of it lies along the ground in the lower half of the box.
        return blob >= cfg.animal_low_blob_aspect and top >= cfg.animal_blob_top

    def _direction(self, track: Track) -> Direction:
        """Approaching / receding, from the trend in box height.

        For a fixed camera, apparent height is inversely proportional to
        distance, so a least-squares slope on height over time gives closing
        rate. Normalised by mean height so it reads the same at any range.
        """
        cfg = self.config
        samples = [(t, h) for t, _, _, h, _ in track.world_samples() if h > 0]
        if len(samples) < cfg.direction_min_samples:
            return Direction.UNKNOWN

        n = len(samples)
        mean_t = sum(t for t, _ in samples) / n
        mean_h = sum(h for _, h in samples) / n
        if mean_h <= 0:
            return Direction.UNKNOWN
        var_t = sum((t - mean_t) ** 2 for t, _ in samples)
        if var_t <= 1e-9:
            return Direction.UNKNOWN
        cov = sum((t - mean_t) * (h - mean_h) for t, h in samples)
        slope = cov / var_t                 # pixels of height per second
        rate = slope / mean_h               # relative, so range-independent

        if rate >= cfg.direction_min_rate:
            return Direction.APPROACHING
        if rate <= -cfg.direction_min_rate:
            return Direction.RECEDING
        return Direction.STATIC

    def _lateral(self, track: Track) -> Lateral:
        """Left or right, from the trend in world x.

        Uses camera-compensated coordinates, so panning the scope across a
        static scene does not make every tree appear to march sideways.
        """
        cfg = self.config
        pts = [(t, x) for t, x, _, _, _ in track.world_samples()]
        if len(pts) < cfg.direction_min_samples:
            return Lateral.UNKNOWN
        n = len(pts)
        mean_t = sum(t for t, _ in pts) / n
        mean_x = sum(x for _, x in pts) / n
        var_t = sum((t - mean_t) ** 2 for t, _ in pts)
        if var_t <= 1e-9:
            return Lateral.UNKNOWN
        slope = sum((t - mean_t) * (x - mean_x) for t, x in pts) / var_t
        if slope >= cfg.lateral_min_rate_px:
            return Lateral.RIGHT
        if slope <= -cfg.lateral_min_rate_px:
            return Lateral.LEFT
        return Lateral.NONE

    def _resolve_identity(self, track: Track) -> Identity:
        """What is it? Answered from appearance and confidence alone.

        Deliberately independent of movement: a person who has stopped walking
        is still a person, so identity must not depend on them moving.
        """
        cfg = self.config
        if track.hits < 2:
            return Identity.UNKNOWN

        # Heat pooled at the bottom of the box outranks the confidence veto
        # below: that veto exists because box *proportions* are a weak guess,
        # whereas where the warmth actually sits is a direct observation. A
        # confident detector score cannot make a four-legged heat signature
        # into an upright person.
        med_ar, med_blob, _top, med_up = track.recent_shape(cfg.shape_window)
        if 0.0 <= med_up < cfg.min_upright_ratio:
            return Identity.ANIMAL
        if self._blob_says_animal(track):
            return Identity.ANIMAL
        # Recent shape, re-checked every frame -- including for a track that
        # is already HUMAN. If what the track is following stops looking like
        # a standing person, it is no longer reported as one.
        if med_ar >= cfg.animal_box_ar and med_blob >= cfg.animal_med_blob:
            return Identity.ANIMAL        # square box around a wide warm body
        if cfg.pole_max_ar > 0.0 and med_ar < cfg.pole_max_ar:
            return Identity.UNKNOWN       # far thinner than any person measured
        if med_ar >= cfg.max_human_ar:
            return Identity.UNKNOWN       # too wide to be someone standing

        decisive = track.human_votes + track.animal_votes
        if decisive > 0 and track.animal_votes > track.human_votes:
            # Shape says quadruped more often than not -- but shape is only a
            # heuristic, and suppression is irreversible. A very confident
            # detection is never silently dropped; it stays UNKNOWN, which
            # reports without claiming a human. Audited against a
            # 0.93-confidence occluded figure the ratio test would have deleted.
            if track.peak_confidence >= cfg.animal_veto_confidence:
                return Identity.UNKNOWN
            return Identity.ANIMAL

        human_ratio = (track.human_votes / decisive) if decisive else 0.0
        looks_human = (
            track.hits >= cfg.confirm_frames
            and track.height >= cfg.min_classify_height_px
            and human_ratio >= cfg.confirm_human_vote_ratio
            # Measured on this footage: tree trunks and poles that reached
            # HUMAN had 3 or fewer human-shaped frames, while every genuine
            # person had 11 or more. A handful of agreeing frames is noise.
            and track.human_votes >= cfg.min_human_votes
        )
        if not looks_human:
            return Identity.UNKNOWN

        # Something seen moving has corroboration beyond its appearance, so the
        # ordinary confidence bar applies. Something that has never moved has
        # only its appearance to go on, and warm clutter can imitate that, so
        # it must clear a higher bar before being called a person.
        # Sustained evidence only. peak_confidence is a high-water mark: one
        # noisy frame at 0.81 once locked a tree trunk in as HUMAN for good.
        # The rolling mean answers "is this *still* confidently a person",
        # which also releases a track that has drifted off a person onto the
        # background behind them.
        mean = track.recent_mean_confidence(cfg.confirm_window)
        if track.identity is Identity.HUMAN:
            # Hysteresis: once confirmed, hold through brief dips (occlusion,
            # a turned body) and release only on a sustained drop.
            return Identity.HUMAN if mean >= cfg.release_mean_conf else Identity.UNKNOWN
        bar = cfg.confirm_mean_conf if track.ever_moved else cfg.stationary_mean_conf
        if mean >= bar:
            return Identity.HUMAN
        # A near, clearly-visible person reaches high confidence within a few
        # frames; confirm them without waiting for the window to fill.
        strong = track.confident_hits if track.ever_moved else track.strong_hits
        if strong >= cfg.min_confident_hits:
            return Identity.HUMAN
        return Identity.UNKNOWN

    def _is_possible_human(self, track: Track) -> bool:
        """Person-shaped, above the noise floor, but not yet confirmed."""
        cfg = self.config
        if track.state is not TrackState.UNCONFIRMED:
            return False
        if cfg.possible_requires_motion and not track.ever_moved:
            return False
        decisive = track.human_votes + track.animal_votes
        return (
            track.human_votes >= cfg.possible_min_votes
            and decisive > 0
            and track.human_votes / decisive >= cfg.confirm_human_vote_ratio
            and track.recent_mean_confidence(cfg.confirm_window)
            >= cfg.possible_mean_conf
        )

    def _resolve_state(self, track: Track) -> TrackState:
        """Combine identity and movement into one reportable state.

        The full matrix:

            moving + human    -> HUMAN        (walking person; direction given)
            still  + human    -> HUMAN        (person standing; flagged still)
            moving + animal   -> ANIMAL       (suppressed)
            still  + animal   -> ANIMAL       (suppressed)
            moving + unknown  -> UNCONFIRMED  (movement detected, unidentified)
            still  + unknown  -> STATIC       (background clutter)
        """
        cfg = self.config
        if track.hits < 2:
            return TrackState.MOTION
        if track.identity is Identity.ANIMAL:
            return TrackState.ANIMAL
        if track.identity is Identity.HUMAN:
            return TrackState.HUMAN
        if self._blob_says_clutter(track):
            # Shape-incoherent vegetation. Camera shake makes almost
            # everything register as "moving" on handheld footage, so this
            # cannot wait for the stationary test below to catch it.
            return TrackState.STATIC
        if cfg.hold_until_judged and track.hits < cfg.static_min_frames:
            # Too new to judge. Reporting every fresh detection as movement
            # made poles and trunks flash amber for their first few frames;
            # a quarter-second wait costs nothing against a walking person.
            return TrackState.MOTION
        if (cfg.candidate_mean_conf > 0.0
                and track.hits >= cfg.static_min_frames
                and track.recent_mean_confidence(cfg.confirm_window)
                < cfg.candidate_mean_conf):
            # Persistently at the detector's noise floor: background, not a
            # contact worth reporting as movement.
            return TrackState.STATIC
        moved = track.steady_moved if self._gate_active else track.ever_moved
        if moved:
            # Real movement with no identification yet: a genuine contact.
            return TrackState.UNCONFIRMED
        if self._gate_active and track.steady_hits < cfg.static_min_frames:
            # Not yet watched with the camera still: undecided, not clutter.
            return TrackState.MOTION
        if track.hits < cfg.static_min_frames:
            # Too young to judge as clutter. On a moving camera every tree
            # enters as a new box, so it waits instead of flashing as
            # movement (measured: 7,697 -> 1,786 unidentified boxes on
            # non-people over the 10.5-min scope clip; confirmed people
            # unchanged).
            return TrackState.MOTION if self._gate_active else TrackState.UNCONFIRMED
        return TrackState.STATIC

    # -- main entry point -------------------------------------------------
    def update(
        self,
        detections: Sequence[Dict[str, Any]],
        frame_shape: Tuple[int, ...],
        timestamp: Optional[float] = None,
        camera_shift: Optional[Tuple[float, float]] = None,
        camera_motion: Any = None,
    ) -> List[Track]:
        """Fold one frame's detections into the track set.

        ``detections`` are dicts with at least ``bbox`` (xyxy) and
        ``confidence``, as produced by ``InferenceService.infer``.
        Returns the tracks visible in this frame.

        Camera motion, when the camera moves, is given either as
        ``camera_motion`` -- a ``CameraMotion`` (or anything with ``matrix``
        and ``reliable``), or a bare 3x3 / 2x3 matrix mapping the previous
        image onto this one -- or, for translation only, as ``camera_shift``
        (the shift to add to an image coordinate to cancel the camera).
        """
        ts = time.time() if timestamp is None else timestamp
        h, w = float(frame_shape[0]), float(frame_shape[1])
        diagonal = math.hypot(w, h) or 1.0
        cfg = self.config
        self._frame_h = h
        matrix: Optional[Mat3] = None
        reliable = True
        if camera_motion is not None:
            raw = getattr(camera_motion, "matrix", camera_motion)
            reliable = bool(getattr(camera_motion, "reliable", True))
            matrix = _as_mat3(raw) if reliable else None
            if matrix is None:
                reliable = False
        elif camera_shift is not None:
            sx, sy = float(camera_shift[0]), float(camera_shift[1])
            matrix = ((1.0, 0.0, -sx), (0.0, 1.0, -sy), (0.0, 0.0, 1.0))
        self._update_camera_speed(
            ts, w, matrix, reliable,
            given=camera_motion is not None or camera_shift is not None)
        settled = self._settled(ts)
        if matrix is not None or not reliable:
            self.world.advance(matrix, reliable)
        if matrix is not None:
            self._pan_x -= matrix[0][2]
            self._pan_y -= matrix[1][2]
            # Carry every track's box along with the scene, so association
            # compares like with like during a pan or zoom.
            zoom = _mat_scale(matrix)
            for track in self.tracks.values():
                x1, y1, x2, y2 = track.bbox
                cx, cy = _mat_apply(matrix, (x1 + x2) / 2.0, (y1 + y2) / 2.0)
                hw, hh = (x2 - x1) * zoom / 2.0, (y2 - y1) * zoom / 2.0
                track.bbox = (int(round(cx - hw)), int(round(cy - hh)),
                              int(round(cx + hw)), int(round(cy + hh)))
        world_scale = self.world.scale
        epoch = self.world.epoch

        pairs, unmatched = self._match(detections, diagonal)

        # Refresh matched tracks.
        for tid, di in pairs.items():
            det = detections[di]
            track = self.tracks[tid]
            x1, y1, x2, y2 = (int(v) for v in det["bbox"])
            conf = float(det.get("confidence", 0.0))
            track.bbox = (x1, y1, x2, y2)
            track.confidence = conf
            track.upright_ratio = float(det.get("upright_ratio", -1.0))
            track.blob_aspect = float(det.get("blob_aspect", -1.0))
            track.blob_top = float(det.get("blob_top", -1.0))
            track.shape_hist.append((track.aspect_ratio, track.blob_aspect,
                                     track.blob_top, track.upright_ratio))
            if "independent_motion" in det:
                track.motion_obs.append((ts, bool(det["independent_motion"])))
            track.peak_confidence = max(track.peak_confidence, conf)
            self._count_confidence(track, conf)
            track.last_seen = ts
            track.hits += 1
            track.misses = 0
            cx, cy = track.centroid
            track.history.append((ts, cx, cy, track.width, track.height, conf))
            wx, wy = self.world.point(cx, cy)
            track.world_history.append((ts, wx, wy, self._world_height(track, det, w, h, world_scale), epoch))
            track.peak_world_travel = max(
                track.peak_world_travel,
                track.travelled_world_px(cfg.travel_window_seconds),
            )
            track.peak_height_rate = max(
                track.peak_height_rate,
                abs(track.height_rate(cfg.travel_window_seconds)),
            )
            self._vote(track)
            bar = track.travel_bar(cfg)
            track.moving = (
                track.travelled_world_px(cfg.travel_window_seconds) >= bar
                or abs(track.height_rate(cfg.travel_window_seconds))
                >= cfg.min_height_rate
            )
            track.ever_moved = track.is_moving(bar, cfg.min_height_rate)
            if cfg.movement_source != "travel":
                share = track.pixel_motion_share(cfg.pixel_motion_window_s)
                if share is not None:
                    pix = share >= cfg.pixel_motion_min_share
                    track.pixel_moved = track.pixel_moved or pix
                    if cfg.movement_source == "pixels":
                        track.moving = pix
                        track.ever_moved = track.pixel_moved
                    else:   # either
                        track.moving = track.moving or pix
                        track.ever_moved = track.ever_moved or track.pixel_moved
            pix_ok = True
            if cfg.unidentified_needs_pixels:
                share = track.pixel_motion_share(cfg.pixel_motion_window_s)
                if share is not None:
                    pix_ok = share >= cfg.pixel_motion_min_share
            if settled:
                track.steady_hits += 1
            if track.moving and settled and pix_ok:
                track.steady_moved = True
            track.direction = self._direction(track)
            track.lateral = self._lateral(track)
            track.identity = self._resolve_identity(track)
            if not settled:
                # Panning: the residual image motion swamps left/right, and
                # an unidentified box (tree, pole) cannot prove it moved. A
                # confirmed person keeps approach/recede: box height is not
                # changed by a pan.
                track.lateral = Lateral.UNKNOWN
            if (not settled or not pix_ok) and track.identity is not Identity.HUMAN:
                track.moving = False
                track.direction = Direction.UNKNOWN
                track.lateral = Lateral.UNKNOWN
            track.state = self._resolve_state(track)
            track.possible_human = self._is_possible_human(track)

        # Age out the rest.
        for tid, track in list(self.tracks.items()):
            if tid in pairs:
                continue
            track.misses += 1
            if track.misses > cfg.max_misses:
                del self.tracks[tid]

        # Open a track for each leftover detection.
        for di in unmatched:
            det = detections[di]
            x1, y1, x2, y2 = (int(v) for v in det["bbox"])
            conf = float(det.get("confidence", 0.0))
            tid = next(self._ids)
            track = Track(
                track_id=tid,
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                first_seen=ts,
                last_seen=ts,
                peak_confidence=conf,
            )
            track.upright_ratio = float(det.get("upright_ratio", -1.0))
            track.blob_aspect = float(det.get("blob_aspect", -1.0))
            track.blob_top = float(det.get("blob_top", -1.0))
            track.shape_hist.append((track.aspect_ratio, track.blob_aspect,
                                     track.blob_top, track.upright_ratio))
            if "independent_motion" in det:
                track.motion_obs.append((ts, bool(det["independent_motion"])))
            self._count_confidence(track, conf)
            cx, cy = track.centroid
            track.history.append((ts, cx, cy, track.width, track.height, conf))
            wx, wy = self.world.point(cx, cy)
            track.world_history.append((ts, wx, wy, self._world_height(track, det, w, h, world_scale), epoch))
            self._vote(track)
            track.identity = self._resolve_identity(track)
            track.state = self._resolve_state(track)
            track.possible_human = self._is_possible_human(track)
            self.tracks[tid] = track

        visible = [self.tracks[tid] for tid in pairs]
        visible.extend(
            t for t in self.tracks.values()
            if t.misses == 0 and t not in visible
        )
        return visible

    # -- alert arbitration ------------------------------------------------
    def alerts(self, tracks: Sequence[Track], timestamp: Optional[float] = None
               ) -> List[Track]:
        """Pick the tracks that should raise an alert right now.

        One alert per track per state, not one per frame -- that is what stops
        a single person walking across the field from producing fifty events.
        A track re-alerts only when it escalates: unknown contact becoming a
        confirmed human, or a confirmed human starting to close on the camera.
        """
        ts = time.time() if timestamp is None else timestamp
        cfg = self.config
        out: List[Track] = []
        for track in tracks:
            if track.state in (TrackState.MOTION, TrackState.STATIC,
                               TrackState.ANIMAL):
                continue
            if (
                track.state == TrackState.UNCONFIRMED
                and track.hits < cfg.unconfirmed_alert_frames
            ):
                # A blob seen for a handful of frames is not yet a contact
                # worth reporting; panning and thermal noise produce many.
                continue
            escalated = (
                track.alerted_state != track.state
                or (
                    track.state == TrackState.HUMAN
                    and track.direction == Direction.APPROACHING
                    and track.alerted_direction != Direction.APPROACHING
                )
            )
            if not escalated and ts - track.alerted_at < cfg.realert_seconds:
                continue
            if not escalated:
                continue
            if (
                track.state == TrackState.UNCONFIRMED
                and ts - self._last_alert_ts < cfg.camera_alert_min_interval
            ):
                # Rate-limit low-priority contacts per camera. A confirmed
                # human is never rate-limited -- that is the alert that counts.
                continue
            track.alerted_state = track.state
            track.alerted_direction = track.direction
            track.alerted_at = ts
            self._last_alert_ts = ts
            out.append(track)
        return out


class TrackingService:
    """One ``CameraTracker`` per camera, created on demand."""

    def __init__(self, config: Optional[TrackerConfig] = None):
        self.config = config or TrackerConfig()
        self.trackers: Dict[str, CameraTracker] = {}
        logger.info("TrackingService initialized")

    def get_tracker(self, camera_id: str) -> CameraTracker:
        tracker = self.trackers.get(camera_id)
        if tracker is None:
            tracker = CameraTracker(camera_id, self.config)
            self.trackers[camera_id] = tracker
        return tracker

    def update(
        self,
        camera_id: str,
        detections: Sequence[Dict[str, Any]],
        frame_shape: Tuple[int, ...],
        timestamp: Optional[float] = None,
        camera_shift: Optional[Tuple[float, float]] = None,
        camera_motion: Any = None,
    ) -> List[Track]:
        return self.get_tracker(camera_id).update(
            detections, frame_shape, timestamp, camera_shift, camera_motion
        )

    def alerts(
        self,
        camera_id: str,
        tracks: Sequence[Track],
        timestamp: Optional[float] = None,
    ) -> List[Track]:
        return self.get_tracker(camera_id).alerts(tracks, timestamp)

    def cleanup_camera(self, camera_id: str) -> None:
        self.trackers.pop(camera_id, None)

    def reset(self) -> None:
        self.trackers.clear()


_tracking_service: Optional[TrackingService] = None


def get_tracking_service() -> TrackingService:
    """Module-level singleton, matching the other services in this package."""
    global _tracking_service
    if _tracking_service is None:
        _tracking_service = TrackingService()
    return _tracking_service
