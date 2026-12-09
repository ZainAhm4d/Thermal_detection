"""Tracking and verification of independent movement the person detector missed.

Input: motion candidates from ``intrusion_motion_detector`` that touch no YOLO
detection (see ``attach_motion_evidence``) -- an animal in the bushes, a person
only partly visible, anything moving that the detector did not label.

A single motion blob is never an event. A motion track is CONFIRMED only when,
over a short window and in camera-compensated world coordinates, it:

  * keeps reappearing (``min_hit_share`` of frames, for ``min_age_s``),
  * actually gets somewhere (net displacement >= ``min_net_travel_px``), and
  * gets there consistently (net / path length >= ``min_straightness``), and
  * is not explained by the camera's own motion (parallax test below).

The last test is what rejects vegetation: a bush in wind moves back and forth
around one spot, so its path is long but its net displacement is near zero.
A walker's path and net displacement are nearly equal.

Parallax: when the camera itself shifts (hand-held, or a head that is not
rotating about the lens centre), near objects such as tree trunks slide
against the distant scene in step with the camera. Their world displacement is
then a multiple ``k`` of the camera's content shift, with ``k > 0`` (they move
WITH the image flow, only further). A track whose displacement is mostly
explained that way is rejected. A walker the operator is following moves
AGAINST the image flow (``k < 0``) and is kept.

Tracks coast through short occlusions (``max_coast_s``): a body passing behind
a bush keeps its ID and its evidence when it reappears nearby.

Classification is deliberately modest: a confirmed track whose blob is clearly
wider than tall is labelled ``animal_candidate``; everything else is
``unidentified``. Only the person detector can make something HUMAN.
"""
from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from app.services.tracking import WorldFrame, _as_mat3, _iou, _mat_apply, _mat_scale


class MotionTrackState(str, Enum):
    CANDIDATE = "candidate"                 # seen, not yet verified
    UNIDENTIFIED = "unidentified_movement"  # verified independent movement
    ANIMAL_CANDIDATE = "animal_candidate"   # verified, and shaped like a quadruped


@dataclass
class MotionTrackerConfig:
    match_radius_px: float = 20.0           # minimum association radius
    match_radius_sizes: float = 1.5         # ...or this many object sizes
    max_coast_s: float = 2.0                # occlusion tolerance
    window_s: float = 2.0                   # verification window
    min_age_s: float = 1.0
    min_hit_share: float = 0.4
    min_net_travel_px: float = 8.0          # world pixels over the window
    min_straightness: float = 0.5           # net displacement / path length
    animal_aspect: float = 1.3              # median blob w/h at or above -> animal hint
    parallax_test: bool = True
    realert_s: float = 60.0


@dataclass
class MotionTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]
    first_seen: float
    last_seen: float
    hits: int = 1
    state: MotionTrackState = MotionTrackState.CANDIDATE
    score: float = 0.0
    # (timestamp, world x, world y, epoch)
    world: Deque[Tuple[float, float, float, int]] = field(
        default_factory=lambda: deque(maxlen=300))
    seen: Deque[Tuple[float, bool]] = field(default_factory=lambda: deque(maxlen=300))
    aspects: Deque[float] = field(default_factory=lambda: deque(maxlen=60))
    # Camera content shift at this track's position, every frame: (ts, dx, dy).
    cam: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=300))
    alerted_at: Optional[float] = None

    @property
    def confirmed(self) -> bool:
        return self.state is not MotionTrackState.CANDIDATE

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _samples(self, window_s: float, now: float):
        if not self.world:
            return []
        epoch = self.world[-1][3]
        return [p for p in self.world if p[3] == epoch and now - p[0] <= window_s]

    def path_stats(self, window_s: float, now: float) -> Tuple[float, float]:
        """(net displacement, path length) in world pixels over the window."""
        pts = self._samples(window_s, now)
        if len(pts) < 2:
            return 0.0, 0.0
        # Light smoothing: blob centroids jitter by a pixel or two, which
        # would otherwise inflate the path length of a genuine walker.
        k = 3
        sm = [(sum(p[1] for p in pts[max(0, i - k):i + k + 1]) / len(pts[max(0, i - k):i + k + 1]),
               sum(p[2] for p in pts[max(0, i - k):i + k + 1]) / len(pts[max(0, i - k):i + k + 1]))
              for i in range(len(pts))]
        net = math.hypot(sm[-1][0] - sm[0][0], sm[-1][1] - sm[0][1])
        path = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(sm, sm[1:]))
        return net, path

    def camera_explained(self, window_s: float, now: float) -> Tuple[float, float]:
        """(k, residual net travel) after removing camera-locked motion.

        Fits world step = k * camera step over the window by least squares.
        """
        pts = self._samples(window_s, now)
        if len(pts) < 3:
            return 0.0, 0.0
        steps, cams = [], []
        cam = [c for c in self.cam if pts[0][0] < c[0] <= pts[-1][0]]
        j = 0
        for a, b in zip(pts, pts[1:]):
            cx = cy = 0.0
            while j < len(cam) and cam[j][0] <= b[0]:
                if cam[j][0] > a[0]:
                    cx += cam[j][1]
                    cy += cam[j][2]
                j += 1
            steps.append((b[1] - a[1], b[2] - a[2]))
            cams.append((cx, cy))
        cc = sum(x * x + y * y for x, y in cams)
        if cc < 1e-6:
            return 0.0, math.hypot(sum(s[0] for s in steps), sum(s[1] for s in steps))
        k = sum(s[0] * c[0] + s[1] * c[1] for s, c in zip(steps, cams)) / cc
        rx = sum(s[0] - k * c[0] for s, c in zip(steps, cams))
        ry = sum(s[1] - k * c[1] for s, c in zip(steps, cams))
        return k, math.hypot(rx, ry)

    def hit_share(self, window_s: float, now: float) -> float:
        recent = [s for t, s in self.seen if now - t <= window_s]
        return sum(recent) / len(recent) if recent else 0.0

    def to_dict(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = self.last_seen if now is None else now
        net, path = self.path_stats(2.0, now)
        return {"track_id": self.track_id, "bbox": list(self.bbox),
                "state": self.state.value, "hits": self.hits,
                "age_s": round(now - self.first_seen, 2),
                "net_travel_px": round(net, 1), "path_px": round(path, 1),
                "score": round(self.score, 2)}


class MotionTracker:
    """Per-camera tracker for motion candidates. Feed every frame in order."""

    def __init__(self, config: Optional[MotionTrackerConfig] = None):
        self.config = config or MotionTrackerConfig()
        self.tracks: Dict[int, MotionTrack] = {}
        self.world = WorldFrame()
        self._ids = itertools.count(1)

    def update(self, candidates: Sequence[Any], timestamp: float,
               camera_motion: Any = None) -> List[MotionTrack]:
        """Fold this frame's leftover motion candidates in; return live tracks.

        ``candidates`` are ``MotionCandidate`` objects (or dicts with ``bbox``
        and ``score``). ``camera_motion`` as for ``CameraTracker.update``.
        """
        cfg = self.config
        ts = float(timestamp)
        matrix, reliable = None, True
        if camera_motion is not None:
            raw = getattr(camera_motion, "matrix", camera_motion)
            reliable = bool(getattr(camera_motion, "reliable", True))
            matrix = _as_mat3(raw) if reliable else None
            reliable = matrix is not None
        if camera_motion is not None:
            self.world.advance(matrix, reliable)
        if matrix is not None:
            zoom = _mat_scale(matrix)
            for t in self.tracks.values():
                x1, y1, x2, y2 = t.bbox
                ox, oy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                cx, cy = _mat_apply(matrix, ox, oy)
                t.cam.append((ts, cx - ox, cy - oy))
                hw, hh = (x2 - x1) * zoom / 2.0, (y2 - y1) * zoom / 2.0
                t.bbox = (int(round(cx - hw)), int(round(cy - hh)),
                          int(round(cx + hw)), int(round(cy + hh)))

        boxes, scores = [], []
        for c in candidates:
            b = getattr(c, "bbox", None) or c["bbox"]
            boxes.append(tuple(int(v) for v in b))
            scores.append(float(getattr(c, "score", None) or c.get("score", 1.0)))

        # Greedy association: overlap first, then nearest within radius.
        pairs: List[Tuple[float, int, int]] = []
        for tid, t in self.tracks.items():
            tcx, tcy = t.centroid
            size = max(t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1], 1)
            coast = ts - t.last_seen
            radius = max(cfg.match_radius_px, cfg.match_radius_sizes * size) * (1.0 + coast)
            for di, b in enumerate(boxes):
                iou = _iou(t.bbox, b)
                d = math.hypot((b[0] + b[2]) / 2.0 - tcx, (b[1] + b[3]) / 2.0 - tcy)
                if iou > 0.0:
                    pairs.append((1.0 + iou, tid, di))
                elif d <= radius:
                    pairs.append((1.0 - d / (radius + 1e-6), tid, di))
        pairs.sort(key=lambda p: -p[0])
        matched: Dict[int, int] = {}
        used = set()
        for _, tid, di in pairs:
            if tid in matched or di in used:
                continue
            matched[tid] = di
            used.add(di)

        epoch = self.world.epoch
        for tid, di in matched.items():
            t = self.tracks[tid]
            b = boxes[di]
            t.bbox, t.last_seen, t.hits = b, ts, t.hits + 1
            t.score = 0.8 * t.score + 0.2 * scores[di]
            cx, cy = t.centroid
            wx, wy = self.world.point(cx, cy)
            t.world.append((ts, wx, wy, epoch))
            t.seen.append((ts, True))
            t.aspects.append((b[2] - b[0]) / max(1.0, float(b[3] - b[1])))
        for tid, t in list(self.tracks.items()):
            if tid in matched:
                continue
            t.seen.append((ts, False))
            if ts - t.last_seen > cfg.max_coast_s:
                del self.tracks[tid]
        for di, b in enumerate(boxes):
            if di in used:
                continue
            t = MotionTrack(next(self._ids), b, ts, ts, score=scores[di])
            cx, cy = t.centroid
            wx, wy = self.world.point(cx, cy)
            t.world.append((ts, wx, wy, epoch))
            t.seen.append((ts, True))
            t.aspects.append((b[2] - b[0]) / max(1.0, float(b[3] - b[1])))
            self.tracks[t.track_id] = t

        for t in self.tracks.values():
            self._verify(t, ts)
        return [t for t in self.tracks.values() if t.last_seen == ts]

    def _verify(self, t: MotionTrack, now: float) -> None:
        cfg = self.config
        if t.confirmed:
            return          # latched until the track is lost
        if now - t.first_seen < cfg.min_age_s:
            return
        if t.hit_share(cfg.window_s, now) < cfg.min_hit_share:
            return
        net, path = t.path_stats(cfg.window_s, now)
        if net < cfg.min_net_travel_px or path <= 0 or net / path < cfg.min_straightness:
            return
        if cfg.parallax_test:
            k, resid = t.camera_explained(cfg.window_s, now)
            if k > 0 and resid < cfg.min_net_travel_px:
                return      # moves in step with the image flow: parallax
        aspects = sorted(t.aspects)
        med = aspects[len(aspects) // 2] if aspects else 0.0
        t.state = (MotionTrackState.ANIMAL_CANDIDATE if med >= cfg.animal_aspect
                   else MotionTrackState.UNIDENTIFIED)

    def alerts(self, now: float, exclude: Optional[Set[int]] = None) -> List[MotionTrack]:
        """Confirmed tracks due an alert: once, then at most every realert_s.

        ``exclude``: track ids not to alert on (e.g. movement already explained
        by a YOLO track); they are not marked as alerted.
        """
        out = []
        for t in self.tracks.values():
            if not t.confirmed or t.last_seen != now:
                continue
            if exclude and t.track_id in exclude:
                continue
            if t.alerted_at is None or now - t.alerted_at >= self.config.realert_s:
                t.alerted_at = now
                out.append(t)
        return out
