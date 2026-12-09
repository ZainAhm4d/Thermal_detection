"""Per-camera scene-motion analysis that runs beside the YOLO loop.

YOLO runs at 2-5 fps; camera-motion estimation needs consecutive frames close
in time (a mount turning at 7.5 deg/s moves the SKUA-LR picture ~770 px/s).
So this analyzer runs on its own thread at ``analysis_fps`` (default 15) and,
for every analysed frame:

  1. ``CameraMotionCompensator``  -> how the view moved (pan/tilt/zoom/shake)
  2. ``IndependentMotionDetector`` -> regions moving against the compensated
                                      background
  3. ``MotionTracker``             -> motion-only tracks, verified over time
  4. ``MountController`` (optional)-> scan / follow / yield to the operator

The YOLO loop then takes the most recently analysed frame (``latest()``),
not the newest raw frame, so the camera transform between two YOLO frames is
exact: ``motion_between(previous_snapshot, snapshot)``.

Fusion rule (the YOLO pipeline stays in charge of identity):
  * a motion-only track that overlaps any YOLO track is that object's
    movement -- it is marked explained and never alerts on its own;
  * an unexplained, verified motion-only track is reported as
    "unidentified movement" (or "animal candidate" when wide and low).
    It is a low-priority marker, not a person alarm;
  * by default only tracks born and verified while the camera was
    stationary are reported (see ``alerts_static_only``).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from app.services.camera_motion_compensation import (
    SKUA_LR_OVERLAY,
    CameraMotion,
    CameraState,
    CameraMotionCompensator,
    CompensationConfig,
)
from app.services.intrusion_motion_detector import (
    IndependentMotionDetector,
    MotionDetectorConfig,
)
from app.services.motion_tracker import MotionTrack, MotionTracker, MotionTrackerConfig
from app.services.mount_controller import (
    MountConfig,
    MountController,
    MountStatus,
    MountTransport,
)

logger = logging.getLogger(__name__)

OVERLAYS = {"none": (), "skua_lr": SKUA_LR_OVERLAY}


@dataclass
class SceneMotionSettings:
    analysis_fps: float = 15.0
    gap_s: float = 0.2                    # frame-differencing gap, in seconds
    overlay: str = "none"                 # burned-in HUD to ignore: none | skua_lr
    half_resolution: bool = False         # motion detector at half size (Pi)
    explain_pad_frac: float = 0.5         # YOLO box padding when explaining motion
    # Only report motion-only tracks born and verified while the camera was
    # stationary. On real footage every motion-only track confirmed during a
    # pan/tilt/settle was compensation residue (tree-trunk edges, smear); a
    # scanning mount looks during its dwell, when the camera is still.
    alerts_static_only: bool = True
    tracker: MotionTrackerConfig = field(default_factory=MotionTrackerConfig)
    mount: Optional[MountConfig] = None   # None: no mount control
    mount_transport: Optional[MountTransport] = None


@dataclass
class SceneSnapshot:
    """One analysed frame. ``cum`` maps epoch-reference pixels to this frame."""

    seq: int
    frame: np.ndarray
    timestamp: float
    cum: np.ndarray
    epoch: int
    motion: CameraMotion
    candidates: List[Any]
    status: str
    mount: Optional[MountStatus] = None


def _warp_box(m: np.ndarray, box: Sequence[float]) -> tuple:
    x1, y1, x2, y2 = (float(v) for v in box)
    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float64).T
    q = m @ pts
    q = q[:2] / q[2]
    return (float(q[0].min()), float(q[1].min()), float(q[0].max()), float(q[1].max()))


def _overlaps(a: Sequence[float], b: Sequence[float], pad_frac: float) -> bool:
    w, h = a[2] - a[0], a[3] - a[1]
    px, py = pad_frac * w, pad_frac * h
    return not (b[2] < a[0] - px or b[0] > a[2] + px or b[3] < a[1] - py or b[1] > a[3] + py)


class SceneMotionAnalyzer:
    """Per camera. ``process`` is synchronous; ``start``/``submit`` thread it."""

    def __init__(self, settings: Optional[SceneMotionSettings] = None, camera_id: str = ""):
        self.settings = s = settings or SceneMotionSettings()
        self.camera_id = camera_id
        regions = OVERLAYS.get(s.overlay, ())
        fps = max(1.0, float(s.analysis_fps))
        self.compensator = CameraMotionCompensator(CompensationConfig(ignore_regions=regions))
        self.detector = IndependentMotionDetector(MotionDetectorConfig(
            frame_gap=max(1, int(round(s.gap_s * fps))),
            work_scale=0.5 if s.half_resolution else 1.0,
            ignore_regions=regions,
        ))
        self.tracker = MotionTracker(s.tracker)
        self.mount = (MountController(s.mount_transport, s.mount)
                      if s.mount is not None else None)
        self._lock = threading.Lock()
        self._seq = 0
        self._epoch = 0
        self._cum = np.eye(3)
        self._latest: Optional[SceneSnapshot] = None
        self._explained: Set[int] = set()
        self._static_since: Optional[float] = None
        # YOLO tracks for the mount: (snapshot they were measured on, tracks)
        self._yolo: Optional[tuple] = None
        # threading
        self._pending: Optional[tuple] = None
        self._cv = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_submit = float("-inf")
        self.process_ms: float = 0.0

    # -- analysis ------------------------------------------------------------
    def process(self, frame: np.ndarray, timestamp: float) -> SceneSnapshot:
        t0 = time.perf_counter()
        ts = float(timestamp)
        motion = self.compensator.update(frame, ts)
        result = self.detector.update(frame, motion)
        with self._lock:
            if motion.reliable and motion.method != "init":
                self._cum = np.asarray(motion.matrix, np.float64) @ self._cum
            else:
                self._epoch += 1
                self._cum = np.eye(3)
            if motion.reliable and motion.state == CameraState.STATIONARY:
                if self._static_since is None:
                    self._static_since = ts
            else:
                self._static_since = None
            self.tracker.update(result.candidates, ts, camera_motion=motion)
            self._seq += 1
            snap = SceneSnapshot(self._seq, frame, ts, self._cum.copy(), self._epoch,
                                 motion, list(result.candidates), result.status)
            if self.mount is not None:
                if self.mount.cfg.frame_width_px != frame.shape[1]:
                    self.mount.cfg.frame_width_px = int(frame.shape[1])
                    self.mount.cfg.frame_height_px = int(frame.shape[0])
                snap.mount = self.mount.update(ts, motion, self._mount_tracks(snap))
                for e in snap.mount.events:
                    logger.info("MOUNT camera=%s %s", self.camera_id, e)
            self._latest = snap
        self.process_ms = (time.perf_counter() - t0) * 1000.0
        return snap

    def _mount_tracks(self, snap: SceneSnapshot) -> List[Any]:
        """Last YOLO tracks, moved into this frame by the camera motion since."""
        if self._yolo is None:
            return []
        ref, tracks = self._yolo
        if ref.epoch != snap.epoch or snap.timestamp - ref.timestamp > 2.0:
            return []
        m = snap.cum @ np.linalg.inv(ref.cum)
        out = []
        for t in tracks:
            out.append(SimpleNamespace(track_id=t.track_id, state=t.state,
                                       bbox=tuple(int(round(v)) for v in _warp_box(m, t.bbox))))
        return out

    def latest(self) -> Optional[SceneSnapshot]:
        with self._lock:
            return self._latest

    @staticmethod
    def motion_between(prev: Optional[SceneSnapshot], cur: SceneSnapshot) -> Any:
        """Camera transform from ``prev``'s frame to ``cur``'s, for the tracker.

        ``None`` for the first frame; ``reliable=False`` if continuity broke.
        """
        if prev is None:
            return None
        if prev.epoch != cur.epoch:
            return SimpleNamespace(matrix=None, reliable=False)
        if prev.seq == cur.seq:
            return SimpleNamespace(matrix=np.eye(3), reliable=True)
        return SimpleNamespace(matrix=cur.cum @ np.linalg.inv(prev.cum), reliable=True)

    def after_inference(self, snap: SceneSnapshot, yolo_tracks: Sequence[Any]) -> List[MotionTrack]:
        """Fuse with YOLO tracks measured on ``snap``; return movement alerts.

        Motion tracks overlapping any YOLO track are explained (that object's
        own movement) and never alert. Returns unexplained tracks due an alert.
        """
        with self._lock:
            self._yolo = (snap, list(yolo_tracks))
            latest = self._latest
            if latest is None or latest.epoch != snap.epoch:
                return []
            m = latest.cum @ np.linalg.inv(snap.cum)
            boxes = [_warp_box(m, t.bbox) for t in yolo_tracks]
            live = set(self.tracker.tracks)
            self._explained &= live
            for t in self.tracker.tracks.values():
                if any(_overlaps(b, t.bbox, self.settings.explain_pad_frac) for b in boxes):
                    self._explained.add(t.track_id)
            exclude = set(self._explained)
            if self.settings.alerts_static_only:
                since = self._static_since
                for t in self.tracker.tracks.values():
                    if since is None or t.first_seen < since:
                        exclude.add(t.track_id)
            return self.tracker.alerts(latest.timestamp, exclude=exclude)

    def operator_heard(self, timestamp: float) -> None:
        if self.mount is not None:
            with self._lock:
                self.mount.operator_heard(timestamp)

    # -- threading -----------------------------------------------------------
    def submit(self, frame: np.ndarray, timestamp: float) -> None:
        """Offer a frame (cheap; call from the reader). Decimated to analysis_fps;
        if analysis falls behind, older pending frames are dropped."""
        if timestamp - self._last_submit < 0.9 / max(1.0, self.settings.analysis_fps):
            return
        self._last_submit = timestamp
        with self._cv:
            self._pending = (frame, timestamp)
            self._cv.notify()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"scene-motion-{self.camera_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                while self._pending is None and not self._stop.is_set():
                    self._cv.wait(timeout=0.5)
                item, self._pending = self._pending, None
            if item is None:
                continue
            try:
                self.process(*item)
            except Exception:
                logger.exception("scene motion failed camera=%s", self.camera_id)


def settings_from_config(cfg: Any) -> SceneMotionSettings:
    """Build settings from the ``scene_motion`` section of ``AppConfig``."""
    mount = None
    transport = None
    mode = str(getattr(cfg, "mount_control", "off"))
    if mode in ("dry_run", "rpi_rf"):
        mount = MountConfig(
            enabled=True,
            hfov_deg=float(cfg.mount_hfov_deg),
            vfov_deg=float(cfg.mount_vfov_deg),
            mount_speed_deg_s=float(cfg.mount_speed_deg_s),
            scan_enabled=bool(cfg.mount_scan_enabled),
            arc_left_deg=float(cfg.mount_arc_left_deg),
            arc_right_deg=float(cfg.mount_arc_right_deg),
        )
        if mode == "rpi_rf":
            from app.services.mount_controller import RpiRfTransport
            codes: Dict[str, int] = {k: int(v) for k, v in dict(cfg.rf_codes).items()}
            transport = RpiRfTransport(int(cfg.rf_gpio), codes, int(cfg.rf_pulse_us),
                                       int(cfg.rf_protocol))
    return SceneMotionSettings(
        analysis_fps=float(cfg.analysis_fps),
        overlay=str(cfg.overlay),
        half_resolution=bool(cfg.half_resolution),
        alerts_static_only=bool(getattr(cfg, "movement_alerts_static_only", True)),
        tracker=MotionTrackerConfig(realert_s=float(cfg.movement_realert_s)),
        mount=mount,
        mount_transport=transport,
    )
