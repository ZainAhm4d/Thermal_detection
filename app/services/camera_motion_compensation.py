"""Camera motion compensation for a moving thermal camera.

Why this exists
---------------
When the camera itself moves (hand-held, a tripod being turned, or a
motorised pan/tilt head) the whole scene slides across the image. Frame
differencing and background models read that as movement everywhere, and the
tracker reads every pole and bush as "travelling". This module estimates the
camera's own motion between consecutive frames so later stages can cancel it
and see only what moves *independently* of the camera.

Method (chosen for thermal imagery, which is low-texture and noisy):

1. Work on a downscaled, contrast-equalised copy (CLAHE). Thermal frames have
   little fine texture; equalising brings out enough corners to track, and
   downscaling keeps the cost to a few milliseconds per frame on a CPU.
2. Phase correlation gives a whole-image translation first. It needs no
   features at all, so it still works on fog or sky, and it is used to seed the
   feature tracker so large pans (tens of pixels per frame) are not lost.
3. Corners (``goodFeaturesToTrack``) are tracked with pyramidal Lucas-Kanade,
   with a forward-backward check that drops unreliable tracks.
4. ``estimateAffinePartial2D`` with RANSAC fits translation + rotation + scale.
   That covers pan, tilt, roll and zoom. A long lens (the SKUA-LR's field of
   view is 6.2 deg) looks at distant scenery, where parallax is small and this
   model fits well. A full homography is tried only when the similarity fit
   leaves a clearly larger residual and there are enough inliers to trust it.
5. Burned-in overlays (crosshair, menu text, battery icon) do not move with the
   scene. They are excluded from feature detection, because otherwise they pin
   the estimate to "camera still".

When every method fails (a featureless frame, a sudden whip-pan, a digital
zoom step), the result is flagged ``reliable=False`` and carries an identity
transform. Downstream stages should then hold back motion candidates for that
frame, *not* reset detection or tracking.

Matrix convention: ``CameraMotion.matrix`` is 3x3 and maps a pixel in the
PREVIOUS frame to where that same scene point is in the CURRENT frame, in full
resolution coordinates.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

RelBox = Tuple[float, float, float, float]

# Burned-in overlay of the SKUA-LR binocular's recorded video, as relative
# (x1, y1, x2, y2) boxes. Measured on the 640x480 recordings.
SKUA_LR_OVERLAY: Tuple[RelBox, ...] = (
    (0.000, 0.620, 0.300, 0.880),   # range scale, tank and human icons
    (0.000, 0.845, 1.000, 1.000),   # bottom menu bar
    (0.870, 0.710, 1.000, 0.910),   # battery
    (0.590, 0.780, 0.800, 0.845),   # REC timer
    (0.000, 0.420, 0.075, 0.540),   # left elevation bracket
    (0.925, 0.420, 1.000, 0.540),   # right elevation bracket
    (0.395, 0.468, 0.590, 0.502),   # reticle, horizontal bar
    (0.478, 0.348, 0.508, 0.628),   # reticle, vertical bar
    (0.240, 0.200, 0.305, 0.290),   # corner brackets of the zoom frame
    (0.685, 0.200, 0.740, 0.290),
    (0.240, 0.680, 0.305, 0.760),
    (0.685, 0.680, 0.740, 0.760),
    (0.000, 0.000, 0.032, 1.000),   # black pillarbox bars: static edges
    (0.955, 0.000, 1.000, 1.000),
)


class CameraState(str, Enum):
    """What the camera is doing, as seen from the image."""

    STATIONARY = "stationary"
    PANNING_LEFT = "panning_left"
    PANNING_RIGHT = "panning_right"
    TILTING_UP = "tilting_up"
    TILTING_DOWN = "tilting_down"
    ZOOMING_IN = "zooming_in"
    ZOOMING_OUT = "zooming_out"
    SETTLING = "settling"       # just stopped; residual sway still dying out
    LOST = "lost"               # motion could not be estimated


@dataclass
class CompensationConfig:
    """Tunables. Pixel values are in work-scale pixels unless named *_full."""

    work_width: int = 320               # downscale target; cost scales with area
    clahe_clip: float = 3.0
    clahe_grid: int = 8
    max_corners: int = 400
    quality_level: float = 0.005        # low: thermal corners are weak
    min_distance: int = 6
    border_px: int = 6                  # no features at the very edge
    lk_win: int = 21
    lk_levels: int = 3
    fb_max_err: float = 1.0             # forward-backward consistency limit
    ransac_thresh: float = 1.0
    min_inliers: int = 12
    min_inlier_ratio: float = 0.35
    # With this many inliers the consensus is decisive whatever their share:
    # on real footage, swaying vegetation and walkers held the share at
    # 0.23-0.34 on frames with 90-140 agreeing background points.
    strong_inliers: int = 60
    # A single frame-to-frame step larger than these is not a smooth camera
    # movement: it is a digital zoom step, a NUC flash or a mismatch.
    max_scale_step: float = 0.12
    max_rotation_step_deg: float = 4.0
    # A step this large (share of frame width/height) leaves too little
    # overlap to verify; measured on real frames, 65% steps were mis-matched.
    # The detector should run compensation at the sensor rate (30 fps) so
    # even a 20 deg/s slew stays far below this.
    max_translation_frac: float = 0.45
    use_homography: bool = True
    homography_min_inliers: int = 40
    homography_gain: float = 0.7        # must cut the residual to this share
    phase_min_response: float = 0.06    # below this, phase correlation is noise
    # Grey-level spread (std) below which a frame has nothing to register on:
    # lens cap, NUC shutter, solid fog. Phase correlation still returns a
    # confident-looking answer on such frames, so it must be caught here.
    min_texture_std: float = 2.0
    # --- camera state (full-resolution pixels per second) ---
    moving_px_per_s_full: float = 20.0  # hand tremor measured at ~2-6 px/s
    # Relative scale change per second. Measured on 18,925 hand-held frames
    # at fixed zoom: 0.03 read 12% of frames as zooming, 0.10 read 0.7%.
    zoom_rate_per_s: float = 0.10
    # Camera velocity is the NET displacement over this window divided by its
    # duration. Hand tremor is fast (median 79 px/s frame to frame on the
    # recorded footage) but oscillates and nets ~2 px/s; a pan is sustained.
    velocity_window_s: float = 0.4
    settle_seconds: float = 1.0
    ignore_regions: Sequence[RelBox] = field(default_factory=tuple)


@dataclass
class CameraMotion:
    """Camera motion between the previous frame and this one."""

    matrix: np.ndarray                  # 3x3, previous -> current, full res
    method: str                         # affine | homography | phase | init | failed | zoom_step | too_fast
    reliable: bool
    state: CameraState = CameraState.STATIONARY
    inliers: int = 0
    inlier_ratio: float = 0.0
    residual_px: float = 0.0            # median inlier reprojection error, full res
    phase_response: float = 0.0
    dx: float = 0.0                     # how far the frame centre's content moved
    dy: float = 0.0
    scale: float = 1.0
    rotation_deg: float = 0.0
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    elapsed_ms: float = 0.0

    @property
    def camera_shift(self) -> Tuple[float, float]:
        """Shift to ADD to an image coordinate to cancel the camera's motion.

        Translation-only view of ``matrix``, for consumers (the tracker's world
        coordinates) that do not handle rotation or zoom.
        """
        return (-self.dx, -self.dy)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "reliable": self.reliable,
            "state": self.state.value,
            "inliers": self.inliers,
            "inlier_ratio": round(self.inlier_ratio, 3),
            "residual_px": round(self.residual_px, 3),
            "dx": round(self.dx, 2),
            "dy": round(self.dy, 2),
            "scale": round(self.scale, 4),
            "rotation_deg": round(self.rotation_deg, 3),
            "velocity_px_s": [round(v, 1) for v in self.velocity_px_s],
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _similarity_params(m: np.ndarray, cx: float, cy: float):
    """(dx, dy, scale, rotation_deg) of a 3x3 transform about the frame centre."""
    p = m @ np.array([cx, cy, 1.0])
    px, py = p[0] / p[2], p[1] / p[2]
    a, b = m[0, 0], m[1, 0]
    return (float(px - cx), float(py - cy), float(math.hypot(a, b)),
            float(math.degrees(math.atan2(b, a))))


class CameraMotionCompensator:
    """Per-camera estimator. Feed every frame in order; not thread-safe."""

    def __init__(self, config: Optional[CompensationConfig] = None):
        self.config = config or CompensationConfig()
        cfg = self.config
        self._clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip,
                                      tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
        self._prev_work: Optional[np.ndarray] = None
        self._prev_float: Optional[np.ndarray] = None
        self._feature_mask: Optional[np.ndarray] = None
        self._hann: Optional[np.ndarray] = None
        self._full_shape: Optional[Tuple[int, int]] = None
        self._k = 1.0                       # work / full scale
        self._prev_ts: Optional[float] = None
        self._vel = (0.0, 0.0)
        self._zoom_rate = 0.0
        self._rates: deque = deque(maxlen=256)      # (ts, vx, vy, zoom rate)
        self._last_moving_ts: Optional[float] = None

    # -- setup -------------------------------------------------------------
    def reset(self) -> None:
        self._prev_work = None
        self._prev_float = None
        self._prev_ts = None
        self._vel = (0.0, 0.0)
        self._zoom_rate = 0.0
        self._rates.clear()
        self._last_moving_ts = None

    def _prepare(self, h: int, w: int) -> None:
        cfg = self.config
        self._full_shape = (h, w)
        self._k = min(1.0, cfg.work_width / float(w))
        ww, wh = max(16, int(round(w * self._k))), max(16, int(round(h * self._k)))
        mask = np.zeros((wh, ww), np.uint8)
        b = cfg.border_px
        mask[b:wh - b, b:ww - b] = 255
        for x1, y1, x2, y2 in cfg.ignore_regions:
            # Pad by a few pixels: corners sit on the overlay's edges.
            mask[max(0, int(y1 * wh) - 3):int(y2 * wh) + 3,
                 max(0, int(x1 * ww) - 3):int(x2 * ww) + 3] = 0
        self._feature_mask = mask
        self._hann = cv2.createHanningWindow((ww, wh), cv2.CV_32F)

    def _work_image(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        h, w = gray.shape[:2]
        mask = self._feature_mask
        size = (mask.shape[1], mask.shape[0])
        small = gray if size == (w, h) else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        if small.dtype != np.uint8:
            small = cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        texture = float(small[mask > 0].std()) if mask.any() else 0.0
        eq = self._clahe.apply(small)
        flt = eq.astype(np.float32)
        # Overlays are static; blank them for phase correlation too.
        flt[mask == 0] = float(np.median(flt))
        return eq, flt, texture

    # -- main entry point --------------------------------------------------
    def update(self, frame: Optional[np.ndarray], timestamp: float) -> CameraMotion:
        t0 = cv2.getTickCount()
        if frame is None or frame.size == 0:
            return self._result(np.eye(3), "failed", False, timestamp, t0)
        gray = _to_gray(frame)
        h, w = gray.shape[:2]
        if self._full_shape != (h, w):
            self._prepare(h, w)
            self.reset()
        work, flt, texture = self._work_image(gray)
        prev_work, prev_flt = self._prev_work, self._prev_float
        self._prev_work, self._prev_float = work, flt
        if prev_work is None:
            self._prev_ts = timestamp
            return self._result(np.eye(3), "init", False, timestamp, t0)
        if texture < self.config.min_texture_std:
            return self._result(np.eye(3), "failed", False, timestamp, t0)

        cfg = self.config
        (gx, gy), response = cv2.phaseCorrelate(prev_flt, flt, self._hann)
        phase_ok = (response >= cfg.phase_min_response
                    and math.isfinite(gx) and math.isfinite(gy))

        m_work, method, inliers, ratio, resid = self._feature_fit(
            prev_work, work, (gx, gy) if phase_ok else (0.0, 0.0))
        if m_work is None:
            # Phase correlation is the fallback for scenes with too few
            # corners (fog, sky), never a way to overrule the features: when
            # plenty of corners were tracked and they disagree (a digital zoom
            # step, a whip-pan), a phase peak is just as likely to be wrong.
            if method == "few_features" and phase_ok:
                m_work = np.array([[1, 0, gx], [0, 1, gy], [0, 0, 1]], np.float64)
                method = "phase"
            else:
                return self._result(np.eye(3), method or "failed", False, timestamp,
                                    t0, inliers=inliers, ratio=ratio,
                                    phase_response=response)
        ww, wh = work.shape[1], work.shape[0]
        if (abs(m_work[0, 2]) > cfg.max_translation_frac * ww
                or abs(m_work[1, 2]) > cfg.max_translation_frac * wh):
            return self._result(np.eye(3), "too_fast", False, timestamp, t0,
                                inliers=inliers, ratio=ratio, phase_response=response)

        # Work scale -> full resolution: M_full = S^-1 M S, with S = diag(k, k, 1).
        k = self._k
        s = np.diag([k, k, 1.0])
        s_inv = np.diag([1.0 / k, 1.0 / k, 1.0])
        m_full = s_inv @ m_work @ s
        return self._result(m_full, method, True, timestamp, t0,
                            inliers=inliers, ratio=ratio, resid=resid / k,
                            phase_response=response)

    def _feature_fit(self, prev: np.ndarray, cur: np.ndarray, seed: Tuple[float, float]):
        """Similarity (or homography) from tracked corners; None if untrustworthy."""
        cfg = self.config
        p0 = cv2.goodFeaturesToTrack(prev, cfg.max_corners, cfg.quality_level,
                                     cfg.min_distance, mask=self._feature_mask)
        if p0 is None or len(p0) < cfg.min_inliers:
            return None, "few_features", 0, 0.0, 0.0
        guess = (p0 + np.array(seed, np.float32)).astype(np.float32)
        lk = dict(winSize=(cfg.lk_win, cfg.lk_win), maxLevel=cfg.lk_levels,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, guess.copy(),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        if p1 is None:
            return None, "failed", 0, 0.0, 0.0
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, p0.copy(),
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        fb = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < cfg.fb_max_err)
        a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
        if len(a) < cfg.min_inliers:
            # Corners existed but could not be followed: the frames differ too
            # much (whip-pan, zoom step, NUC flash) -- not a low-texture scene.
            return None, "failed", len(a), 0.0, 0.0
        m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                             ransacReprojThreshold=cfg.ransac_thresh,
                                             maxIters=2000, confidence=0.995)
        if m is None or inl is None:
            return None, "failed", 0, 0.0, 0.0
        inl = inl.ravel().astype(bool)
        n_in = int(inl.sum())
        ratio = n_in / float(len(p0))
        if n_in < cfg.min_inliers or (ratio < cfg.min_inlier_ratio
                                      and n_in < cfg.strong_inliers):
            return None, "failed", n_in, ratio, 0.0
        m3 = np.vstack([m, [0, 0, 1]]).astype(np.float64)
        scale = math.hypot(m[0, 0], m[1, 0])
        rot = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        if abs(scale - 1.0) > cfg.max_scale_step:
            # Consistent, but a jump no smooth zoom makes: a digital zoom step.
            return None, "zoom_step", n_in, ratio, 0.0
        if abs(rot) > cfg.max_rotation_step_deg:
            return None, "failed", n_in, ratio, 0.0
        proj = (a[inl] @ m[:, :2].T) + m[:, 2]
        resid = float(np.median(np.linalg.norm(proj - b[inl], axis=1)))
        method = "affine"

        if (cfg.use_homography and n_in >= cfg.homography_min_inliers
                and resid > 0.5 * cfg.ransac_thresh):
            hmat, hin = cv2.findHomography(a, b, cv2.RANSAC, cfg.ransac_thresh)
            if hmat is not None and hin is not None:
                hin = hin.ravel().astype(bool)
                if hin.sum() >= n_in:
                    pts = cv2.perspectiveTransform(a[hin].reshape(-1, 1, 2), hmat).reshape(-1, 2)
                    h_resid = float(np.median(np.linalg.norm(pts - b[hin], axis=1)))
                    if h_resid < cfg.homography_gain * resid:
                        return (hmat.astype(np.float64), "homography", int(hin.sum()),
                                hin.sum() / float(len(p0)), h_resid)
        return m3, method, n_in, ratio, resid

    # -- state -------------------------------------------------------------
    def _result(self, m: np.ndarray, method: str, reliable: bool, ts: float, t0: int,
                inliers: int = 0, ratio: float = 0.0, resid: float = 0.0,
                phase_response: float = 0.0) -> CameraMotion:
        cfg = self.config
        h, w = self._full_shape or (1, 1)
        dx, dy, scale, rot = _similarity_params(m, w / 2.0, h / 2.0)
        dt = 0.0 if self._prev_ts is None else max(1e-3, ts - self._prev_ts)
        if method != "init":
            self._prev_ts = ts
        if reliable and dt > 0:
            self._rates.append((ts, dt, dx, dy, math.log(max(scale, 1e-6))))
            while len(self._rates) > 1 and ts - self._rates[0][0] > cfg.velocity_window_s:
                self._rates.popleft()
            arr = np.array(self._rates)
            span = float(arr[:, 1].sum())
            self._vel = (float(arr[:, 2].sum() / span), float(arr[:, 3].sum() / span))
            self._zoom_rate = float(arr[:, 4].sum() / span)
        state = self._state(reliable, method, ts)
        elapsed = (cv2.getTickCount() - t0) * 1000.0 / cv2.getTickFrequency()
        return CameraMotion(
            matrix=m, method=method, reliable=reliable, state=state,
            inliers=inliers, inlier_ratio=ratio, residual_px=resid,
            phase_response=float(phase_response), dx=dx, dy=dy, scale=scale,
            rotation_deg=rot, velocity_px_s=self._vel, elapsed_ms=elapsed,
        )

    def _state(self, reliable: bool, method: str, ts: float) -> CameraState:
        cfg = self.config
        if method == "init":
            return CameraState.STATIONARY
        if not reliable:
            return CameraState.LOST
        vx, vy = self._vel
        h, w = self._full_shape or (1, 1)
        # Name the dominant motion: zoom moves the frame edge by rate * w/2.
        zoom_edge_px_s = abs(self._zoom_rate) * w / 2.0
        if (abs(self._zoom_rate) >= cfg.zoom_rate_per_s
                and zoom_edge_px_s >= math.hypot(vx, vy)):
            self._last_moving_ts = ts
            return CameraState.ZOOMING_IN if self._zoom_rate > 0 else CameraState.ZOOMING_OUT
        if math.hypot(vx, vy) >= cfg.moving_px_per_s_full:
            self._last_moving_ts = ts
            # Content sliding left means the camera is turning right.
            if abs(vx) >= abs(vy):
                return CameraState.PANNING_RIGHT if vx < 0 else CameraState.PANNING_LEFT
            return CameraState.TILTING_UP if vy > 0 else CameraState.TILTING_DOWN
        if self._last_moving_ts is not None and ts - self._last_moving_ts < cfg.settle_seconds:
            return CameraState.SETTLING
        return CameraState.STATIONARY


def align_previous(prev_frame: np.ndarray, motion: CameraMotion,
                   erode_px: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Warp the previous frame onto the current one.

    Returns ``(aligned, valid)`` where ``valid`` is 255 where the aligned frame
    has real data. The strip newly exposed by the camera's movement has none,
    and must not be read as motion.
    """
    h, w = prev_frame.shape[:2]
    m = motion.matrix
    if m.shape == (3, 3) and np.allclose(m[2], [0, 0, 1]):
        warp = lambda img, interp, border: cv2.warpAffine(  # noqa: E731
            img, m[:2], (w, h), flags=interp, borderMode=border)
    else:
        warp = lambda img, interp, border: cv2.warpPerspective(  # noqa: E731
            img, m, (w, h), flags=interp, borderMode=border)
    aligned = warp(prev_frame, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE)
    valid = warp(np.full((h, w), 255, np.uint8), cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
    if erode_px > 0:
        valid = cv2.erode(valid, np.ones((2 * erode_px + 1,) * 2, np.uint8))
    return aligned, valid
