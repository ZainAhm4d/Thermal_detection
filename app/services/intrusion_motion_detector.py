"""Independent motion detection on a moving thermal camera.

Finds what moves *by itself* -- a person, an animal, something behind a bush --
after the camera's own motion has been removed by ``camera_motion_compensation``.
It works without a background model, so a pan or zoom does not invalidate it
(MOG2/KNN must relearn the whole scene after every camera move).

Per frame:

1. The two previous frames are warped onto the current one with the camera
   motion (``CameraMotion.matrix``), and each is matched to the current frame's
   brightness and contrast: thermal cameras re-adjust gain (AGC) continuously,
   which would otherwise flag the whole image.
2. Three-frame differencing: a pixel counts only if it differs from BOTH
   earlier frames. A moving object's current position satisfies that; the
   "ghost" it left behind differs from only one frame and drops out.
3. The threshold is set per pixel. The noise level is measured on the frame
   itself (robust median), and is raised along strong edges in proportion to
   the alignment residual: an edge misaligned by half a pixel produces a
   difference of half its gradient, which is not motion.
4. Small specks are removed, nearby fragments merged, and each connected
   region is returned as a candidate with a confidence score.

Whole-frame events (NUC shutter, a failed alignment, a sudden scene change)
flag a large share of the image at once. Such frames return no candidates and
say why, instead of producing a burst of false motion.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.services.camera_motion_compensation import CameraMotion, CameraState

RelBox = Tuple[float, float, float, float]


@dataclass
class MotionDetectorConfig:
    # Compare the current frame with frames this many frames back (and twice
    # that). Distant people walk a fraction of a pixel per frame at 30 fps, so
    # consecutive frames barely differ; a longer baseline lets slow movement
    # accumulate. Tuned on real footage (see scripts/eval_motion_detector.py).
    # 0.2 s gave the best people-vs-clutter separation on the SKUA-LR footage:
    # 6 frames at 30 fps, 1 frame at the add-on's 5 fps analysis rate.
    frame_gap: int = 6
    k_sigma: float = 4.0                # threshold in noise standard deviations
    min_threshold: float = 8.0          # grey levels; floor for a very clean sensor
    # x gradient x misregistration. 2.0 measured best on hand-held SKUA-LR
    # footage: people 3.4x more likely than clutter to show motion (1.0: 2.4x),
    # 60% fewer unverified motion tracks on tree-trunk edges.
    edge_gain: float = 2.0
    min_misregistration_px: float = 0.5
    # While the camera is moving the alignment is less certain and blur
    # differs between frames: demand more.
    moving_k_boost: float = 1.5
    pre_blur: int = 3                   # odd kernel; suppresses pixel noise
    open_px: int = 1                    # speck removal radius
    close_px: int = 3                   # merge fragments of one body
    min_area_px: int = 12
    max_blob_frac: float = 0.25         # one blob larger than this is not an object
    max_total_frac: float = 0.15        # flagged share above this = whole-frame event
    border_px: int = 4
    # Process at this fraction of full resolution (0.5 = a quarter of the
    # pixels). For small CPUs such as a Raspberry Pi; boxes are returned in
    # full-resolution coordinates either way. Pixel settings above (blur,
    # morphology radii, border) apply at the working resolution; areas and
    # misregistration are given in full-resolution units.
    work_scale: float = 1.0
    # Noise this many times its recent level means the frame as a whole
    # changed (NUC shutter, failed alignment), not that the sensor got noisy.
    max_noise_jump: float = 3.0
    ignore_regions: Sequence[RelBox] = field(default_factory=tuple)


@dataclass
class MotionCandidate:
    bbox: Tuple[int, int, int, int]
    area: int
    score: float                        # mean excess over threshold (1.0 = at threshold)
    centroid: Tuple[float, float]

    def to_dict(self) -> dict:
        return {"bbox": list(self.bbox), "area": self.area,
                "score": round(self.score, 3),
                "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)]}


@dataclass
class MotionResult:
    candidates: List[MotionCandidate]
    status: str                         # ok | warmup | camera_lost | global_change
    flagged_frac: float = 0.0
    noise_sigma: float = 0.0
    elapsed_ms: float = 0.0
    mask: Optional[np.ndarray] = None   # final binary mask (for debugging views)


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def _match_photometry(src: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear gain/offset making ``src`` match ``ref`` (robust percentiles)."""
    sel = valid[::4, ::4] > 0
    a, b = src[::4, ::4][sel], ref[::4, ::4][sel]
    if a.size < 100:
        return src
    a10, a50, a90 = np.percentile(a, (10, 50, 90))
    b10, b50, b90 = np.percentile(b, (10, 50, 90))
    gain = (b90 - b10) / (a90 - a10) if (a90 - a10) > 1e-3 else 1.0
    gain = float(np.clip(gain, 0.5, 2.0))
    return (src - a50) * gain + b50


class IndependentMotionDetector:
    """Per-camera detector. Feed every frame in order with its CameraMotion."""

    def __init__(self, config: Optional[MotionDetectorConfig] = None):
        self.config = config or MotionDetectorConfig()
        # (frame, transform from that frame to the latest frame)
        self._hist: Deque[Tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=2 * max(1, self.config.frame_gap))
        self._shape: Optional[Tuple[int, int]] = None
        self._static_mask: Optional[np.ndarray] = None
        self._sigma_ref: Optional[float] = None

    def reset(self) -> None:
        self._hist.clear()

    def _prepare(self, h: int, w: int) -> None:
        cfg = self.config
        self._shape = (h, w)
        m = np.zeros((h, w), np.uint8)
        b = cfg.border_px
        m[b:h - b, b:w - b] = 255
        for x1, y1, x2, y2 in cfg.ignore_regions:
            m[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 0
        self._static_mask = m
        self._hist.clear()

    def update(self, frame: Optional[np.ndarray], motion: CameraMotion,
               keep_mask: bool = False) -> MotionResult:
        t0 = cv2.getTickCount()
        cfg = self.config
        if frame is None or frame.size == 0:
            self._hist.clear()
            return MotionResult([], "camera_lost")
        gray = _gray(frame)
        sc = float(cfg.work_scale) if 0.0 < cfg.work_scale < 1.0 else 1.0
        if sc != 1.0:
            fh, fw = gray.shape[:2]
            gray = cv2.resize(gray, (max(16, int(round(fw * sc))), max(16, int(round(fh * sc)))),
                              interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
        if self._shape != (h, w):
            self._prepare(h, w)
        k = cfg.pre_blur
        cur = cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32) if k > 1 \
            else gray.astype(np.float32)

        if not motion.reliable or motion.method == "init":
            # Continuity is broken: earlier frames cannot be aligned to this one.
            self._hist.clear()
            self._hist.append((cur, np.eye(3)))
            return MotionResult([], "camera_lost" if motion.method != "init" else "warmup",
                                elapsed_ms=self._ms(t0))

        m = np.asarray(motion.matrix, np.float64)
        if sc != 1.0:
            sm = np.diag([sc, sc, 1.0])
            m = sm @ m @ np.diag([1.0 / sc, 1.0 / sc, 1.0])
        gap = max(1, cfg.frame_gap)
        self._hist = deque(((f, m @ t) for f, t in self._hist), maxlen=2 * gap)
        if len(self._hist) < 2 * gap:
            self._hist.append((cur, np.eye(3)))
            return MotionResult([], "warmup", elapsed_ms=self._ms(t0))

        diffs, valid = [], self._static_mask.copy()
        for f, t in (self._hist[-gap], self._hist[0]):     # t-gap, t-2*gap
            # The scene mask travels with the frame: the earlier frame's
            # overlay (reticle, side markers, black pillarbox bars) is moved by
            # the alignment onto real scenery, and comparing it there reads as
            # motion. Only pixels that were scene in BOTH frames are compared.
            if np.allclose(t[2], (0, 0, 1)):
                aligned = cv2.warpAffine(f, t[:2], (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
                ok = cv2.warpAffine(self._static_mask, t[:2], (w, h),
                                    flags=cv2.INTER_NEAREST, borderValue=0)
            else:
                aligned = cv2.warpPerspective(f, t, (w, h), flags=cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_REPLICATE)
                ok = cv2.warpPerspective(self._static_mask, t, (w, h),
                                         flags=cv2.INTER_NEAREST, borderValue=0)
            valid &= cv2.erode(ok, np.ones((5, 5), np.uint8))
            aligned = _match_photometry(aligned, cur, valid)
            diffs.append(np.abs(cur - aligned))
        self._hist.append((cur, np.eye(3)))

        d = np.minimum(diffs[0], diffs[1])
        v = valid > 0
        if v.sum() < 0.2 * h * w:
            return MotionResult([], "camera_lost", elapsed_ms=self._ms(t0))

        # Robust noise from the 25th percentile of the difference: for
        # |N(0, s)| it equals 0.3186 s, and it stays valid until three
        # quarters of the image has changed (the median breaks at half).
        sigma = float(np.percentile(diffs[0][v][::7], 25)) / 0.3186
        ref = self._sigma_ref
        if ref is not None and sigma > cfg.max_noise_jump * max(ref, 1.0):
            return MotionResult([], "global_change", noise_sigma=sigma,
                                elapsed_ms=self._ms(t0))
        self._sigma_ref = sigma if ref is None else 0.95 * ref + 0.05 * sigma
        moving = motion.state not in (CameraState.STATIONARY,)
        kk = cfg.k_sigma * (cfg.moving_k_boost if moving else 1.0)
        gx = cv2.Sobel(cur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(cur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        grad = cv2.magnitude(gx, gy)
        misreg = max(cfg.min_misregistration_px, float(motion.residual_px)) * sc
        thresh = max(cfg.min_threshold, kk * sigma) + cfg.edge_gain * misreg * grad

        raw = ((d > thresh) & v).astype(np.uint8) * 255
        flagged = float(raw[v].mean() / 255.0)
        if flagged > cfg.max_total_frac:
            return MotionResult([], "global_change", flagged_frac=flagged,
                                noise_sigma=sigma, elapsed_ms=self._ms(t0),
                                mask=raw if keep_mask else None)
        if cfg.open_px > 0:
            r = cfg.open_px
            raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        if cfg.close_px > 0:
            r = cfg.close_px
            raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))

        n, labels, stats, cents = cv2.connectedComponentsWithStats(raw, connectivity=8)
        ratio = d / np.maximum(thresh, 1e-3)
        cands: List[MotionCandidate] = []
        for i in range(1, n):
            x, y, bw, bh, area = (int(s) for s in stats[i])
            if area < cfg.min_area_px * sc * sc or area > cfg.max_blob_frac * h * w:
                continue
            roi = labels[y:y + bh, x:x + bw] == i
            score = float(ratio[y:y + bh, x:x + bw][roi].mean())
            cands.append(MotionCandidate(
                (int(x / sc), int(y / sc), int(round((x + bw) / sc)), int(round((y + bh) / sc))),
                int(round(area / (sc * sc))), score,
                (float(cents[i][0]) / sc, float(cents[i][1]) / sc)))
        cands.sort(key=lambda c: -c.score * c.area)
        return MotionResult(cands, "ok", flagged_frac=flagged, noise_sigma=sigma,
                            elapsed_ms=self._ms(t0), mask=raw if keep_mask else None)

    @staticmethod
    def _ms(t0: int) -> float:
        return (cv2.getTickCount() - t0) * 1000.0 / cv2.getTickFrequency()


def attach_motion_evidence(detections: List[dict], candidates: Sequence[MotionCandidate],
                           pad: int = 4) -> List[MotionCandidate]:
    """Mark detections that independent motion touches; return the rest.

    Sets ``independent_motion`` (bool) on every detection dict -- the tracker
    reads it as movement evidence -- and returns the motion candidates that
    touch no detection: movement the person detector did not explain (an
    animal, a partly hidden person, anything else), for the motion tracker.
    """
    used = [False] * len(candidates)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        hit = False
        for i, c in enumerate(candidates):
            cx1, cy1, cx2, cy2 = c.bbox
            if cx2 >= x1 - pad and cx1 <= x2 + pad and cy2 >= y1 - pad and cy1 <= y2 + pad:
                hit = True
                used[i] = True
        det["independent_motion"] = hit
    return [c for c, u in zip(candidates, used) if not u]
