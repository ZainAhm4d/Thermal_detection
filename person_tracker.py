"""
Person detection + ByteTrack tracking, shared by usb_camera_viewer.py and process_video.py.

Each person gets a stable ID while in view, a time-in-view counter, and the number of
unique people seen is counted.

Thresholds:
  - A NEW person (new ID) is only created from a detection with confidence >= conf (default 0.6).
  - A new track is confirmed by a follow-up detection >= 0.45; once tracked, detections >= 0.3
    keep the same ID alive through short dips (partly hidden, turning, blur).
    Weak detections never create new people.
  - A track is only shown/counted after it scored >= conf in at least 2 more frames (drops flukes)
    AND reached a peak score >= confirm (default 0.88) at least once. Trees, bushes and other
    person-like objects rarely get that sure; real people do (measured on a labelled recording:
    false boxes -97%, real-person frames kept 95%).
  - Size-based confirmation: distant people score lower, so a SMALL box (shorter than
    small_height, default 12% of the frame height, ~58 px on 480p) only needs a peak >= small_confirm
    (default 0.7). Large boxes keep the strict 0.88. Once confirmed, a person stays confirmed
    when they come closer and their box grows.
  - The model runs at two resolutions (640 and 1280) and the results are merged: 640 is better
    for large/close people, 1280 for small/distant ones.
  - Boxes shorter than min_height (default 5% of the frame height, ~24 px on 480p = a person at
    ~420 m on the SKUA LR at zoom x1) are ignored. Going lower (2% = ~1000 m) was tested: on the
    SKUA recordings it only added the HUD letters ("1" of Zoom X1, "M" of Menu, "W" of W-Hot,
    range-scale digits) as permanent false people, and no real person.
  - Boxes wider than 0.8 x their height are ignored (max_ratio). Upright people measure ~0.3-0.5;
    a dog seen side-on measured ~1.0 on recording 181840 and was boxed with the old 1.2 limit.
  - If two boxes mostly overlap, only the longer-established one is shown (no double boxes).
  - A lost person keeps their ID for ~2 seconds; after that, a reappearance gets a new ID.
  - Only people tracked for at least 0.5 s count as "unique people" (filters one-frame flickers).

Direction: each person is labelled "approaching" (box growing), "away" (shrinking) or unknown,
from the trend of their box height over up to 60 s (see DirectionEstimator).

Distance: estimated from box height with the SKUA LR optics (see FOCAL_PX), corrected for the
digital zoom read from the on-screen "Zoom Xn" text (see ZoomReader).

Left / right: from the sideways movement of the box centre, with the camera's own panning/shake
removed (see CameraMotion) and measured in body heights per second so one threshold works at any
distance and zoom (see LateralEstimator). "Left"/"right" are as seen in the image.
"""
import colorsys
from typing import Dict, List, Optional

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from app.services.inference import InferenceService

KEEP_ALIVE_CONF = 0.3  # ByteTrack's second-stage (low score) threshold
CONFIRM_CONF = 0.45    # ByteTrack's first-stage threshold (also confirms new tracks)
MIN_HITS = 2           # frames with score >= conf (after activation) before a track is shown/counted
BASE_IMGSZ = 640       # always run at this resolution too, then merge with imgsz
MERGE_IOU = 0.5        # boxes from the two resolutions overlapping more than this are one detection
OVERLAP_DUPLICATE = 0.7  # intersection / smaller box area above which two boxes are one person

# Direction (towards / away from the camera) from the trend of box height over time.
# Apparent height ~ 1 / distance, so the relative change per second = walking speed / distance:
# ~2.8 %/s at 50 m, 0.28 %/s at 500 m, 0.14 %/s at 1000 m. The history window is therefore long,
# and a direction is only reported once the trend is statistically clear AND large enough.
DIR_WINDOW_S = 60.0     # seconds of size history kept per person
DIR_MIN_SPAN_S = 4.0    # need at least this much history before deciding (box heights jitter +-20 %)
DIR_HOLD_S = 1.0        # a new direction must be seen consistently this long before it is shown
DIR_MIN_SAMPLES = 15
DIR_ON_CHANGE = 0.08    # size change (first third -> last third of the history) needed to SET a direction
DIR_OFF_CHANGE = 0.04   # below this an existing direction is dropped (hysteresis, avoids flicker)
DIR_JUMP = 0.25         # a one-step size jump > ~28 % (zoom change, occlusion) restarts the history

# Left / right from the sideways movement of the box centre. A walker covers ~0.8 of their own
# height per second (1.4 m/s / 1.7 m) at ANY distance or zoom, so speeds are in body heights per
# second. Sideways movement is far easier to see than depth: at 500 m a walker crosses ~16 px/s at
# zoom x1 (vs ~0.06 px/s of size change when walking towards the camera).
LAT_WINDOW_S = 1.5      # seconds of position history used for the decision
LAT_MIN_SPAN_S = 0.8    # need at least this much history before deciding
LAT_MIN_SAMPLES = 8
LAT_ON_SPEED = 0.3      # body heights / s needed to SET left/right (a slow walk is ~0.5)
LAT_OFF_SPEED = 0.12    # below this an existing left/right is dropped (hysteresis)
LAT_HOLD_S = 0.3        # a new left/right must be seen consistently this long before it is shown
LAT_MAX_STEP = 0.6      # a one-frame jump > 0.6 body heights is a box glitch: that step is skipped
OVERLAY_FRACTION = 0.5  # boxes mostly on never-changing pixels (the scope's HUD) get no left/right
# A box that stays put ON SCREEN (centre within LAT_SCREEN_FIXED_PX over the window) is either
# the scope's HUD icon or a person standing still on a tripod view - neither is walking sideways.
# Hand-held, a real person's box moves 20-200 px per 1.5 s with the shake; the HUD rangefinder icon
# moved <= 2.5 px on every SKUA recording. If that happens while the scene itself slid by
# >= LAT_SCENE_MOVED_PX, the box is part of the overlay and never gets left/right again.
LAT_SCREEN_FIXED_PX = 3.0
LAT_SCENE_MOVED_PX = 10.0

# Camera motion (pan / hand shake) from optical flow of background corners between frames.
# Pixels that never change (the scope's HUD: crosshair, brackets, icons, text, black bar) are
# learned automatically and left out, otherwise they pull the estimate towards "not moving".
# Measured against a brute-force frame alignment on the SKUA recordings: median error 0.01-0.4 px.
CAM_FEATURES = 300
CAM_STATIC_VAR = 15.0   # running pixel variance below this = fixed overlay (std < ~4 grey levels)
CAM_RATE = 0.05         # running mean/variance update rate (~1 s memory at 25-30 fps)
CAM_STILL_PX = 0.3      # flow below this = a fixed overlay point (or the camera is really still)

# Distance from box height, for the Shibli SKUA LR (shibli.com spec: 640x480 sensor, 17 um pixels,
# 100 mm lens, FOV 6.2 x 4.6 deg). Focal length in pixels = 100 mm / 0.017 mm = 5880 px, so a
# 1.7 m person at distance d is 5880 * 1.7 / d pixels tall at zoom x1 (100 m ~ 100 px, 500 m ~ 20 px,
# 1000 m ~ 10 px). Digital zoom xZ makes everyone Z times taller, so heights are divided by Z.
# Accuracy ~ +-15 % (people differ in height; box jitter). Calibrate FOCAL_PX with one person at a
# measured distance if the numbers look off.
FOCAL_PX = 5880.0
PERSON_HEIGHT_M = 1.7

# The scope prints "Zoom X1" / "Zoom X2" / "Zoom X4" at the bottom of the 640x480 video. The digit is
# read by template matching (templates averaged from the recordings: 5786 X1, 137 X2 and 116 X4
# samples; X4 from recording 110546 frames 14075-14190).
ZOOM_DIGIT_BOX = (382, 457, 394, 472)  # x1, y1, x2, y2 on a 640x480 frame
ZOOM_FRAME_SIZE = (480, 640)
ZOOM_HOLD_FRAMES = 5                   # same new reading this many frames in a row before switching
_ZOOM_TEMPLATES_HEX = {
    1: "0a101909110c0e090c17150b0956b2600c100a1991a1260b39dbfdab0a130a7bfbf93b097ffbfa630f0e71fdfefd42"
       "08c7f28c190c4df2f6fdfd4206f7d4281705c2e85cfdfe4105fda3141100a96a09fdfe4104ef3b0d10072e190afdfe"
       "4004f74f0e0f100d0d0efcfe4004febd150d10100b0ffdfe3f04f7ea3f110f0e1110fcfd3f05a5fcc52f0f100d0efb"
       "fe3e056dfbfe870f100f11fbff3b0624a6ec8d0c110d14dce63108082b62330f0f09104e58200b",
    2: "355a472c25273e5040241b1875ce95323287c5d1b5531d17c6fbbb3f70daf9fcecb93f1cf3f3738cedebe1a7a9f6b0"
       "2ee7bc45c8f6e1741f39efe343d35f3683a87c2e0037efee43bc2d131c201912136eefda44650e09060b040f72effb"
       "742069060809050d48e2f9ef3f0cae140b070955dbf9f0761302d53a14123ac7f8f18c280a03d2b36065c9f2e4c4ac"
       "955913eff4a9bcf7fffbfbf9f1b438a1e098a4d0d9e1e0d9cb962b27532a2f484e4f4f453c3108",
    4: "0e201c141318220e1628221457bb7415111d0618a6b23312e1f5c02b181a0f95fbf5510dfefa7b1a1a130df3f7fa4e"
       "0cf29f2612221761fef8f84c0ff03a16250e67fcf6fbfa4c0eb81d18160cccf780f8f94713420a241f33f9f948f6f5"
       "551d58190c34e4fd7a26f9fc3d0fd33500a4f8d36e58f9fd8e1df94b10c4fcf8fafafef8f846ffe12bb0f5faf7f9fa"
       "f0f542fef5a7405a6a645df6fe8816aafab31c141d1432fafe4c0c2a6f46171c1a130f5666260e",
}


def device_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU"


class PersonTracker:
    def __init__(
        self,
        model: str = "yolov8s-thermal",
        thermal: bool = False,
        conf: float = 0.6,
        backend: str = "cpu",
        frame_rate: float = 30.0,
        lost_seconds: float = 2.0,
        min_ratio: float = 0.2,
        max_ratio: float = 0.8,
        min_seconds: float = 0.5,
        imgsz: int = 1280,
        min_height: float = 0.05,
        confirm: float = 0.88,
        small_confirm: float = 0.7,
        small_height: float = 0.12,
        zoom: Optional[int] = None,
        focal_px: float = FOCAL_PX,
        person_height: float = PERSON_HEIGHT_M,
        lateral: bool = True,
    ) -> None:
        # lateral=False skips the camera-motion / left-right estimate (saves ~10 ms per frame)
        self.camera = CameraMotion() if lateral else None
        self.lateral = LateralEstimator()
        # zoom=None: read "Zoom Xn" from the scope's on-screen text; a number fixes it
        self.zoom_reader = None if zoom else ZoomReader()
        self.zoom = zoom or 1
        self.focal_px, self.person_height = focal_px, person_height
        self.thermal, self.conf = thermal, conf
        # Model resolutions to run and merge. Higher finds small/distant people (640 missed a
        # 55-px-wide person entirely, 1280 scored it 0.91); 640 is better for large/close people.
        self.sizes = sorted({BASE_IMGSZ, imgsz})
        self.min_seconds = min_seconds  # minimum time in view to count as a unique person
        self.min_ratio, self.max_ratio = min_ratio, max_ratio
        self.min_height = min_height  # minimum box height as a fraction of frame height
        self._hits: Dict[int, int] = {}  # track id -> frames with score >= conf
        self.confirm = confirm  # peak score a track must reach once before it is shown/counted
        self._peak: Dict[int, float] = {}  # track id -> highest score so far
        self.small_confirm = small_confirm  # lenient peak for small/distant boxes
        self.small_height = small_height    # boxes shorter than this fraction of frame height are "small"
        self._confirmed: set = set()        # track ids that passed confirmation (stay confirmed)

        self.svc = InferenceService()
        self.svc._get_backend = lambda: backend  # bypass add-on settings
        print(f"Loading model {model} (first run may download/convert it)...")
        self.svc.load_model(model)
        print(f"Model ready (backend={self.svc.active_backend}, device={device_name()}, resolution={'+'.join(map(str, self.sizes))})")

        names = getattr(self.svc.model, "names", None) or {}
        self._single_class = len(names) == 1

        self.tracker = BYTETracker(IterableSimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=min(conf, CONFIRM_CONF),  # first matching pass + confirming new tracks
            track_low_thresh=KEEP_ALIVE_CONF,  # second pass: weak detections keep existing IDs
            new_track_thresh=conf,           # new IDs only from confident detections
            track_buffer=max(1, int(round(frame_rate * lost_seconds))),
            match_thresh=0.8,
            fuse_score=True,
        ))
        # id -> {"first": seconds, "last": seconds}
        self.people: Dict[int, Dict[str, float]] = {}
        self.direction = DirectionEstimator()

    # ------------------------------------------------------------------ tracking
    def update(self, frame: np.ndarray, t: float) -> List[Dict]:
        """Run detection + tracking on one frame. `t` is the frame time in seconds."""
        if self.zoom_reader:
            zoom = self.zoom_reader.update(frame)
            if zoom != self.zoom:
                self.lateral.reset()  # positions before/after a zoom step are not comparable
            self.zoom = zoom
        if self.camera:
            self.camera.update(frame)
        inp = self.svc.preprocess_thermal(frame) if self.thermal else self.svc.preprocess_color(frame)
        det = self._detect(inp, frame.shape[0])
        tracks = self.tracker.update(det, inp)

        # 1) only tracks confirmed by several confident frames; small boxes need a lower peak
        frame_h = frame.shape[0]
        candidates = []
        for x1, y1, x2, y2, tid, score, _cls, _idx in tracks:
            tid = int(tid)
            if score >= self.conf:
                self._hits[tid] = self._hits.get(tid, 0) + 1
            self._peak[tid] = max(self._peak.get(tid, 0.0), float(score))
            if tid not in self._confirmed and self._hits.get(tid, 0) >= MIN_HITS:
                small = (y2 - y1) < self.small_height * frame_h
                if self._peak[tid] >= (self.small_confirm if small else self.confirm):
                    self._confirmed.add(tid)
            if tid in self._confirmed:
                candidates.append((tid, [int(x1), int(y1), int(x2), int(y2)], float(score)))

        # 2) drop duplicate boxes on the same person; keep the longer-established track
        candidates.sort(key=lambda c: -self._hits[c[0]])
        shown = []
        for tid, box, score in candidates:
            if all(_overlap(box, b) < OVERLAP_DUPLICATE for _, b, _ in shown):
                shown.append((tid, box, score))

        out = []
        for tid, box, score in shown:
            rec = self.people.setdefault(tid, {"first": t, "last": t})
            rec["last"] = t
            # heights are divided by the zoom so a zoom change does not look like movement
            direction, change = self.direction.update(tid, t, (box[3] - box[1]) / self.zoom)
            if direction:
                rec["direction"] = direction  # last known direction, for the summary
            h = self.direction.recent_height(tid, t)
            distance = self.focal_px * self.person_height / h if h else None
            if distance:
                rec["distance"] = distance
            lateral, speed = None, 0.0
            if self.camera:
                lateral, speed = self.lateral.update(
                    tid, t, (box[0] + box[2]) / 2, box[3] - box[1], self.camera,
                    overlay=self.camera.static_fraction(box) > OVERLAY_FRACTION)
                if lateral:
                    rec["lateral"] = lateral
            out.append({"id": tid, "bbox": box, "confidence": score, "seconds": rec["last"] - rec["first"],
                        "direction": direction, "change": change, "distance_m": distance,
                        # speed in body heights/s; x person height = approx. m/s for full-body boxes
                        "lateral": lateral, "lateral_speed": speed,
                        "lateral_mps": abs(speed) * self.person_height if lateral else None})
        return out

    def _detect(self, inp: np.ndarray, frame_h: int) -> "_Dets":
        """Run the model at every resolution, filter to person-like boxes, merge duplicates."""
        xyxy, conf, cls = [], [], []
        for size in self.sizes:
            kwargs = {"conf": KEEP_ALIVE_CONF, "verbose": False, "imgsz": size}
            if self.svc._inference_device:
                kwargs["device"] = self.svc._inference_device
            b = self.svc.model(inp, **kwargs)[0].boxes.cpu().numpy()
            if len(b):
                xyxy.append(b.xyxy)
                conf.append(b.conf)
                cls.append(b.cls)
        if not xyxy:
            return _Dets(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        xyxy, conf, cls = np.concatenate(xyxy), np.concatenate(conf), np.concatenate(cls)

        w = xyxy[:, 2] - xyxy[:, 0]
        h = xyxy[:, 3] - xyxy[:, 1]
        ratio = np.divide(w, h, out=np.zeros_like(w), where=h > 0)
        is_person = np.ones(len(cls), bool) if self._single_class else (cls.astype(int) == InferenceService.PERSON_CLASS_ID)
        keep = (is_person & (h >= self.min_height * frame_h)
                & (ratio >= self.min_ratio) & (ratio <= self.max_ratio))
        xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
        if len(xyxy) > 1:  # merge the same person found at both resolutions (keep the higher score)
            idx = cv2.dnn.NMSBoxes(
                [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
                conf.tolist(), KEEP_ALIVE_CONF, MERGE_IOU)
            idx = np.array(idx).reshape(-1)
            xyxy, conf, cls = xyxy[idx], conf[idx], cls[idx]
        return _Dets(xyxy, conf, cls)

    @property
    def unique_count(self) -> int:
        """People tracked for at least min_seconds (ignores one-frame flickers)."""
        return len(self.summary())

    def summary(self) -> List[Dict]:
        return [
            {"id": tid, "first": r["first"], "last": r["last"], "seconds": r["last"] - r["first"]}
            for tid, r in sorted(self.people.items())
            if r["last"] - r["first"] >= self.min_seconds
        ]

    def print_summary(self) -> None:
        ignored = len(self.people) - self.unique_count
        print(f"\nUnique people seen: {self.unique_count}"
              + (f"  ({ignored} brief detection(s) under {self.min_seconds}s ignored)" if ignored else ""))
        for p in self.summary():
            rec = self.people[p["id"]]
            moves = [DIR_TEXT[rec["direction"]].lower()] if rec.get("direction") else []
            moves += [rec["lateral"]] if rec.get("lateral") else []
            print(f"  person #{p['id']}: in view {p['seconds']:.1f}s "
                  f"(from {_fmt(p['first'])} to {_fmt(p['last'])})"
                  + (f", last distance {fmt_distance(rec['distance'])}" if rec.get("distance") else "")
                  + (f", last seen moving {' and '.join(moves)}" if moves else ""))


def _znorm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) - float(a.mean())
    s = float(a.std())
    return a / s if s > 1e-3 else a


class ZoomReader:
    """Reads the scope's digital zoom (X1 / X2 / X4) from the on-screen "Zoom Xn" text.
    Unreadable frames (bright background, menu open) keep the last value; a new value must be read
    ZOOM_HOLD_FRAMES times in a row before it is used."""

    def __init__(self, start: int = 1) -> None:
        h = ZOOM_DIGIT_BOX[3] - ZOOM_DIGIT_BOX[1]
        w = ZOOM_DIGIT_BOX[2] - ZOOM_DIGIT_BOX[0]
        self._tpl = {z: _znorm(np.frombuffer(bytes.fromhex(s), np.uint8).reshape(h, w))
                     for z, s in _ZOOM_TEMPLATES_HEX.items()}
        self.zoom = start
        self._cand, self._count = None, 0

    def read(self, frame: np.ndarray) -> Optional[int]:
        if frame.shape[:2] != ZOOM_FRAME_SIZE:
            return None  # templates are for the scope's 640x480 output
        x1, y1, x2, y2 = ZOOM_DIGIT_BOX
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        best = {}
        for dy in (-1, 0, 1):  # tolerate a 1 px shift
            for dx in (-1, 0, 1):
                c = _znorm(gray[y1 + dy:y2 + dy, x1 + dx:x2 + dx])
                for z, t in self._tpl.items():
                    best[z] = max(best.get(z, -1.0), float((c * t).mean()))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        (z, s), (_, s2) = ranked[0], ranked[1]
        return z if s >= 0.6 and s - s2 >= 0.15 else None

    def update(self, frame: np.ndarray) -> int:
        z = self.read(frame)
        if z is None or z == self.zoom:
            self._cand, self._count = None, 0
        elif z == self._cand:
            self._count += 1
            if self._count >= ZOOM_HOLD_FRAMES:
                self.zoom, self._cand, self._count = z, None, 0
        else:
            self._cand, self._count = z, 1
        return self.zoom


class CameraMotion:
    """
    How far the whole scene moved in the image (camera pan / hand shake), frame by frame.

    Corners are tracked between consecutive frames with Lucas-Kanade optical flow and the dominant
    motion is taken. Pixels that never change are the scope's fixed overlay (crosshair, brackets,
    icons, text): they are learned automatically from a running per-pixel variance and left out.
    If what remains still splits into a "not moving" group (left-over overlay) and a coherent moving
    group, the moving group is the camera. Frames where the motion cannot be measured (blur, no
    texture) are counted in `breaks` instead of guessing, so the left/right estimate skips them.

    `x`, `y` = accumulated scene shift in pixels (scene moving left in the image = x decreasing).
    """

    def __init__(self) -> None:
        self.x = self.y = 0.0
        self.breaks = 0          # frames whose motion could not be measured
        self.static = None       # uint8 mask, 1 = fixed overlay pixel
        self._prev = None
        self._prev_static = None
        self._mean = None
        self._var = None

    def update(self, frame: np.ndarray) -> bool:
        """Returns True if this frame's camera motion was measured."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gf = g.astype(np.float32)
        if self._mean is None or self._mean.shape != gf.shape:
            self._mean, self._var, self._prev = gf.copy(), np.full_like(gf, 100.0), None
        d = gf - self._mean
        self._mean += CAM_RATE * d
        self._var += CAM_RATE * (d * d - self._var)
        self.static = cv2.dilate((self._var < CAM_STATIC_VAR).astype(np.uint8), np.ones((9, 9), np.uint8))

        ok = True
        if self._prev is not None:
            shift = self._measure(self._prev, g, self._prev_static)
            if shift is None:
                ok = False
                self.breaks += 1
            else:
                self.x += shift[0]
                self.y += shift[1]
        self._prev, self._prev_static = g.copy(), self.static
        return ok

    @staticmethod
    def _measure(prev: np.ndarray, cur: np.ndarray, static: np.ndarray):
        p = cv2.goodFeaturesToTrack(prev, CAM_FEATURES, 0.01, 8, mask=(1 - static).astype(np.uint8))
        if p is None or len(p) < 15:
            # Almost everything looks "fixed": the camera is still (tripod), so overlay and scene
            # agree. Measure on all corners; a still scene then correctly gives ~0.
            p = cv2.goodFeaturesToTrack(prev, CAM_FEATURES, 0.01, 8)
            if p is None or len(p) < 15:
                return None
        q, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p, None, winSize=(21, 21), maxLevel=3)
        flow = (q - p)[st[:, 0] == 1][:, 0]
        n = len(flow)
        if n < 15:
            return None
        cand = flow
        still = np.linalg.norm(flow, axis=1) < CAM_STILL_PX
        moving = flow[~still]
        if still.mean() < 0.97 and len(moving) >= 0.3 * n:  # overlay left-overs vs a moving scene
            m = np.median(moving, 0)
            if np.linalg.norm(m) >= 1.0 and (np.linalg.norm(moving - m, axis=1) < 1.5).sum() >= 0.3 * n:
                cand = moving
        m = np.median(cand, 0)
        inl = np.linalg.norm(cand - m, axis=1) < 1.5
        if inl.sum() < 0.3 * n:
            return None  # no dominant motion: blur, no texture, or several things moving
        return float(cand[inl, 0].mean()), float(cand[inl, 1].mean())

    def static_fraction(self, box) -> float:
        """Share of the box on never-changing pixels (1.0 = the box is part of the fixed overlay)."""
        if self.static is None:
            return 0.0
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        roi = self.static[y1:y2, x1:x2]
        return float(roi.mean()) if roi.size else 0.0


class LateralEstimator:
    """
    Per-person left / right from the box centre's sideways movement with the camera motion removed.

    Each step (from the last frame the person was seen) adds
        (box centre movement - scene movement) / box height
    to the person's position, in body heights. A person standing still moves exactly with the scene
    when the camera pans, so the result is ~0; a walker whom the operator follows by panning stays
    centred while the scene slides past, so the result is their real movement. Steps across a frame
    whose camera motion could not be measured are skipped (missed rather than wrong).
    The last LAT_WINDOW_S seconds are split into three time slices; left/right is reported when the
    slice medians move consistently one way at >= LAT_ON_SPEED body heights/s for LAT_HOLD_S.
    """

    def __init__(self) -> None:
        self._tr: Dict[int, Dict] = {}

    def reset(self) -> None:
        self._tr.clear()

    def update(self, tid: int, t: float, cx: float, h: float, cam: "CameraMotion", overlay: bool = False):
        if h <= 0:
            return None, 0.0
        tr = self._tr.get(tid)
        if tr is None:
            tr = self._tr[tid] = {"hist": [], "h": [], "pos": 0.0, "state": None, "pending": None}
        elif cam.breaks == tr["breaks"]:
            # scale by the median height: single-frame box-size jitter (+-20 %) does not matter
            step = ((cx - tr["cx"]) - (cam.x - tr["cam_x"])) / float(np.median(tr["h"]))
            # a single implausible jump (box glitch) is skipped, not added; the jump back is then
            # skipped too, so a glitch cancels out instead of restarting the whole history
            if abs(step) <= LAT_MAX_STEP:
                tr["pos"] += step
        tr.update(cx=cx, cam_x=cam.x, breaks=cam.breaks)
        tr["h"] = (tr["h"] + [h])[-15:]
        hist = tr["hist"]
        hist.append((t, tr["pos"], cx, cam.x))
        while hist and t - hist[0][0] > LAT_WINDOW_S:
            hist.pop(0)

        state = tr["state"]
        span = hist[-1][0] - hist[0][0]
        if span >= LAT_MIN_SPAN_S and not tr.get("overlay"):
            screen = [p[2] for p in hist]
            if max(screen) - min(screen) <= LAT_SCREEN_FIXED_PX:
                scene = [p[3] for p in hist]
                if max(scene) - min(scene) >= LAT_SCENE_MOVED_PX:
                    tr["overlay"] = True  # fixed on screen while the world slid past: HUD, for good
                overlay = True
        if overlay or tr.get("overlay"):
            tr.update(state=None, pending=None)
            return None, 0.0
        if len(hist) < LAT_MIN_SAMPLES or span < LAT_MIN_SPAN_S:
            return state, 0.0
        ts = np.array([p[0] for p in hist])
        xs = np.array([p[1] for p in hist])
        edges = ts[0] + span * np.array([1 / 3, 2 / 3])
        parts = [ts <= edges[0], (ts > edges[0]) & (ts <= edges[1]), ts > edges[1]]
        if min(int(p.sum()) for p in parts) < 2:
            return state, 0.0
        m1, m2, m3 = (float(np.median(xs[p])) for p in parts)
        t1, t3 = float(np.median(ts[parts[0]])), float(np.median(ts[parts[2]]))
        speed = (m3 - m1) / max(t3 - t1, 1e-3)  # body heights / s, + = right
        new = "right" if m1 < m2 < m3 else "left" if m1 > m2 > m3 else None

        if new and new != state and abs(speed) >= LAT_ON_SPEED:
            cand, since = tr["pending"] or (None, t)
            if cand != new:
                tr["pending"] = (new, t)
            elif t - since >= LAT_HOLD_S:
                state, tr["pending"] = new, None
        else:
            tr["pending"] = None
            opposite = speed < 0 if state == "right" else speed > 0
            if state and (abs(speed) < LAT_OFF_SPEED or opposite):
                state = None
        tr["state"] = state
        return state, speed


class DirectionEstimator:
    """
    Per-person direction from how the box height changes over time.

    For each track id it keeps (time, log height) samples for up to DIR_WINDOW_S seconds, splits
    them into three equal time slices and takes the MEDIAN height of each (medians ignore the
    1-3 px frame-to-frame box jitter and brief partial occlusions). A direction is reported only when
      - the three medians step consistently in one direction (growing = approaching), and
      - the first-to-last change is at least DIR_ON_CHANGE (8 %).
    It is dropped again when the change falls under DIR_OFF_CHANGE (4 %) or stops being consistent.
    Close people get a direction within ~2 s; distant people need tens of seconds (at 500 m a
    walking person's size changes only ~0.3 %/s), and until then the result is None (unknown).
    A sudden jump in size (zoom change, person partly hidden) restarts that person's history.
    """

    def __init__(self) -> None:
        self._hist: Dict[int, List] = {}       # id -> [(t, log h), ...]
        self._state: Dict[int, Optional[str]] = {}
        self._pending: Dict[int, tuple] = {}   # id -> (candidate direction, time first seen)

    def update(self, tid: int, t: float, height: float):
        if height <= 0:
            return self._state.get(tid), 0.0
        lh = float(np.log(height))
        hist = self._hist.setdefault(tid, [])
        if hist and abs(lh - hist[-1][1]) > DIR_JUMP:
            hist.clear()  # zoom step or occlusion: old sizes are no longer comparable
            self._state[tid] = None
            self._pending.pop(tid, None)
        hist.append((t, lh))
        while hist and t - hist[0][0] > DIR_WINDOW_S:
            hist.pop(0)

        state = self._state.get(tid)
        span = hist[-1][0] - hist[0][0]
        if len(hist) < DIR_MIN_SAMPLES or span < DIR_MIN_SPAN_S:
            return state, 0.0
        ts = np.array([h[0] for h in hist])
        ys = np.array([h[1] for h in hist])
        edges = ts[0] + span * np.array([1 / 3, 2 / 3])
        parts = [ys[ts <= edges[0]], ys[(ts > edges[0]) & (ts <= edges[1])], ys[ts > edges[1]]]
        if min(len(p) for p in parts) < 3:
            return state, 0.0
        m1, m2, m3 = (float(np.median(p)) for p in parts)
        change = float(np.expm1(m3 - m1))  # e.g. +0.12 = box 12 % taller now than at the start
        # middle slice may tie with an end (box heights are whole pixels)
        growing, shrinking = m1 <= m2 <= m3 and m1 < m3, m1 >= m2 >= m3 and m1 > m3
        new = "approaching" if growing else "away" if shrinking else None

        if new and new != state and abs(change) >= DIR_ON_CHANGE:
            cand, since = self._pending.get(tid, (None, t))
            if cand != new:
                self._pending[tid] = (new, t)  # start the hold timer
            elif t - since >= DIR_HOLD_S:
                state = new  # set, or clearly reversed, after holding for DIR_HOLD_S
                self._pending.pop(tid, None)
        else:
            self._pending.pop(tid, None)
            opposite = (change < 0) if state == "approaching" else (change > 0)
            if state and (abs(change) < DIR_OFF_CHANGE or opposite):
                state = None  # trend no longer clear (one jittery slice alone does not reset it)
        self._state[tid] = state
        return state, change

    def recent_height(self, tid: int, t: float, seconds: float = 1.0) -> Optional[float]:
        """Median height over the last `seconds` (smooths the +-20 % frame-to-frame box jitter)."""
        hist = self._hist.get(tid)
        if not hist:
            return None
        recent = [lh for ts, lh in hist if t - ts <= seconds]
        return float(np.exp(np.median(recent))) if recent else None


class _Dets:
    """Minimal detections container in the shape ByteTrack expects (conf, cls, xywh, mask indexing)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)
        wh = self.xyxy[:, 2:4] - self.xyxy[:, 0:2]
        self.xywh = np.concatenate([self.xyxy[:, 0:2] + wh / 2, wh], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_Dets":
        return _Dets(self.xyxy[mask], self.conf[mask], self.cls[mask])


def _overlap(a: List[int], b: List[int]) -> float:
    """Intersection area divided by the smaller box's area."""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / smaller if smaller > 0 else 0.0


# ---------------------------------------------------------------------- drawing
def id_color(tid: int):
    r, g, b = colorsys.hsv_to_rgb((tid * 0.61803) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


DIR_COLORS = {"approaching": (0, 0, 255), "away": (255, 160, 0)}  # BGR: red / blue
DIR_TEXT = {"approaching": "TOWARDS", "away": "AWAY"}
LAT_TEXT = {"left": "LEFT", "right": "RIGHT"}


def fmt_distance(m: Optional[float]) -> str:
    """'~85 m', '~430 m', '~1.2 km' (rounded: the estimate is only good to ~15 %)."""
    if not m:
        return ""
    if m < 100:
        return f"~{int(round(m / 5) * 5)} m"
    if m < 1000:
        return f"~{int(round(m / 10) * 10)} m"
    return f"~{m / 1000:.1f} km"


def draw_plain(img: np.ndarray, tracks: List[Dict], color=(0, 255, 0), direction: bool = False,
               distance: bool = False, lateral: bool = False) -> None:
    """Only a box around each detected person: no IDs, times, scores or counters.
    With direction=True the box colour shows movement: red = towards the camera,
    blue = away, green = unknown / not moving in depth. With lateral=True a small arrow beside
    the box points left or right when the person walks sideways. With distance=True the estimated
    distance is written under the box."""
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        c = DIR_COLORS.get(tr.get("direction"), color) if direction else color
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        if lateral and tr.get("lateral"):
            _lateral_marker(img, tr["bbox"], tr["lateral"], c)
        if distance and tr.get("distance_m"):
            cv2.putText(img, fmt_distance(tr["distance_m"]), (x1, min(img.shape[0] - 4, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)


def _direction_marker(img: np.ndarray, box, direction: str, color) -> None:
    """Small arrow under the box: pointing down = towards the camera, up = away."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    if direction == "approaching":
        cv2.arrowedLine(img, (cx, y2 + 3), (cx, y2 + 17), color, 2, tipLength=0.45)
    else:
        cv2.arrowedLine(img, (cx, y2 + 17), (cx, y2 + 3), color, 2, tipLength=0.45)


def _lateral_marker(img: np.ndarray, box, lateral: str, color) -> None:
    """Small arrow beside the box, on the side the person is walking towards."""
    x1, y1, x2, y2 = box
    cy = (y1 + y2) // 2
    if lateral == "right":
        cv2.arrowedLine(img, (x2 + 3, cy), (x2 + 19, cy), color, 2, tipLength=0.45)
    else:
        cv2.arrowedLine(img, (x1 - 3, cy), (x1 - 19, cy), color, 2, tipLength=0.45)


def draw_tracks(img: np.ndarray, tracks: List[Dict], unique_count: Optional[int] = None, y: int = 50) -> None:
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        color = id_color(tr["id"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{tr['id']}  {_fmt(tr['seconds'])}  {tr['confidence']:.2f}"
        if tr.get("distance_m"):
            label += f"  {fmt_distance(tr['distance_m'])}"
        d = tr.get("direction")
        if d:
            label += f"  {DIR_TEXT[d]} {tr['change'] * 100:+.0f}%"
            _direction_marker(img, tr["bbox"], d, DIR_COLORS[d])
        lat = tr.get("lateral")
        if lat:
            label += f"  {LAT_TEXT[lat]}"
            if tr.get("lateral_mps"):
                label += f" ~{tr['lateral_mps']:.1f}m/s"
            _lateral_marker(img, tr["bbox"], lat, color)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(img, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    if unique_count is not None:
        cv2.putText(img, f"In view: {len(tracks)}   Unique people: {unique_count}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
