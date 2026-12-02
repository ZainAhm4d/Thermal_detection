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
  - Boxes shorter than min_height (default 5% of the frame height, ~24 px on 480p) are ignored.
  - Boxes wider than 0.8 x their height are ignored (max_ratio). Upright people measure ~0.3-0.5;
    a dog seen side-on measured ~1.0 on recording 181840 and was boxed with the old 1.2 limit.
  - If two boxes mostly overlap, only the longer-established one is shown (no double boxes).
  - A lost person keeps their ID for ~2 seconds; after that, a reappearance gets a new ID.
  - Only people tracked for at least 0.5 s count as "unique people" (filters one-frame flickers).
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
    ) -> None:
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

    # ------------------------------------------------------------------ tracking
    def update(self, frame: np.ndarray, t: float) -> List[Dict]:
        """Run detection + tracking on one frame. `t` is the frame time in seconds."""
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
            out.append({"id": tid, "bbox": box, "confidence": score, "seconds": rec["last"] - rec["first"]})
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
            print(f"  person #{p['id']}: in view {p['seconds']:.1f}s "
                  f"(from {_fmt(p['first'])} to {_fmt(p['last'])})")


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


def draw_plain(img: np.ndarray, tracks: List[Dict], color=(0, 255, 0)) -> None:
    """Only a box around each detected person: no IDs, times, scores or counters."""
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)


def draw_tracks(img: np.ndarray, tracks: List[Dict], unique_count: Optional[int] = None, y: int = 50) -> None:
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        color = id_color(tr["id"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{tr['id']}  {_fmt(tr['seconds'])}  {tr['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(img, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    if unique_count is not None:
        cv2.putText(img, f"In view: {len(tracks)}   Unique people: {unique_count}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
