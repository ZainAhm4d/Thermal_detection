"""Person detection + tracking for handheld thermal scope footage.

Designed for long-range thermal monocular/scope video with a synthetic HUD
burned into every frame.

Pipeline:
  1. HUD regions are blanked before inference, so the rangefinder's drawn human
     silhouette and the menu/battery/REC text cannot be detected as people.
  2. Detection + ByteTrack tracking (via Ultralytics `track`), so a person who
     dips below the confidence threshold for a few frames stays boxed instead of
     flickering out.
  3. Gap filling: a track's last known box is held for `--persist` frames after
     it is lost, so brief misses do not leave a visible person unboxed.
  4. Plain output: red boxes only. No track IDs, no unique-person counter,
     no timers, no confidence text unless --show-conf is passed.

Model note: `data/models/yolov8s-thermal-base.pt` (the stock HuggingFace thermal
model) substantially outperforms the LLVIP fine-tune on this footage — the
fine-tune overfit to LLVIP's close-range urban pedestrians. Verified on frames
13400/13500/16800/16200/11400: base found 23-40 detections at up to 0.95
confidence where the fine-tune found 1-5. Hence the default below.

Usage:
    python scripts/detect_scope_video.py input.mp4 -o out.mp4
    python scripts/detect_scope_video.py input.mp4 -o seg.mp4 --start 13300 --end 13600
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "data" / "models" / "yolov8s-thermal-base.pt"

# HUD regions to blank, as fractions of (w, h) so they scale with resolution.
# Measured from 640x480 scope footage.
HUD_BOXES_REL = [
    (0.000, 0.620, 0.300, 0.880),  # bottom-left: tank icon, range scale, human icon
    (0.000, 0.845, 1.000, 1.000),  # bottom bar: transport arrows + Menu/NUC/Zoom/W-Hot
    (0.870, 0.710, 1.000, 0.910),  # battery indicator, right edge
    (0.590, 0.780, 0.800, 0.845),  # "REC 00:00" text
    (0.000, 0.420, 0.075, 0.540),  # left "=" elevation bracket
    (0.925, 0.420, 1.000, 0.540),  # right "=" elevation bracket
]


def hud_boxes(w: int, h: int):
    return [
        (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
        for x1, y1, x2, y2 in HUD_BOXES_REL
    ]


def mask_hud(frame: np.ndarray, boxes) -> np.ndarray:
    """Blank HUD areas with the frame's median grey so no hard edges appear."""
    out = frame.copy()
    fill = int(np.median(frame))
    for x1, y1, x2, y2 in boxes:
        out[y1:y2, x1:x2] = fill
    return out


def in_hud(box, boxes_hud) -> bool:
    """True if the box centre sits inside any HUD region."""
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in boxes_hud)


def dedupe(items, iou_thresh: float):
    """Greedy NMS over (box, score) pairs so one subject yields one box."""
    if not items:
        return []
    items = sorted(items, key=lambda t: -t[1])
    kept = []
    for box, sc in items:
        clash = False
        for kbox, _ in kept:
            ix1, iy1 = max(box[0], kbox[0]), max(box[1], kbox[1])
            ix2, iy2 = min(box[2], kbox[2]), min(box[3], kbox[3])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            a = (box[2] - box[0]) * (box[3] - box[1])
            b = (kbox[2] - kbox[0]) * (kbox[3] - kbox[1])
            union = a + b - inter
            # Also treat "box almost entirely inside another" as a duplicate.
            if union > 0 and (inter / union >= iou_thresh or inter / max(min(a, b), 1) >= 0.75):
                clash = True
                break
        if not clash:
            kept.append((box, sc))
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.25,
                    help="detection threshold; tracking recovers weak frames")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--min-height", type=float, default=2.0,
                    help="ignore boxes shorter than this %% of frame height")
    ap.add_argument("--min-ratio", type=float, default=0.10)
    ap.add_argument("--max-ratio", type=float, default=1.60)
    ap.add_argument("--persist", type=int, default=5,
                    help="hold a lost track's last box for N frames")
    ap.add_argument("--device", default="0")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = to end")
    ap.add_argument("--dedupe-iou", type=float, default=0.55,
                    help="merge held boxes overlapping more than this")
    ap.add_argument("--thickness", type=int, default=2)
    ap.add_argument("--show-conf", action="store_true")
    ap.add_argument("--debug-hud", action="store_true")
    ap.add_argument("--no-track", action="store_true",
                    help="plain per-frame detection, no tracking")
    args = ap.parse_args()

    from ultralytics import YOLO

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = args.end or total

    boxes_hud = hud_boxes(w, h)
    model = YOLO(args.model)
    print(f"model={Path(args.model).name}  {w}x{h}@{fps:.0f}fps  "
          f"frames {args.start}-{end}  imgsz={args.imgsz}  conf={args.conf}  "
          f"track={'off' if args.no_track else 'bytetrack'}  persist={args.persist}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    idx = args.start
    frames_with_person = 0
    det_total = 0
    held = {}   # track id -> [box, score, age]; -1 keyed entries for untracked
    t0 = time.time()

    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break

        clean = mask_hud(frame, boxes_hud)

        if args.no_track:
            res = model.predict(clean, imgsz=args.imgsz, conf=args.conf,
                                iou=args.iou, verbose=False, device=args.device)[0]
            ids = None
        else:
            res = model.track(clean, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, verbose=False, device=args.device,
                              tracker="bytetrack.yaml", persist=True)[0]
            ids = (res.boxes.id.int().cpu().tolist()
                   if res.boxes is not None and res.boxes.id is not None else None)

        current = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for i, (b, sc) in enumerate(zip(xyxy, confs)):
                box = [int(b[0]), int(b[1]), int(b[2]), int(b[3])]
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw <= 0 or bh <= 0:
                    continue
                if not (args.min_ratio <= bw / bh <= args.max_ratio):
                    continue
                if bh < args.min_height / 100.0 * h:
                    continue
                if in_hud(box, boxes_hud):
                    continue
                tid = ids[i] if ids and i < len(ids) else -(i + 1)
                current.append((tid, box, float(sc)))

        # Refresh held boxes with this frame's hits, age out the rest.
        for tid, box, sc in current:
            held[tid] = [box, sc, 0]
        for tid in list(held):
            if tid not in [t for t, _, _ in current]:
                held[tid][2] += 1
                if held[tid][2] > args.persist or tid < 0:
                    del held[tid]

        draw = dedupe([(v[0], v[1]) for v in held.values()], args.dedupe_iou)
        if draw:
            frames_with_person += 1
        det_total += len(current)

        out = frame
        if args.debug_hud:
            out = frame.copy()
            for x1, y1, x2, y2 in boxes_hud:
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 1)

        for box, sc in draw:
            cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]),
                          (0, 0, 255), args.thickness)
            if args.show_conf:
                cv2.putText(out, f"{sc:.2f}", (box[0], max(12, box[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                            cv2.LINE_AA)

        vw.write(out)
        idx += 1
        if (idx - args.start) % 250 == 0:
            el = time.time() - t0
            done = idx - args.start
            print(f"  {done}/{end - args.start} frames "
                  f"({done / max(el, 1e-6):.1f} fps)", flush=True)

    cap.release()
    vw.release()
    el = time.time() - t0
    span = max(end - args.start, 1)
    print(f"\nDone: {span} frames in {el/60:.1f} min. "
          f"Person visible in {frames_with_person} frames "
          f"({100*frames_with_person/span:.1f}%). {det_total} detections.")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
