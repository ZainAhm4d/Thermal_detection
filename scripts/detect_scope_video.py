"""Person detection for handheld thermal scope footage.

Built for long-range thermal monocular/scope video where people are only a few
pixels tall and a synthetic HUD is burned into every frame.

Differences from process_video.py:
  * HUD regions are masked before inference, so the rangefinder's drawn human
    silhouette cannot be detected as a person.
  * Tiled (sliced) inference: the frame is split into overlapping tiles that are
    each upscaled to the model resolution, so a 7x33 px person becomes ~30x130 px
    at the model input. This is what makes distant people detectable.
  * Plain output: boxes only. No track IDs, no unique-person counter, no timers.

Usage:
    python scripts/detect_scope_video.py input.mp4 -o out.mp4
    python scripts/detect_scope_video.py input.mp4 -o seg.mp4 --start 3200 --end 3400
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "final_model" / "thermal_person_best.pt"

# HUD regions to blank out, as fractions of (w, h) so they scale with resolution.
# Measured from 640x480 scope footage: rangefinder block + menu bar + battery + REC.
HUD_BOXES_REL = [
    (0.000, 0.620, 0.320, 0.890),  # bottom-left: tank icon, range scale, human icon
    (0.000, 0.875, 1.000, 1.000),  # bottom menu bar (Menu / NUC / Zoom / W-Hot)
    (0.860, 0.700, 1.000, 0.915),  # battery indicator, right side
    (0.590, 0.780, 0.800, 0.845),  # "REC 00:00" text
]


def hud_boxes(w: int, h: int):
    return [
        (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
        for x1, y1, x2, y2 in HUD_BOXES_REL
    ]


def mask_hud(frame: np.ndarray, boxes) -> np.ndarray:
    """Blank HUD areas with the frame's median grey so no edges are introduced."""
    out = frame.copy()
    fill = int(np.median(frame))
    for x1, y1, x2, y2 in boxes:
        out[y1:y2, x1:x2] = fill
    return out


def tile_origins(w: int, h: int, cols: int, rows: int, overlap: float):
    """Top-left corners and size of overlapping tiles covering the frame."""
    tw = int(w / (cols - (cols - 1) * overlap))
    th = int(h / (rows - (rows - 1) * overlap))
    xs = [int(c * tw * (1 - overlap)) for c in range(cols)]
    ys = [int(r * th * (1 - overlap)) for r in range(rows)]
    xs = [min(x, w - tw) for x in xs]
    ys = [min(y, h - th) for y in ys]
    return [(x, y, tw, th) for y in ys for x in xs]


def nms(boxes, scores, iou_thresh: float):
    """Plain greedy NMS. boxes: Nx4 xyxy."""
    if not len(boxes):
        return []
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    area = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = s.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[iou <= iou_thresh]
    return keep


def detect_frame(model, frame, args, boxes_hud):
    """Full-frame pass + tiled passes, merged with NMS. Returns [(xyxy, score)]."""
    h, w = frame.shape[:2]
    clean = mask_hud(frame, boxes_hud)

    crops = [(clean, 0, 0, 1.0, 1.0)]
    if args.tiles > 1:
        for (tx, ty, tw, th) in tile_origins(w, h, args.tiles, args.tiles, args.overlap):
            crops.append((clean[ty:ty + th, tx:tx + tw], tx, ty, 1.0, 1.0))

    all_boxes, all_scores = [], []
    batch = [c[0] for c in crops]
    results = model.predict(batch, imgsz=args.imgsz, conf=args.conf,
                            iou=0.5, verbose=False, device=args.device)

    for (crop, ox, oy, _, _), res in zip(crops, results):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        for (bx1, by1, bx2, by2), sc in zip(xyxy, conf):
            all_boxes.append([bx1 + ox, by1 + oy, bx2 + ox, by2 + oy])
            all_scores.append(float(sc))

    keep = nms(all_boxes, all_scores, args.nms_iou)

    out = []
    for i in keep:
        bx1, by1, bx2, by2 = all_boxes[i]
        bw, bh = bx2 - bx1, by2 - by1
        if bh <= 0 or bw <= 0:
            continue
        # Geometry gates: people are taller than wide, and not microscopic.
        ratio = bw / bh
        if not (args.min_ratio <= ratio <= args.max_ratio):
            continue
        if bh < args.min_height / 100.0 * h:
            continue
        # Drop anything whose centre sits inside a HUD region.
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        if any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in boxes_hud):
            continue
        out.append(([int(bx1), int(by1), int(bx2), int(by2)], all_scores[i]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tiles", type=int, default=3,
                    help="NxN tile grid; 1 disables tiling")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.55)
    ap.add_argument("--min-height", type=float, default=3.0,
                    help="ignore boxes shorter than this %% of frame height")
    ap.add_argument("--min-ratio", type=float, default=0.12)
    ap.add_argument("--max-ratio", type=float, default=1.30)
    ap.add_argument("--persist", type=int, default=3,
                    help="keep a box visible for N extra frames to reduce flicker")
    ap.add_argument("--device", default="0")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = to end")
    ap.add_argument("--stride", type=int, default=1,
                    help="run detection every Nth frame, reuse boxes between")
    ap.add_argument("--show-conf", action="store_true",
                    help="draw the confidence value above each box")
    ap.add_argument("--debug-hud", action="store_true",
                    help="outline the masked HUD regions (for tuning only)")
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
    n_inf = 1 + (args.tiles ** 2 if args.tiles > 1 else 0)
    print(f"model={Path(args.model).name}  {w}x{h}@{fps:.0f}fps  "
          f"frames {args.start}-{end}  tiles={args.tiles}x{args.tiles} "
          f"({n_inf} passes/frame)  imgsz={args.imgsz}  conf={args.conf}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    idx = args.start
    frames_with_person = 0
    detections_total = 0
    recent = []          # [(box, score, age)] for flicker persistence
    cached = []
    t0 = time.time()

    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break

        if (idx - args.start) % args.stride == 0:
            cached = detect_frame(model, frame, args, boxes_hud)
            recent = [(b, s, 0) for b, s in cached]
        else:
            recent = [(b, s, a + 1) for b, s, a in recent if a < args.persist]

        drawn = [(b, s) for b, s, _ in recent]
        if drawn:
            frames_with_person += 1
            detections_total += len(cached)

        out = frame
        if args.debug_hud:
            out = frame.copy()
            for x1, y1, x2, y2 in boxes_hud:
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 1)

        for (bx1, by1, bx2, by2), sc in drawn:
            cv2.rectangle(out, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            if args.show_conf:
                cv2.putText(out, f"{sc:.2f}", (bx1, max(12, by1 - 4)),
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
          f"({100*frames_with_person/span:.1f}%). "
          f"{detections_total} detections total.")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
