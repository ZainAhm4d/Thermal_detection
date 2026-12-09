"""Debug view of the camera-motion-aware pipeline, as a 6-panel video.

    +-------------------+-------------------+-------------------+
    | current frame     | previous frame,   | |current - aligned|
    |                   | aligned to current| (what remains)    |
    +-------------------+-------------------+-------------------+
    | motion mask       | result: motion    | camera state,     |
    | (independent      | regions (cyan) +  | motion estimate,  |
    |  movement only)   | YOLO tracks       | counts            |
    +-------------------+-------------------+-------------------+

Use it to check by eye that camera movement is removed (panel 3 goes dark
during a pan) while real movement survives (panel 4 lights up on walkers).

    python scripts/debug_motion.py VIDEO -o debug.mp4 [--start N] [--end N] [--no-yolo]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from app.services.camera_motion_compensation import (  # noqa: E402
    SKUA_LR_OVERLAY, CameraMotionCompensator, CompensationConfig, align_previous,
)
from app.services.intrusion_motion_detector import (  # noqa: E402
    IndependentMotionDetector, MotionDetectorConfig,
)
from app.services.tracking import (  # noqa: E402
    TrackerConfig, TrackingService, TrackState, hot_blob_shape, upright_heat_ratio,
)

TW, TH = 426, 320          # tile size
STATE_COLOUR = {
    TrackState.HUMAN: (0, 0, 255),
    TrackState.UNCONFIRMED: (0, 180, 255),
    TrackState.ANIMAL: (160, 160, 160),
    TrackState.STATIC: (110, 110, 110),
    TrackState.MOTION: (200, 200, 200),
}


def tile(img, title):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    t = cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (TW, 18), (0, 0, 0), -1)
    cv2.putText(t, title, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                cv2.LINE_AA)
    return t


def info_tile(lines):
    t = np.zeros((TH, TW, 3), np.uint8)
    cv2.putText(t, "camera / pipeline state", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    for i, (text, colour) in enumerate(lines):
        cv2.putText(t, text, (8, 42 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1,
                    cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = to end")
    ap.add_argument("--model", default=str(REPO / "yolov8s-thermal.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-yolo", action="store_true", help="motion stages only")
    ap.add_argument("--no-overlay-mask", action="store_true",
                    help="do not mask the SKUA-LR burned-in overlay")
    args = ap.parse_args()

    overlay = () if args.no_overlay_mask else SKUA_LR_OVERLAY
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = args.end or total
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    model = None
    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO(args.model)
    comp = CameraMotionCompensator(CompensationConfig(ignore_regions=overlay))
    det = IndependentMotionDetector(MotionDetectorConfig(ignore_regions=overlay))
    svc = TrackingService(TrackerConfig())
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (TW * 3, TH * 2))

    prev = None
    idx = args.start
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ts = idx / fps
        m = comp.update(gray, ts)
        res = det.update(gray, m, keep_mask=True)

        if prev is not None and m.reliable:
            aligned, valid = align_previous(prev, m)
            resid = cv2.absdiff(gray, aligned)
            resid[valid == 0] = 0
        else:
            aligned = prev if prev is not None else gray
            resid = np.zeros_like(gray)
        raw_diff = cv2.absdiff(gray, prev) if prev is not None else np.zeros_like(gray)

        view = frame.copy()
        for c in res.candidates:
            x1, y1, x2, y2 = c.bbox
            cv2.rectangle(view, (x1, y1), (x2, y2), (255, 255, 0), 1)
            cv2.putText(view, f"{c.score:.1f}", (x1, max(10, y1 - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
        n_human = 0
        if model is not None:
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False,
                              device=args.device)[0]
            dets = []
            if r.boxes is not None and len(r.boxes):
                for b, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = (int(v) for v in b)
                    crop = gray[max(0, y1):y2, max(0, x1):x2]
                    ba, bt = hot_blob_shape(crop)
                    dets.append({"bbox": [x1, y1, x2, y2], "confidence": float(cf),
                                 "upright_ratio": upright_heat_ratio(crop),
                                 "blob_aspect": ba, "blob_top": bt})
            for t in svc.update("dbg", dets, frame.shape, ts, camera_motion=m):
                colour = STATE_COLOUR.get(t.state, (255, 255, 255))
                x1, y1, x2, y2 = t.bbox
                cv2.rectangle(view, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(view, f"#{t.track_id} {t.state.value} {t.confidence:.2f}",
                            (x1, y2 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1)
                n_human += t.state == TrackState.HUMAN

        state_col = (80, 220, 80) if m.state.value in ("stationary", "settling") else \
            (0, 0, 255) if m.state.value == "lost" else (0, 200, 255)
        lines = [
            (f"frame {idx}  t={ts:6.1f}s", (255, 255, 255)),
            (f"camera: {m.state.value}", state_col),
            (f"method {m.method}  reliable {m.reliable}", (220, 220, 220)),
            (f"shift dx {m.dx:+6.1f} dy {m.dy:+6.1f} px", (220, 220, 220)),
            (f"zoom x{m.scale:.4f}  roll {m.rotation_deg:+.2f} deg", (220, 220, 220)),
            (f"speed {np.hypot(*m.velocity_px_s):6.0f} px/s "
             f"({np.hypot(*m.velocity_px_s) * 6.2 / 640:4.1f} deg/s)", (220, 220, 220)),
            (f"inliers {m.inliers} ({100 * m.inlier_ratio:.0f}%)  err {m.residual_px:.2f}px",
             (220, 220, 220)),
            (f"motion: {res.status}  regions {len(res.candidates)}", (255, 255, 0)),
            (f"noise sigma {res.noise_sigma:.1f}  flagged {100 * res.flagged_frac:.1f}%",
             (220, 220, 220)),
            (f"confirmed humans: {n_human}", (0, 0, 255) if n_human else (220, 220, 220)),
            (f"times: comp {m.elapsed_ms:.1f} ms  motion {res.elapsed_ms:.1f} ms",
             (160, 160, 160)),
        ]
        mask = res.mask if res.mask is not None else np.zeros_like(gray)
        top = np.hstack([tile(frame, "1 current frame"),
                         tile(aligned, "2 previous, aligned to current"),
                         tile(np.clip(resid.astype(np.int16) * 4, 0, 255).astype(np.uint8),
                              "3 |current - aligned| x4  (raw diff inset)")])
        inset = cv2.resize(np.clip(raw_diff.astype(np.int16) * 4, 0, 255).astype(np.uint8),
                           (TW // 4, TH // 4))
        top[TH - TH // 4:TH, 3 * TW - TW // 4:3 * TW] = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
        bottom = np.hstack([tile(mask, "4 independent motion mask"),
                            tile(view, "5 result: motion (cyan) + tracks"),
                            info_tile(lines)])
        out.write(np.vstack([top, bottom]))
        prev = gray
        idx += 1
        if (idx - args.start) % 500 == 0:
            print(f"  {idx - args.start}/{end - args.start}", flush=True)
    cap.release()
    out.release()
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
