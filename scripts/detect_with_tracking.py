"""Render scope footage through the add-on's real tracking pipeline.

This imports ``app.services.tracking`` directly rather than reimplementing it,
so what you see is exactly what the Home Assistant add-on decides: the same
association, the same human/animal shape gate, the same static-clutter
rejection, the same confirmation rules and the same alert arbitration.

What the overlay means
----------------------
    RED    "HUMAN"    confirmed: persistent, confident, human-shaped, and it
                      actually moved through the world
    AMBER  "CONTACT"  something real, not yet identifiable -- usually too far
    (hidden)          static clutter (poles, trees, buildings) and animals

A status panel in the top-left gives the live verdict in words, so a viewer
does not have to infer anything from box colours alone.

Camera motion is estimated per frame by the add-on's scene-motion analyzer
(feature tracking with the sight's burned-in HUD masked out) and fed to the
tracker, together with which boxes show pixel motion against the
compensated background. Whole-frame phase correlation, used before, locked
onto the static HUD and read every pan as "camera still", so trees sliding
across the picture were labelled MOVEMENT. While the camera pans, left/right
is withheld and unidentified boxes cannot count as moving; the panel says
"CAMERA MOVING".

Usage:
    python scripts/detect_with_tracking.py input.mp4 -o out.mp4
    python scripts/detect_with_tracking.py input.mp4 -o seg.mp4 --start 13000 --end 14200
    python scripts/detect_with_tracking.py input.mp4 -o out.mp4 --humans-only
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from app.services.intrusion_motion_detector import attach_motion_evidence  # noqa: E402
from app.services.scene_motion import (  # noqa: E402
    SceneMotionAnalyzer, SceneMotionSettings,
)
from app.services.tracking import (  # noqa: E402
    Direction, Identity, Lateral, TrackerConfig, TrackingService, TrackState,
    hot_blob_shape,
    upright_heat_ratio,
)
from detect_scope_video import hud_boxes, mask_hud  # noqa: E402

# The model the add-on serves. Stock thermal weights -- the LLVIP fine-tune
# performs far worse on this footage (see final_model/README.md).
DEFAULT_MODEL = REPO / "data" / "models" / "yolov8s-thermal.pt"

RED = (0, 0, 255)
AMBER = (0, 180, 255)
ORANGE = (0, 120, 255)
# Display-only tier: person-shaped, moving, above the noise floor, but too far
# away for the detector to confirm. Shown so a distant walker is not simply
# invisible, and labelled so it is never mistaken for a confirmed human.
POSSIBLE = "possible"
GREEN = (80, 220, 80)
WHITE = (255, 255, 255)

DEPTH_WORD = {
    Direction.APPROACHING: "COMING CLOSER",
    Direction.RECEDING: "GOING AWAY",
    Direction.STATIC: "",
    Direction.UNKNOWN: "",
}

LATERAL_WORD = {
    Lateral.LEFT: "MOVING LEFT",
    Lateral.RIGHT: "MOVING RIGHT",
    Lateral.NONE: "",
    Lateral.UNKNOWN: "",
}


def movement_phrase(direction, lateral, short=False):
    """Plain words for what a track is doing.

    Depth leads because closing on the camera is the fact that matters; the
    left/right component follows when there is one. Both can be true at once
    (someone walking diagonally), so they are joined rather than ranked.
    """
    depth = DEPTH_WORD.get(direction, "")
    side = LATERAL_WORD.get(lateral, "")
    if short:
        depth = {"COMING CLOSER": "CLOSER", "GOING AWAY": "AWAY"}.get(depth, depth)
        side = {"MOVING LEFT": "LEFT", "MOVING RIGHT": "RIGHT"}.get(side, side)
    parts = [p for p in (depth, side) if p]
    return " ".join(parts)


class Writer:
    """H.264 via a pipe to ffmpeg. OpenCV's writers produce ~33 Mbps files."""

    def __init__(self, path: str, w: int, h: int, fps: float, crf: int):
        exe = shutil.which("ffmpeg")
        if exe is None:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            [
                exe, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                "-r", f"{fps}", "-i", "-", "-an",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame) -> None:
        self.p.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


def touches_hud(box, hud, margin=3):
    """True if the box runs into a masked HUD region: the detector cannot see
    past the mask, so the box is cut there and its height says nothing about
    distance."""
    x1, y1, x2, y2 = box
    return any(x2 >= hx1 - margin and x1 <= hx2 + margin
               and y2 >= hy1 - margin and y1 <= hy2 + margin
               for hx1, hy1, hx2, hy2 in hud)


def dedupe(boxes):
    """Drop boxes that are essentially duplicates of a bigger one.

    Tracking can hold two ids on one subject for a few frames; without this the
    viewer sees stacked rectangles on a single person.
    """
    # The most important verdict wins an overlap, then the larger box: a
    # confirmed person must never be hidden behind a bigger clutter box.
    rank = {TrackState.HUMAN: 0, POSSIBLE: 1, TrackState.UNCONFIRMED: 2}
    kept = []
    for item in sorted(boxes, key=lambda b: (
            rank.get(b[1], 3),
            -(b[0][2] - b[0][0]) * (b[0][3] - b[0][1]))):
        box = item[0]
        clash = False
        for other, *_ in kept:
            ix1, iy1 = max(box[0], other[0]), max(box[1], other[1])
            ix2, iy2 = min(box[2], other[2]), min(box[3], other[3])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            a = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            b = max(1, (other[2] - other[0]) * (other[3] - other[1]))
            if inter / (a + b - inter) >= 0.45 or inter / min(a, b) >= 0.70:
                clash = True
                break
        if not clash:
            kept.append(item)
    return kept


def draw_panel(frame, n_human, n_contact, human_moves, n_moving, n_possible=0,
               camera_moving=False):
    """Compact status strip: the verdict in plain words.

    Deliberately small. The frame is only 640px wide, so a panel sized for
    comfortable reading at 1:1 swallows a third of the scene once a player
    upscales it -- and it hid a detection behind it.
    """
    if n_human:
        head = f"{n_human} HUMAN" + ("S" if n_human > 1 else "")
        colour = RED
        # Lead with the most urgent movement on screen: someone closing on the
        # camera outranks someone leaving or crossing.
        sub = ""
        for want in (Direction.APPROACHING, Direction.RECEDING):
            for d, lat in human_moves:
                if d == want:
                    sub = movement_phrase(d, lat)
                    break
            if sub:
                break
        if not sub:
            for d, lat in human_moves:
                phrase = movement_phrase(d, lat)
                if phrase:
                    sub = phrase
                    break
        if not sub and not camera_moving:
            # Identified, but not moving. Say so rather than leaving a blank:
            # a person standing still is exactly what an operator wants told.
            # Not claimed while the camera moves: then it cannot be known.
            sub = "NOT MOVING"
    elif n_possible:
        head, colour = "POSSIBLE PERSON", ORANGE
        sub = "too far to confirm"
    elif n_contact and n_moving:
        head, colour, sub = "MOVEMENT DETECTED", AMBER, "unidentified"
    elif n_contact:
        # Seen moving earlier, not moving now: say what it is, not "movement".
        head, colour, sub = "UNIDENTIFIED CONTACT", AMBER, "not moving now"
    else:
        head, colour, sub = "CLEAR", GREEN, ""
    if camera_moving:
        # Directions are withheld while the camera pans; say why.
        sub = (sub + " " if sub else "") + "| camera moving"
    if n_human and n_possible:
        sub = (sub + " " if sub else "") + f"+{n_possible} possible"
    if n_contact and (n_human or n_possible):
        sub = (sub + " " if sub else "") + f"+{n_contact} movement"

    fs, fss = 0.40, 0.30
    (hw, hh), _ = cv2.getTextSize(head, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    sw = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, fss, 1)[0][0] if sub else 0
    w = max(hw, sw) + 12
    h = hh + 8 + (13 if sub else 0)
    overlay = frame.copy()
    cv2.rectangle(overlay, (6, 6), (6 + w, 6 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, head, (12, 6 + hh + 2),
                cv2.FONT_HERSHEY_SIMPLEX, fs, colour, 1, cv2.LINE_AA)
    if sub:
        cv2.putText(frame, sub, (12, 6 + hh + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, fss, colour, 1, cv2.LINE_AA)
    return (0, 0, 6 + w, 6 + h)


def label_box(frame, box, text, colour, taken):
    """A readable tag above a box, on its own dark strip.

    Skips the tag when it would land on one already drawn: overlapping labels
    are worse than no label, because they render each other unreadable.
    """
    x1, y1, x2, y2 = box
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
    ty = max(th + 3, y1 - 3)
    rect = (x1, ty - th - 3, x1 + tw + 6, ty + 2)
    for ox1, oy1, ox2, oy2 in taken:
        if not (rect[2] < ox1 or rect[0] > ox2 or rect[3] < oy1 or rect[1] > oy2):
            return
    taken.append(rect)
    overlay = frame.copy()
    cv2.rectangle(overlay, rect[:2], rect[2:], (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, text, (x1 + 3, ty - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, colour, 1, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--device", default="0")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = to end")
    ap.add_argument("--hide-clutter", action="store_true",
                    help="omit animal/clutter boxes from the full view")
    ap.add_argument("--show-clutter", action="store_true",
                    help="also draw static/animal tracks, to audit the gates")
    ap.add_argument("--humans-only", action="store_true",
                    help="draw only confirmed humans; hide unknown contacts")
    ap.add_argument("--no-panel", action="store_true")
    ap.add_argument("--no-pan-compensation", action="store_true",
                    help="skip camera-motion compensation (fixed camera)")
    ap.add_argument("--overlay", default="skua_lr", choices=("none", "skua_lr"),
                    help="burned-in HUD to ignore when measuring camera motion")
    args = ap.parse_args()

    from ultralytics import YOLO

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    end = args.end or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hud = hud_boxes(w, h)

    model = YOLO(args.model)
    svc = TrackingService(TrackerConfig())
    cam = "render"
    # Every frame analysed (analysis_fps = video fps), half-resolution motion
    # detector as on the Pi; the same settings the evaluation measured.
    scene = None if args.no_pan_compensation else SceneMotionAnalyzer(
        SceneMotionSettings(analysis_fps=fps, overlay=args.overlay,
                            half_resolution=True), camera_id=cam)

    print(f"model={Path(args.model).name}  {w}x{h}@{fps:.0f}  "
          f"frames {args.start}-{end}  imgsz={args.imgsz}  conf={args.conf}",
          flush=True)

    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    vw = Writer(args.output, w, h, fps, args.crf)

    state_frames: Counter = Counter()
    alert_counts: Counter = Counter()
    frames_with_human = 0
    frames_with_possible = 0
    suppressed = 0
    idx, t0 = args.start, time.time()

    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break

        ts = idx / fps
        snap = scene.process(frame, ts) if scene is not None else None
        clean = mask_hud(frame, hud)
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)

        res = model.predict(clean, imgsz=args.imgsz, conf=args.conf,
                            verbose=False, device=args.device)[0]
        dets = []
        if res.boxes is not None and len(res.boxes):
            for b, c in zip(res.boxes.xyxy.cpu().numpy(),
                            res.boxes.conf.cpu().numpy()):
                box = [int(v) for v in b]
                x1, y1, x2, y2 = box
                crop = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                blob_aspect, blob_top = hot_blob_shape(crop)
                dets.append({
                    "bbox": box,
                    "confidence": float(c),
                    "upright_ratio": upright_heat_ratio(crop),
                    "blob_aspect": blob_aspect,
                    "blob_top": blob_top,
                    "truncated": touches_hud(box, hud),
                })

        if snap is not None:
            attach_motion_evidence(dets, snap.candidates)
            tracks = svc.update(cam, dets, frame.shape, ts, camera_motion=snap.motion)
        else:
            tracks = svc.update(cam, dets, frame.shape, ts)
        camera_moving = not svc.get_tracker(cam).camera_steady

        drawable = []
        for t in tracks:
            state_frames[t.state.value] += 1
            if t.state in (TrackState.STATIC, TrackState.ANIMAL):
                suppressed += 1
                # Shown by default in the full view: a viewer can see what the
                # system rejected and why, which is more convincing than boxes
                # silently not appearing. Hidden in the humans-only cut.
                if args.humans_only or args.hide_clutter:
                    continue
                drawable.append((t.bbox, t.state, t.direction, t.lateral, t.moving))
            elif t.state == TrackState.HUMAN:
                drawable.append((t.bbox, t.state, t.direction, t.lateral, t.moving))
            elif t.state == TrackState.UNCONFIRMED and t.possible_human:
                # Kept in the humans-only cut too: the point of that video is
                # "is anyone there", and a distant walker is the hard case.
                drawable.append((t.bbox, POSSIBLE, t.direction, t.lateral, t.moving))
            elif t.state == TrackState.UNCONFIRMED and not args.humans_only:
                drawable.append((t.bbox, t.state, t.direction, t.lateral, t.moving))

        drawable = dedupe(drawable)

        n_human = sum(1 for _, st, _, _, _ in drawable if st == TrackState.HUMAN)
        n_contact = sum(1 for _, st, _, _, _ in drawable if st == TrackState.UNCONFIRMED)
        human_moves = [(d, l) for _, st, d, l, mv in drawable
                       if st == TrackState.HUMAN and mv]
        n_possible = sum(1 for _, st, _, _, _ in drawable if st == POSSIBLE)
        n_moving = sum(1 for _, st, _, _, mv in drawable
                       if mv and st == TrackState.UNCONFIRMED)

        panel_rect = None
        if not args.no_panel:
            panel_rect = draw_panel(frame, n_human, n_contact, human_moves, n_moving,
                                    n_possible, camera_moving)
        # Keep labels out of the panel's corner; boxes themselves draw on top.
        taken = [] if panel_rect is None else [panel_rect]
        for box, state, direction, lateral, moving in drawable:
            word = movement_phrase(direction, lateral, short=True) if moving else ""
            if state == TrackState.HUMAN:
                colour = RED
                # Identity and movement are reported together but separately:
                # a person who has stopped is still a person, and saying so is
                # more useful than silently dropping the movement word.
                tag = (f"HUMAN {word}" if word
                       else "HUMAN" if camera_moving else "HUMAN STILL")
            elif state == POSSIBLE:
                colour = ORANGE
                tag = f"POSSIBLE PERSON {word}" if word else "POSSIBLE PERSON"
            elif state == TrackState.UNCONFIRMED:
                colour = AMBER
                tag = f"MOVEMENT {word}" if word else "UNIDENTIFIED"
            else:
                colour = (120, 120, 120)
                tag = ("ANIMAL - NO ALERT" if state == TrackState.ANIMAL
                       else "CLUTTER")
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label_box(frame, box, tag, colour, taken)

        for t in svc.alerts(cam, tracks, ts):
            alert_counts[f"{t.state.value}/{t.direction.value}"] += 1

        if n_human:
            frames_with_human += 1
        if n_possible:
            frames_with_possible += 1
        vw.write(frame)
        idx += 1
        if (idx - args.start) % 500 == 0:
            done = idx - args.start
            print(f"  {done}/{end - args.start} "
                  f"({done / max(time.time() - t0, 1e-6):.1f} fps)", flush=True)

    cap.release()
    vw.close()

    span = max(end - args.start, 1)
    print(f"\nDone: {span} frames in {(time.time() - t0) / 60:.1f} min.")
    print(f"Confirmed human shown in {frames_with_human} frames "
          f"({100 * frames_with_human / span:.1f}%).")
    print(f"Possible person shown in {frames_with_possible} frames.")
    print(f"Track-frames by state: {dict(state_frames)}")
    print(f"Clutter track-frames suppressed: {suppressed}")
    print(f"Alerts raised: {sum(alert_counts.values())}")
    for k, v in alert_counts.most_common():
        print(f"   {k:28} {v}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
