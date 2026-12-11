"""
Closed-loop test of person_follow.FollowController on a recorded scope video,
with no camera and no motor.

A virtual camera (a narrow window of the recording, scaled up to 640x480)
pans across the recorded scene. The controller's motor commands move that
window at the real motor speed; detection runs only on frames taken while the
virtual motor is still, exactly as in the live script. So the whole loop is
exercised: scan -> person found -> stop -> follow -> person lost -> scan.

Output: a side-by-side video (left: the whole recording with the camera's
window; right: what the camera sees, with boxes and mode) and a summary.

    python scripts/sim_person_follow.py recordings/recording_20261201_181840.mp4 \
        --start 140 --end 200 -o sim.mp4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from pan_control import SPEED  # noqa: E402
from detect_scope_video import hud_boxes, mask_hud  # noqa: E402
from person_follow import attach_raw_capture, FOLLOW, FollowConfig, FollowController, draw_overlay, shift_tracks  # noqa: E402

VIEW_W, VIEW_H = 640, 480


class VirtualMotor:
    def __init__(self, angle: float, limit: float):
        self.angle0 = self.angle = angle
        self.limit = limit
        self.busy = False
        self.idle_since = -1e9
        self._ts = self._dur = self._deg = 0.0
        self.sweeping = None              # +1 / -1 while held on
        self._sw_t = self._sw_a = 0.0

    def start_sweep(self, t: float, direction: int) -> None:
        self.sweeping, self._sw_t, self._sw_a = direction, t, self.angle

    def stop_sweep(self, t: float) -> None:
        if self.sweeping is not None:
            self.step(t)
            self.sweeping, self.idle_since = None, t

    def move(self, t: float, deg: float) -> None:
        self.busy, self._ts, self._deg, self.angle0 = True, t, deg, self.angle
        self._dur = abs(deg) / SPEED["right" if deg > 0 else "left"]

    def step(self, t: float) -> None:
        if self.sweeping is not None:
            sp = SPEED["right" if self.sweeping > 0 else "left"]
            self.angle = self._sw_a + self.sweeping * (t - self._sw_t) * sp
            if abs(self.angle) >= self.limit - sp * 0.05:          # watchdog at the limit
                self.angle = max(-self.limit, min(self.limit, self.angle))
                self.sweeping, self.idle_since = None, t
            return
        if self.busy:
            f = min(1.0, (t - self._ts) / self._dur) if self._dur > 0 else 1.0
            self.angle = self.angle0 + self._deg * f
            if f >= 1.0:
                self.busy, self.idle_since = False, self._ts + self._dur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--output", default="sim_person_follow.mp4")
    ap.add_argument("--start", type=float, default=140.0, help="seconds")
    ap.add_argument("--end", type=float, default=200.0, help="seconds")
    ap.add_argument("--crop", type=int, default=256, help="virtual camera width in source px")
    ap.add_argument("--start-angle", type=float, default=None, help="default: left limit")
    ap.add_argument("--det-every", type=int, default=3, help="run detection every N frames")
    ap.add_argument("--thermal", action="store_true")
    ap.add_argument("--no-hud-mask", action="store_true")
    ap.add_argument("--scan-mode", choices=("sweep", "steps"), default="sweep")
    ap.add_argument("--blur", type=int, default=25,
                    help="motion blur (view px) applied while the virtual motor turns")
    a = ap.parse_args()

    from person_tracker import PersonTracker

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hud = hud_boxes(W, H)
    cw = a.crop
    ch = int(round(cw * VIEW_H / VIEW_W))
    hfov = 6.2                                   # the virtual camera has the scope's view
    ppd_src = cw / hfov                          # source px per degree
    limit = round(((W - cw) / 2) / ppd_src - 0.05, 2)
    cfg = FollowConfig(frame_width=VIEW_W, hfov_deg=hfov, limit_deg=limit, scan_mode=a.scan_mode)
    ctrl = FollowController(cfg)
    motor = VirtualMotor(-limit if a.start_angle is None else a.start_angle, limit)
    y0 = int(H * 0.56 - ch / 2)                  # vertical band where people walk in this scene
    y0 = max(0, min(H - ch, y0))
    print(f"virtual camera {cw}x{ch} src px -> {VIEW_W}x{VIEW_H}, view {hfov} deg, "
          f"pan limits +/-{limit} deg, start {motor.angle:+.2f} deg")

    tracker = PersonTracker("yolov8s-thermal", a.thermal, 0.6, "cpu", frame_rate=fps / a.det_every,
                            imgsz=1280, zoom=1, lateral=False)
    attach_raw_capture(tracker)

    import imageio_ffmpeg
    out_w = VIEW_W + VIEW_W // 2 * 1
    world_w, world_h = VIEW_W // 2, int(H * (VIEW_W // 2) / W)
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{VIEW_H}",
                             "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "24", "-pix_fmt", "yuv420p", a.output], stdin=subprocess.PIPE)

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    n_end = int((a.end - a.start) * fps)
    det_t, dets, cands, prev_angle = None, [], [], None
    mode_frames = {"SCAN": 0, "VERIFY": 0, "FOLLOW": 0}
    n_det_moving = 0
    offsets, moves, events = [], [], []
    t_wall = time.time()
    for i in range(n_end):
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        motor.step(t)
        cx = W / 2 + motor.angle * ppd_src       # view_sign +1: RIGHT moves the view right
        x0 = int(round(min(W - cw, max(0, cx - cw / 2))))
        src = frame if a.no_hud_mask else mask_hud(frame, hud)      # same HUD blanking as live
        view = cv2.resize(src[y0:y0 + ch, x0:x0 + cw], (VIEW_W, VIEW_H), interpolation=cv2.INTER_LINEAR)
        moving = motor.busy or motor.sweeping is not None
        if moving and a.blur > 1:               # the real picture smears while turning
            view = cv2.blur(view, (a.blur, 1))

        valid = motor.sweeping is not None or ctrl.fresh(t, motor.busy, motor.idle_since)
        if i % a.det_every == 0 and valid:
            if prev_angle is not None:           # shift tracks by the picture shift since last time
                shift_tracks(tracker.tracker, -(motor.angle - prev_angle) * cfg.view_sign * ctrl.ppd(1.0))
            prev_angle = motor.angle
            dets = tracker.update(view, t)
            cands = list(tracker.last_raw)
            det_t = t
            n_det_moving += moving
        d = ctrl.update(t, motor.angle, motor.busy, motor.idle_since, dets, det_t, 1.0,
                        sweeping=motor.sweeping, cands=cands, cand_t=det_t)
        for e in d.events:
            events.append(f"t={t:6.2f}s pan {motor.angle:+.2f}: {e}")
            print(events[-1], flush=True)
        if d.stop:
            motor.stop_sweep(t)
        if d.sweep is not None:
            motor.start_sweep(t, d.sweep)
            moves.append((t, "SWEEP", d.sweep))
        if d.move_deg is not None:
            motor.move(t, d.move_deg)
            moves.append((t, ctrl.mode, d.move_deg))
        mode_frames[ctrl.mode] += 1
        if ctrl.mode == FOLLOW and ctrl.target_box is not None and det_t == t and dets:
            tb = ctrl.target_box                 # measured box in this fresh view
            offsets.append(abs((tb[0] + tb[2]) / 2 - VIEW_W / 2) / VIEW_W)

        # side-by-side output
        right = view.copy()
        draw_overlay(right, ctrl, dets if not motor.busy else [], motor.angle,
                     "SWEEP" if motor.sweeping is not None else "MOVING" if motor.busy else "")
        world = frame.copy()
        cv2.rectangle(world, (x0, y0), (x0 + cw, y0 + ch),
                      (0, 0, 255) if ctrl.mode == FOLLOW else (0, 255, 255), 3)
        world = cv2.resize(world, (world_w, world_h))
        left = np.zeros((VIEW_H, VIEW_W // 2, 3), np.uint8)
        left[:world_h] = world
        cv2.putText(left, "recording + camera window", (6, world_h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)
        cv2.putText(left, f"t={t:5.1f}s  pan {motor.angle:+.2f} deg", (6, world_h + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        proc.stdin.write(np.hstack([left, right]).tobytes())

    proc.stdin.close()
    proc.wait()
    cap.release()
    total = sum(mode_frames.values()) or 1
    follow_moves = [m for m in moves if m[1] == FOLLOW]
    print(f"\n--- summary ({total} frames, {time.time() - t_wall:.0f}s to run) ---")
    print(f"time in SCAN {100 * mode_frames['SCAN'] / total:.0f}%, VERIFY "
          f"{100 * mode_frames['VERIFY'] / total:.0f}%, FOLLOW {100 * mode_frames['FOLLOW'] / total:.0f}%")
    sweeps = [m for m in moves if m[1] == "SWEEP"]
    print(f"motor commands: {len(sweeps)} sweeps, {len(follow_moves)} follow moves, "
          f"{len(moves) - len(sweeps) - len(follow_moves)} scan steps; detections while moving: {n_det_moving}")
    if offsets:
        o = np.array(offsets)
        print(f"target offset from centre while following (fraction of width): "
              f"median {np.median(o):.3f}, 90% {np.percentile(o, 90):.3f}, "
              f"inside deadband ({cfg.deadband_frac}) {100 * np.mean(o <= cfg.deadband_frac):.0f}% of looks")
    print(f"output: {a.output}")


if __name__ == "__main__":
    main()
