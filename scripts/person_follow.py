"""
Auto scan + person follow for the pan motor, driven by the thermal camera.

Behaviour
---------
SCAN    No person: the motor steps left/right across the 180 deg range
        (-90 .. +90). The scope's view is very narrow (6.2 deg at zoom x1) and
        the motor turns ~9 deg/s, so the picture smears while it moves; the
        scan therefore makes SHORT STEPS (~2.2 deg, ~0.25 s) with short stops
        (~0.6 s) - nearly continuous, about 70 s per 180 deg. At each end it
        reverses. Tune with --scan-step / --dwell / --settle.
FOLLOW  A confirmed person is seen: scanning stops and the motor makes small
        moves to keep that person in the centre of the picture. If they walk
        left, the motor turns left; right -> right.
LOST    The person is not seen for `lost_s` seconds -> back to SCAN.

Only the LEFT/RIGHT relays are used (via pan_control.PanController, which
enforces the +/-90 deg limit, confirms every relay command, auto-centres on
start and saves the position).

Detection = person_tracker.PersonTracker (same model and thresholds as
usb_camera_viewer.py --detect). Frames taken while the motor moves (or just
after) are skipped; after each move the tracker's boxes are shifted by the
known picture shift so the person keeps their ID.

Usage
-----
    python scripts/person_follow.py                  # live: scope on camera 1, motor on COM5
    python scripts/person_follow.py --camera 0
    python scripts/person_follow.py --no-motor       # camera + detection, motor simulated
    python scripts/person_follow.py --calibrate      # check direction + pixels/degree (needs a
                                                      # static scene; moves the motor ~1 deg)
Keys in the window: q / Esc = quit,  space = pause / resume the motor,  r = record on/off.
    python scripts/person_follow.py --record          # record from the start (recordings/)
While the motor turns the window holds the last sharp picture. If the scope sends no
video (blue "No Signal" screen) the motor stops until the picture returns.
Events are logged to scripts/person_follow.log.

Closed-loop test without hardware: scripts/sim_person_follow.py
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from pan_control import LIMIT_DEG, SPEED, PanController  # noqa: E402

CALIB_FILE = Path(__file__).with_name(".follow_calib.json")
LOG_FILE = Path(__file__).with_name("person_follow.log")


def is_no_signal(frame) -> bool:
    """The USB capture adapter shows a solid blue 'No Signal' screen when the scope
    sends no video. Thermal pictures are grey, so a strongly blue frame = no signal."""
    small = cv2.resize(frame, (64, 48))
    b, g, r = (float(small[..., i].mean()) for i in range(3))
    return b > 120 and b - max(g, r) > 80


SCAN, VERIFY, FOLLOW = "SCAN", "VERIFY", "FOLLOW"


def attach_raw_capture(tracker) -> None:
    """Make PersonTracker keep its raw (unconfirmed) detections of the last frame in
    tracker.last_raw = [([x1,y1,x2,y2], conf), ...]. Used to stop a sweep early on a
    *possible* person; confirmation then happens on still frames."""
    orig = tracker._detect

    def wrapped(*args, **kwargs):
        dets = orig(*args, **kwargs)
        tracker.last_raw = [([int(v) for v in b], float(c)) for b, c in zip(dets.xyxy, dets.conf)]
        return dets

    tracker.last_raw = []
    tracker._detect = wrapped


# --------------------------------------------------------------------------- config
@dataclass
class FollowConfig:
    frame_width: int = 640
    hfov_deg: float = 6.2            # SKUA LR horizontal field of view at zoom x1
    view_sign: int = 1               # +1: motor RIGHT turns the view right; -1 if mounted reversed
    limit_deg: float = LIMIT_DEG     # +/- pan limit
    speed_deg_s: float = min(SPEED.values())
    # scan
    # "sweep": hold the motor on from one end to the other (smooth, one relay switch per
    #          sweep); detection runs on the moving picture and the motor stops as soon as
    #          a possible person is seen in cand_hits frames, then confirms on still frames.
    # "steps": short steps + short stops (sharper picture, many relay switches).
    scan_mode: str = "sweep"
    cand_conf: float = 0.6           # raw detection score that counts as a possible person
    cand_hits: int = 2               # ...in this many frames
    cand_window_s: float = 0.6       # ...within this time -> stop the sweep
    verify_s: float = 1.5            # still-picture time to confirm before resuming the sweep
    resume_ignore_s: float = 1.0     # after a false alarm, ignore candidates this long
    # steps mode: each spot stays in view for ~3 stops, and the tracker is shifted by the
    # known pan between stops, so several short looks add up to a confirmed detection.
    scan_step_frac: float = 0.35     # step = this fraction of the field of view (~2.2 deg at x1)
    settle_s: float = 0.3            # after a move: wait this long before trusting frames
    dwell_s: float = 0.3             # look this long at each scan stop
    # follow
    deadband_frac: float = 0.08      # |offset| below this fraction of the width: no move
    gain: float = 0.8                # move this fraction of the measured offset (avoids overshoot)
    max_follow_deg: float = 2.0      # largest single follow move
    min_move_deg: float = 0.6        # shortest move the motor makes (pan_control ignores
                                     # pulses < 0.05 s = ~0.5 deg); smaller ones are rounded up
    lost_s: float = 3.0              # no person this long -> back to scan

    @staticmethod
    def load(**overrides) -> "FollowConfig":
        cfg = FollowConfig()
        if CALIB_FILE.exists():
            data = json.loads(CALIB_FILE.read_text())
            for k in ("hfov_deg", "view_sign"):
                if k in data:
                    setattr(cfg, k, type(getattr(cfg, k))(data[k]))
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


# --------------------------------------------------------------------------- controller
@dataclass
class Decision:
    move_deg: Optional[float] = None   # motor angle change, + = RIGHT
    sweep: Optional[int] = None        # start holding the motor: +1 RIGHT, -1 LEFT
    stop: bool = False                 # stop the running sweep now
    events: List[str] = field(default_factory=list)


class FollowController:
    """Pure decision logic (no I/O). Call update() once per loop iteration.

    Inputs: current time, motor angle/busy state, the newest detection result
    (list of {"bbox": [x1,y1,x2,y2], ...}) with the capture time of its frame,
    and the zoom. Output: an optional motor move in degrees.
    """

    def __init__(self, cfg: FollowConfig):
        self.cfg = cfg
        self.mode = SCAN
        self.scan_dir = 1
        self.target_x: Optional[float] = None   # target centre x in the current picture
        self.target_box = None
        self.last_seen = float("-inf")
        self._last_det_t = float("-inf")
        self._at_limit = False
        self._pre_move = None                    # (cx, cy, expected shift px) of the last follow move
        self.overlay_points: list = []           # screen spots that did not move with the camera
        self._cand_times: list = []              # capture times of sweep frames with a possible person
        self._last_cand_t = float("-inf")
        self._ignore_until = float("-inf")
        self._verify_started = False

    # A box that stays at the same SCREEN position after the camera turned is
    # not in the scene: it is part of the scope's on-screen overlay (HUD).
    OVERLAY_SAME_PX = 15.0
    OVERLAY_MIN_SHIFT_PX = 40.0
    OVERLAY_FORGET_S = 30.0    # a real person can (rarely) move with the camera: forget the spot

    @staticmethod
    def _centre(d):
        x1, y1, x2, y2 = d["bbox"]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _drop_overlay(self, dets, t: float):
        self.overlay_points = [p for p in self.overlay_points if t - p[2] < self.OVERLAY_FORGET_S]
        r = self.OVERLAY_SAME_PX
        return [d for d in dets if all(abs(self._centre(d)[0] - px) > r or abs(self._centre(d)[1] - py) > r
                                       for px, py, _ in self.overlay_points)]

    def ppd(self, zoom: float) -> float:
        return self.cfg.frame_width / self.cfg.hfov_deg * zoom

    def fresh(self, det_t: Optional[float], busy: bool, idle_since: float) -> bool:
        return (not busy) and det_t is not None and det_t >= idle_since + self.cfg.settle_s

    def _pick(self, dets):
        cx0 = self.cfg.frame_width / 2.0
        ref = self.target_x if (self.mode == FOLLOW and self.target_x is not None) else cx0
        return min(dets, key=lambda d: abs((d["bbox"][0] + d["bbox"][2]) / 2.0 - ref))

    def _clamp(self, angle: float, deg: float) -> float:
        lim = self.cfg.limit_deg
        return max(-lim - angle, min(lim - angle, deg))

    def update(self, now: float, angle: float, busy: bool, idle_since: float,
               dets, det_t: Optional[float], zoom: float = 1.0,
               sweeping: Optional[int] = None, cands=None, cand_t: Optional[float] = None) -> Decision:
        """sweeping: +1/-1 while the motor is held on (sweep), else None.
        cands/cand_t: raw detections [(box, conf), ...] of the newest processed frame."""
        cfg, out = self.cfg, Decision()
        new_view = self.fresh(det_t, busy or sweeping is not None, idle_since) and det_t > self._last_det_t
        if new_view:
            self._last_det_t = det_t
            dets = self._drop_overlay(dets or [], det_t)
            if dets and self._pre_move is not None:
                px, py, shift = self._pre_move
                if abs(shift) >= self.OVERLAY_MIN_SHIFT_PX:
                    stuck = [d for d in dets if abs(self._centre(d)[0] - px) <= self.OVERLAY_SAME_PX
                             and abs(self._centre(d)[1] - py) <= self.OVERLAY_SAME_PX]
                    if stuck:
                        self.overlay_points.append((px, py, det_t))
                        dets = self._drop_overlay(dets, det_t)
                        out.events.append(f"target at screen ({px:.0f},{py:.0f}) did not move with the "
                                          "camera: on-screen marking, ignored")
                        if self.mode == FOLLOW:
                            self.target_x = None      # choose again among the real ones
            self._pre_move = None
            if dets:
                d = self._pick(dets)
                self.target_box = d["bbox"]
                self.target_x = (d["bbox"][0] + d["bbox"][2]) / 2.0
                self.last_seen = det_t
                if self.mode != FOLLOW:
                    self.mode = FOLLOW
                    out.events.append(f"person found at {angle:+.1f} deg -> FOLLOW")

        if self.mode == FOLLOW and now - self.last_seen > cfg.lost_s:
            self.mode, self.target_x, self.target_box = SCAN, None, None
            out.events.append(f"person lost for {cfg.lost_s:.0f}s -> SCAN")

        if sweeping is not None and self.mode != SCAN:
            out.stop = True                       # never sweep while checking / following
            return out
        if busy:
            return out
        ppd = self.ppd(zoom)

        if self.mode == VERIFY:
            if now - idle_since >= cfg.settle_s + cfg.verify_s:
                self.mode = SCAN
                self._ignore_until = now + cfg.resume_ignore_s
                out.events.append("not confirmed as a person: resuming sweep")
            else:
                return out

        if self.mode == FOLLOW:
            if not (new_view and dets):
                return out                       # act only on a new, post-move view
            off_px = self.target_x - cfg.frame_width / 2.0
            if abs(off_px) <= cfg.deadband_frac * cfg.frame_width:
                return out
            view_deg = cfg.gain * off_px / ppd
            view_deg = max(-cfg.max_follow_deg, min(cfg.max_follow_deg, view_deg))
            if abs(view_deg) < cfg.min_move_deg:          # too short for the motor: make the
                view_deg = cfg.min_move_deg * (1 if view_deg > 0 else -1)   # minimum move
            deg = self._clamp(angle, view_deg * cfg.view_sign)
            at_limit = abs(deg) < cfg.min_move_deg
            if at_limit and not self._at_limit:
                out.events.append("at pan limit: cannot follow further")
            self._at_limit = at_limit
            if abs(deg) < cfg.min_move_deg:
                return out
            shift = deg * cfg.view_sign * ppd
            cx, cy = self._centre({"bbox": self.target_box})
            self._pre_move = (cx, cy, shift)
            self.target_x -= shift                      # where the person will be after the move
            out.move_deg = deg
            return out

        # SCAN
        if cfg.scan_mode == "sweep":
            return self._sweep(now, angle, sweeping, dets, det_t, cands, cand_t, out)
        if now - idle_since < cfg.settle_s + cfg.dwell_s:
            return out
        step = cfg.scan_step_frac * cfg.hfov_deg / max(zoom, 1e-6)
        # Distance left to the limit in the scan direction. If it is too small for the
        # motor to make (shorter than its minimum pulse), the end is reached: reverse.
        # (A 0.35 deg remainder used to be requested forever and never moved.)
        remaining = (cfg.limit_deg - angle) if self.scan_dir > 0 else (angle + cfg.limit_deg)
        if remaining < cfg.min_move_deg:
            self.scan_dir = -self.scan_dir
            out.events.append(f"scan: {'right' if self.scan_dir < 0 else 'left'} end "
                              f"({angle:+.1f} deg), reversing")
            remaining = (cfg.limit_deg - angle) if self.scan_dir > 0 else (angle + cfg.limit_deg)
        # don't leave a remainder the motor can't make: go all the way to the end instead
        mv = remaining if remaining - step < cfg.min_move_deg else step
        if mv >= cfg.min_move_deg:
            out.move_deg = self.scan_dir * mv
        return out

    def _sweep(self, now, angle, sweeping, dets, det_t, cands, cand_t, out: Decision) -> Decision:
        """Continuous scan: hold the motor to the end, reverse, repeat. Stop on a
        possible person (seen in cand_hits recent frames) and confirm it while still."""
        cfg = self.cfg
        if sweeping is None:
            remaining = (cfg.limit_deg - angle) if self.scan_dir > 0 else (angle + cfg.limit_deg)
            if remaining < cfg.min_move_deg:
                self.scan_dir = -self.scan_dir
                out.events.append(f"sweep: {'right' if self.scan_dir < 0 else 'left'} end "
                                  f"({angle:+.1f} deg), reversing")
            out.sweep = self.scan_dir
            self._cand_times = []
            return out

        if cand_t is not None and cand_t > self._last_cand_t:
            self._last_cand_t = cand_t
            hits = [{"bbox": b} for b, c in (cands or []) if c >= cfg.cand_conf]
            if hits and cand_t >= self._ignore_until and self._drop_overlay(hits, cand_t):
                self._cand_times.append(cand_t)
        self._cand_times = [t for t in self._cand_times if now - t <= cfg.cand_window_s]
        confirmed = bool(dets) and det_t is not None and det_t >= self._ignore_until
        if len(self._cand_times) >= cfg.cand_hits or confirmed:
            self.mode = VERIFY
            self._cand_times = []
            out.stop = True
            out.events.append(f"possible person at {angle:+.1f} deg: stopping to check")
        return out


# --------------------------------------------------------------------------- tracker shift
def shift_tracks(byte_tracker, dx: float) -> None:
    """Move every ByteTrack track by dx pixels (known camera pan), so a person
    keeps the same ID after the motor turns instead of looking like a new one."""
    if not dx:
        return
    for s in list(getattr(byte_tracker, "tracked_stracks", [])) + \
             list(getattr(byte_tracker, "lost_stracks", [])):
        try:
            if getattr(s, "mean", None) is not None:
                s.mean[0] += dx
            if getattr(s, "_tlwh", None) is not None:
                s._tlwh[0] += dx
        except Exception:
            pass


# --------------------------------------------------------------------------- motor
class MotorWorker:
    """Motor access for the camera loop: short moves run in a background thread;
    sweeps hold the relay on (pan_control's watchdog stops them at the limit)."""

    def __init__(self, port: str, use_motor: bool = True):
        self.pan = PanController(port, verbose=False) if use_motor else None
        self._sim_angle = 0.0
        self._sim_sweep = None            # (direction sign, start time, start angle) without motor
        self.busy = False
        self.idle_since = time.time()
        self.paused = False
        self.moves = 0
        self.sweeps = 0

    @property
    def angle(self) -> float:
        if self.pan:
            return self.pan.live_angle()
        if self._sim_sweep:
            sign, t0, a0 = self._sim_sweep
            a = a0 + sign * (time.time() - t0) * SPEED["right" if sign > 0 else "left"]
            if abs(a) >= LIMIT_DEG:                 # simulated limit stop
                self._sim_angle, self._sim_sweep = max(-LIMIT_DEG, min(LIMIT_DEG, a)), None
                return self._sim_angle
            return a
        return self._sim_angle

    @property
    def sweeping(self) -> Optional[int]:
        """+1 / -1 while the motor is held on, else None."""
        if self.pan:
            m = self.pan.moving
            return None if m is None else (1 if m == "right" else -1)
        self.angle                                  # updates the simulated limit stop
        return None if self._sim_sweep is None else self._sim_sweep[0]

    def sweep(self, direction: int) -> bool:
        if self.busy or self.paused:
            return False
        try:
            if self.pan:
                ok = self.pan.start("right" if direction > 0 else "left")
            else:
                self._sim_sweep, ok = (direction, time.time(), self._sim_angle), True
        except Exception as exc:
            print(f"Motor error: {exc}", flush=True)
            return False
        if ok:
            self.sweeps += 1
        return ok

    def stop_sweep(self) -> None:
        if self.pan:
            if self.pan.moving:
                self.pan.stop()
        elif self._sim_sweep:
            self._sim_angle, self._sim_sweep = self.angle, None
        self.idle_since = time.time()

    def move(self, deg: float) -> bool:
        if self.busy or self.paused or self.sweeping is not None:
            return False
        self.busy = True
        threading.Thread(target=self._run, args=(deg,), daemon=True).start()
        return True

    def _run(self, deg: float) -> None:
        try:
            if self.pan:
                self.pan.goto(self.pan.angle + deg)
            else:
                d = "right" if deg > 0 else "left"
                time.sleep(abs(deg) / SPEED[d])
                self._sim_angle += deg
            self.moves += 1
        except Exception as exc:
            print(f"Motor error: {exc}", flush=True)
        finally:
            self.idle_since = time.time()
            self.busy = False

    def close(self, return_to_center: bool = True) -> None:
        while self.busy:
            time.sleep(0.05)
        self.stop_sweep()
        if self.pan:
            try:
                if return_to_center:
                    self.pan.goto(0.0)
            finally:
                self.pan.close()


# --------------------------------------------------------------------------- detector
class Detector:
    """PersonTracker in a background thread on the newest *valid* frame.

    Each frame is submitted with the motor angle at capture time. Before a frame
    is processed, every track is shifted by the picture shift that the motor
    caused since the previous processed frame, so a person keeps the same ID
    while the camera turns (sweeps and short moves alike)."""

    def __init__(self, tracker, is_valid, prep=None, px_per_motor_deg=None):
        self.tracker = tracker
        self.prep = prep                   # e.g. blank the scope HUD before detection
        self.is_valid = is_valid           # f(capture_time) -> bool
        self.px_per_motor_deg = px_per_motor_deg   # f(zoom) -> picture px per motor deg (signed)
        attach_raw_capture(tracker)
        self._lock = threading.Lock()
        self._frame = None
        self._new = threading.Event()
        self._stop = threading.Event()
        self._prev_angle = None
        self.result = (None, [], 1, [])    # (capture time, people, zoom, raw candidates)
        self.fps = 0.0
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame, t_capture: float, angle: float = 0.0) -> None:
        with self._lock:
            self._frame = (frame, t_capture, angle)
        self._new.set()

    def _loop(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            if not self._new.wait(0.2):
                continue
            self._new.clear()
            with self._lock:
                item, self._frame = self._frame, None
            if item is None or not self.is_valid(item[1]):
                continue
            frame, t_cap, angle = item
            zoom = self.tracker.zoom or 1
            if self._prev_angle is not None and self.px_per_motor_deg is not None:
                # turning one way slides the picture the other way
                shift_tracks(self.tracker.tracker,
                             -(angle - self._prev_angle) * self.px_per_motor_deg(zoom))
            self._prev_angle = angle
            try:
                dets = self.tracker.update(self.prep(frame) if self.prep else frame, t_cap - self._t0)
                raw = list(getattr(self.tracker, "last_raw", []))
            except Exception as exc:
                print(f"Detection error: {exc}", flush=True)
                dets, raw = [], []
            self.result = (t_cap, dets, self.tracker.zoom or 1, raw)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-6)
            last = now

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


# --------------------------------------------------------------------------- drawing
def draw_overlay(img, ctrl: FollowController, dets, angle: float, extra: str = "") -> None:
    h, w = img.shape[:2]
    cfg = ctrl.cfg
    db = int(cfg.deadband_frac * cfg.frame_width * w / cfg.frame_width)
    cv2.line(img, (w // 2 - db, h // 2), (w // 2 + db, h // 2), (0, 255, 255), 1)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        is_t = ctrl.target_box is not None and list(d["bbox"]) == list(ctrl.target_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255) if is_t else (0, 255, 0), 2)
        cv2.putText(img, f"#{d.get('id', '?')}" + (" TARGET" if is_t else ""), (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255) if is_t else (0, 255, 0), 1)
    colour = (0, 0, 255) if ctrl.mode == FOLLOW else (0, 255, 255)
    cv2.putText(img, f"{ctrl.mode}  pan {angle:+.1f} deg  {extra}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)


# --------------------------------------------------------------------------- calibration
def measure_shift(a, b, min_score: float = 0.6, min_std: float = 6.0):
    """Shift (dx, dy) of scene patches from grey frame a to b, by template matching.

    Patches are taken from the upper scene area (clear of the SKUA's bottom bar and
    battery icon). Only well-matched, textured patches count, and only those that
    agree with the majority (within 8 px) are returned."""
    h, w = a.shape[:2]
    pw, ph = w // 5, h // 5
    found = []
    for gy in (0.05, 0.30, 0.50):
        for gx in (0.05, 0.25, 0.45, 0.65):
            x1, y1 = int(gx * w), int(gy * h)
            tpl = a[y1:y1 + ph, x1:x1 + pw]
            if tpl.std() < min_std:
                continue
            r = cv2.matchTemplate(b, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, (mx, my) = cv2.minMaxLoc(r)
            if score >= min_score:
                found.append((mx - x1, my - y1))
    if not found:
        return []
    mdx = np.median([f[0] for f in found])
    return [f for f in found if abs(f[0] - mdx) <= 8]


def calibrate(cap, motor: MotorWorker, pulse_deg: float = 1.0) -> None:
    """Turn right by pulse_deg and measure how far / which way the picture moved."""
    def grab():
        for _ in range(8):                  # flush the capture buffer
            cap.read()
        frames = [cap.read()[1] for _ in range(5)]
        f = np.median(np.stack(frames), axis=0).astype(np.uint8)
        return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), f.shape[1]

    a, w = grab()
    motor.move(pulse_deg)
    while motor.busy:
        time.sleep(0.02)
    time.sleep(0.6)
    b, _ = grab()
    # Template-match scene patches (the scope's fixed on-screen markings would pull a
    # whole-frame match towards "no shift", especially on low-detail scenes).
    shifts = measure_shift(a, b)
    if len(shifts) < 2:
        print(f"Could not measure the shift ({len(shifts)} patch(es) matched): point the camera "
              "at a scene with some detail and retry.")
    else:
        dx = float(np.median([s[0] for s in shifts]))
        dy = float(np.median([s[1] for s in shifts]))
        print(f"Picture shift after RIGHT {pulse_deg:.1f} deg: dx={dx:+.1f}px dy={dy:+.1f}px "
              f"({len(shifts)} patches agree)")
    if len(shifts) < 2 or abs(dx) < 3:
        if len(shifts) >= 2:
            print("Shift too small: did the motor move? Point the camera at more detail and retry.")
    else:
        view_sign = 1 if dx < 0 else -1      # view turning right slides the content left
        hfov = w / (abs(dx) / pulse_deg)
        CALIB_FILE.write_text(json.dumps({"view_sign": view_sign, "hfov_deg": round(hfov, 2),
                                          "measured": time.strftime("%Y-%m-%d %H:%M")}))
        print(f"Saved: view_sign={view_sign:+d} (motor RIGHT turns the view "
              f"{'right' if view_sign > 0 else 'LEFT'}), field of view {hfov:.2f} deg "
              f"(spec 6.2) -> {CALIB_FILE.name}")
    motor.move(-pulse_deg)
    while motor.busy:
        time.sleep(0.02)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Scan for people and follow them with the pan motor")
    ap.add_argument("--camera", type=int, default=1, help="camera number (scope = 1)")
    ap.add_argument("--port", default="auto", help="Arduino COM port (default: find it)")
    ap.add_argument("--no-motor", action="store_true", help="simulate the motor (no serial)")
    ap.add_argument("--calibrate", action="store_true", help="measure direction + field of view")
    ap.add_argument("--model", default="yolov8s-thermal")
    ap.add_argument("--thermal", action="store_true", help="thermal preprocessing")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--zoom", type=int, default=None, help="fix zoom (default: read from HUD)")
    ap.add_argument("--hfov", type=float, default=None, help="field of view at zoom x1 (deg)")
    ap.add_argument("--reverse", action="store_true", help="motor RIGHT turns the view LEFT")
    ap.add_argument("--stay", action="store_true", help="do not return to centre on exit")
    ap.add_argument("--scan-mode", choices=("sweep", "steps"), default=None,
                    help="sweep = hold the motor end to end, smooth (default); steps = short steps")
    ap.add_argument("--scan-step", type=float, default=None,
                    help="scan step as a fraction of the view (default 0.35 = ~2.2 deg)")
    ap.add_argument("--dwell", type=float, default=None, help="look time at each scan stop, s (default 0.3)")
    ap.add_argument("--settle", type=float, default=None, help="wait after each move, s (default 0.3)")
    ap.add_argument("--no-hud-mask", action="store_true",
                    help="do not blank the SKUA scope's on-screen markings before detection")
    ap.add_argument("--duration", type=float, default=None,
                    help="stop by itself after this many seconds (tests)")
    ap.add_argument("--record", action="store_true",
                    help="start recording immediately (or press r); saved in recordings/")
    ap.add_argument("--record-clean", action="store_true",
                    help="record the raw camera picture (default: what the window shows, with boxes)")
    a = ap.parse_args()

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(a.camera, backend)
    if not cap.isOpened() or not cap.read()[0]:
        raise SystemExit(f"Cannot open camera {a.camera} (is the scope plugged in? try "
                         "python usb_camera_viewer.py --list)")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    motor = MotorWorker(a.port, use_motor=not a.no_motor)
    if a.calibrate:
        try:
            calibrate(cap, motor)
        finally:
            motor.close(return_to_center=False)
            cap.release()
        return

    cfg = FollowConfig.load(frame_width=width, hfov_deg=a.hfov,
                            view_sign=-1 if a.reverse else None, scan_step_frac=a.scan_step,
                            dwell_s=a.dwell, settle_s=a.settle, scan_mode=a.scan_mode)
    ctrl = FollowController(cfg)
    scan_txt = ("continuous sweep end to end" if cfg.scan_mode == "sweep" else
                f"steps of {cfg.scan_step_frac * cfg.hfov_deg:.1f} deg, stop {cfg.settle_s + cfg.dwell_s:.1f} s")
    print(f"Follow config: view {cfg.hfov_deg} deg, view_sign {cfg.view_sign:+d}, "
          f"limits +/-{cfg.limit_deg:.0f} deg, scan: {scan_txt}")

    from person_tracker import PersonTracker
    tracker = PersonTracker(a.model, a.thermal, a.conf, a.backend, frame_rate=30,
                            imgsz=a.imgsz, zoom=a.zoom, lateral=False)

    def valid(t_cap: float) -> bool:
        # detect while sweeping (smooth scan), or on still, settled frames
        return motor.sweeping is not None or (not motor.busy and t_cap >= motor.idle_since + cfg.settle_s)

    prep = None
    if not a.no_hud_mask:
        from detect_scope_video import hud_boxes, mask_hud

        def prep(f):
            return mask_hud(f, hud_boxes(f.shape[1], f.shape[0]))
    det = Detector(tracker, valid, prep, px_per_motor_deg=lambda z: cfg.view_sign * ctrl.ppd(z))
    from usb_camera_viewer import Recorder
    recorder = Recorder()
    start_recording = a.record
    log_f = open(LOG_FILE, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(f"start: camera {a.camera}, view {cfg.hfov_deg} deg, view_sign {cfg.view_sign:+d}, "
        f"pan {motor.angle:+.1f} deg")
    win = "Person follow"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    last_sharp, no_signal, no_signal_since, last_status = None, False, 0.0, 0.0
    print("Keys: q=quit  space=pause motor  r=record on/off")
    t_start = time.time()
    try:
        while True:
            if a.duration and time.time() - t_start > a.duration:
                log(f"--duration {a.duration:g}s reached")
                break
            ok, frame = cap.read()
            if not ok:
                log("camera read failed (cable unplugged?)")
                break
            now = time.time()

            # the capture adapter shows a blue "No Signal" screen when the scope sends nothing
            blank = is_no_signal(frame)
            if blank != no_signal:
                no_signal, no_signal_since = blank, now
                log("NO SIGNAL from the scope" if blank else "scope picture back: resuming")
            if no_signal and now - no_signal_since > 2.0 and motor.sweeping is not None:
                motor.stop_sweep()                 # don't sweep blind
                log("no picture for 2 s: motor stopped until it returns")

            if not no_signal:
                det.submit(frame, now, motor.angle)
                t_cap, dets, zoom, cands = det.result
                d = ctrl.update(now, motor.angle, motor.busy, motor.idle_since, dets, t_cap, zoom,
                                sweeping=motor.sweeping, cands=cands, cand_t=t_cap)
                for e in d.events:
                    log(e)
                if d.stop:
                    motor.stop_sweep()
                if d.sweep is not None and motor.sweep(d.sweep):
                    log(f"sweep {'RIGHT' if d.sweep > 0 else 'LEFT'} (motor) from {motor.angle:+.1f} deg")
                if d.move_deg is not None:
                    motor.move(d.move_deg)
            else:
                dets = []

            # Show a sharp picture: while the motor turns (and settles) the picture
            # smears, so hold the last still frame instead.
            settled = valid(now)
            if no_signal:
                shown = frame.copy()
                cv2.putText(shown, "NO SIGNAL FROM SCOPE - motor stopped", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif settled or last_sharp is None:
                last_sharp = frame
                shown = frame.copy()
            else:
                shown = last_sharp.copy()
            sweep_dir = motor.sweeping
            draw_overlay(shown, ctrl, dets if (settled or ctrl.mode == FOLLOW) and not no_signal else [],
                         motor.angle, (f"SWEEP {'>>' if sweep_dir > 0 else '<<'}  " if sweep_dir else
                                       "MOVING  " if not settled and not no_signal else "")
                         + f"det {det.fps:.0f}fps" + ("  PAUSED" if motor.paused else ""))

            if start_recording:
                recorder.start((frame.shape[1], frame.shape[0]))
                start_recording = False
                log(f"recording to {recorder.out_path}")
            if recorder.active:
                recorder.write(frame if a.record_clean else shown)
                secs = int(time.time() - recorder.started)
                cv2.circle(shown, (shown.shape[1] - 95, 20), 7, (0, 0, 255), -1)
                cv2.putText(shown, f"REC {secs // 60:02d}:{secs % 60:02d}", (shown.shape[1] - 82, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if now - last_status >= 10:
                last_status = now
                log(f"status: {ctrl.mode}, pan {motor.angle:+.1f} deg, people {len(dets)}, "
                    f"det {det.fps:.0f}fps" + (", NO SIGNAL" if no_signal else "")
                    + (", PAUSED" if motor.paused else ""))

            cv2.imshow(win, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                motor.paused = not motor.paused
                if motor.paused:
                    motor.stop_sweep()
                log("motor paused" if motor.paused else "motor resumed")
            if key == ord("r"):
                if recorder.active:
                    recorder.stop()
                    log("recording stopped")
                else:
                    start_recording = True
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder.active:            # quitting mid-recording still saves the file
            recorder.stop()
        det.close()
        motor.close(return_to_center=not a.stay)
        cap.release()
        cv2.destroyAllWindows()
        log(f"stopped. motor moves: {motor.moves}, final pan {motor.angle:+.1f} deg")
        log_f.close()


if __name__ == "__main__":
    main()
