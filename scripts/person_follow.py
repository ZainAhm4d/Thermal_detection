"""
Auto scan + person follow for the pan motor, driven by the thermal camera.

Behaviour
---------
SCAN    No person: the motor holds LEFT/RIGHT on and sweeps smoothly from one
        end of the 180 deg range (-90 .. +90) to the other, then reverses, forever.
        A possible person seen in 2 frames stops the sweep (VERIFY on still frames).
        (--scan-mode steps = short steps with short stops instead.)
        A watchdog restarts the scan if the motor is ever idle for 3 s while scanning.
FOLLOW  A confirmed person: small LEFT/RIGHT moves keep them in the centre. When
        they are centred sideways but leaving the picture UP or DOWN, the motor
        also tilts (only then; +/-15 deg from start-up, back to start on exit).
        It stays on the person for as long as they are detected, also when they
        stand still (--release-static S gives up on a target that never moves).
LOST    The person is not seen for `lost_s` seconds -> back to SCAN.

Motor via pan_control.PanController: +/-90 deg pan limit, every relay command
confirmed (OFF retried until confirmed), auto-centre on start, position saved.
Camera: found automatically (the USB capture adapter, not the laptop webcam).
Calibration (direction, field of view, tilt speed) runs automatically the first time.

Usage
-----
    python scripts/person_follow.py                  # everything automatic
    python scripts/person_follow.py --record         # record from the start (recordings/)
    python scripts/person_follow.py --calibrate      # re-measure (scene with detail; moves ~1 deg)
    python scripts/person_follow.py --no-tilt        # never move up/down
    python scripts/person_follow.py --no-motor       # camera + detection, motor simulated
    python scripts/person_follow.py --camera 1 --port COM6   # force camera / port
Keys in the window: q / Esc = quit,  space = pause / resume the motor,  r = record on/off.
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

from pan_control import END_TOL_DEG, LIMIT_DEG, MAX_TILT_PULSE_S, SPEED, PanController  # noqa: E402

CALIB_FILE = Path(__file__).with_name(".follow_calib.json")
LOG_FILE = Path(__file__).with_name("person_follow.log")


def is_no_signal(frame) -> bool:
    """The USB capture adapter shows a solid blue 'No Signal' screen when the scope
    sends no video. Thermal pictures are grey, so a strongly blue frame = no signal."""
    small = cv2.resize(frame, (64, 48))
    b, g, r = (float(small[..., i].mean()) for i in range(3))
    return b > 120 and b - max(g, r) > 80


def is_thermal_like(frame) -> bool:
    """Thermal scope pictures are (almost) grey; a normal webcam picture has colour."""
    small = cv2.resize(frame, (64, 48)).astype(np.int16)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    spread = np.maximum(np.maximum(abs(b - g), abs(g - r)), abs(b - r))
    return float(spread.mean()) < 12 and float(small.std()) > 2


WEBCAM_WORDS = ("webcam", "integrated", "hd uvc", "facetime", "ir camera", "virtual", "obs")


def video_device_names() -> List[str]:
    """DirectShow video devices in the order OpenCV numbers them (Windows only)."""
    if sys.platform != "win32":
        return []
    try:
        import re
        import subprocess

        import imageio_ffmpeg
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-list_devices", "true",
                            "-f", "dshow", "-i", "dummy"], capture_output=True, text=True,
                           errors="ignore", timeout=15)
        return re.findall(r'"([^"]+)" \(video\)', r.stderr)
    except Exception:
        return []


def _open_camera(index: int):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, None
    frame = None
    for _ in range(10):                     # the first frames can be black
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    if frame is None:
        cap.release()
        return None, None
    return cap, frame


def find_camera(max_index: int = 6):
    """Find the scope's capture adapter. Returns (index, name, open VideoCapture).

    1. by name: the first video device that is not a laptop webcam ("USB Video",
       capture dongles...), confirmed by opening it;
    2. otherwise by picture: try every camera number and take one showing a grey
       (thermal) picture or the adapter's blue "No Signal" screen."""
    names = video_device_names()
    for i, name in enumerate(names):
        if any(w in name.lower() for w in WEBCAM_WORDS):
            continue
        cap, _ = _open_camera(i)
        if cap is not None:
            return i, name, cap
    for i in range(max_index):
        if i < len(names) and any(w in names[i].lower() for w in WEBCAM_WORDS):
            continue
        cap, frame = _open_camera(i)
        if cap is None:
            continue
        if is_thermal_like(frame) or is_no_signal(frame):
            return i, (names[i] if i < len(names) else f"camera {i}"), cap
        cap.release()
    found = ", ".join(f"{i}={n}" for i, n in enumerate(names)) or "none"
    raise SystemExit(f"Scope camera not found (video devices: {found}). Is the USB capture "
                     "adapter plugged in? You can also pass --camera N.")


SCAN, VERIFY, FOLLOW = "SCAN", "VERIFY", "FOLLOW"
NO_SIGNAL_GRACE_S = 3.0      # blue "No Signal" shorter than this = a dropout during a step: hidden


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
    frame_height: int = 480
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
    end_tol_deg: float = END_TOL_DEG # sweep: this close to the limit counts as "at the end"
    # tilt (UP/DOWN), only while following a person who is leaving the picture up/down
    tilt_enabled: bool = True
    tilt_view_sign: int = 0          # from calibration: +1 relay UP turns the view up (0 = unknown: off)
    tilt_speed_deg_s: float = 0.0    # from calibration
    tilt_deadband_frac: float = 0.22 # |vertical offset| below this fraction of the height: no tilt
    tilt_gain: float = 0.7
    tilt_max_deg: float = 1.0        # largest single tilt move
    tilt_min_deg: float = 0.2
    tilt_limit_deg: float = 15.0     # +/- from the tilt at start-up
    # Optionally give up on a target that never moves (a tree the detector likes). OFF by
    # default: a person standing still must stay tracked for as long as they are detected.
    static_timeout_s: float = 0.0    # target has not moved this long -> resume scanning (0 = never)
    static_ignore_s: float = 120.0   # ...and ignore that direction for this long

    @property
    def tilt_ready(self) -> bool:
        return self.tilt_enabled and self.tilt_view_sign != 0 and self.tilt_speed_deg_s > 0

    @staticmethod
    def load(**overrides) -> "FollowConfig":
        cfg = FollowConfig()
        if CALIB_FILE.exists():
            data = json.loads(CALIB_FILE.read_text())
            for k in ("hfov_deg", "view_sign", "tilt_view_sign", "tilt_speed_deg_s"):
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
    tilt_deg: Optional[float] = None   # tilt change, + = UP (relay 3)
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
        self.ignored_bearings: list = []         # (pan bearing deg, until) of things that never moved
        self._static_since = float("-inf")
        self._static_bearing: Optional[float] = None
        self._tilt_at_limit = False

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

    def bearing(self, cx: float, angle: float, zoom: float) -> float:
        """Pan angle (motor degrees) that would put picture column cx in the centre."""
        return angle + self.cfg.view_sign * (cx - self.cfg.frame_width / 2.0) / self.ppd(zoom)

    IGNORE_BEARING_DEG = 1.5

    def _drop_ignored(self, dets, angle: float, zoom: float, t: float):
        self.ignored_bearings = [b for b in self.ignored_bearings if t < b[1]]
        if not self.ignored_bearings:
            return dets
        return [d for d in dets
                if all(abs(self.bearing(self._centre(d)[0], angle, zoom) - b) > self.IGNORE_BEARING_DEG
                       for b, _ in self.ignored_bearings)]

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
               sweeping: Optional[int] = None, cands=None, cand_t: Optional[float] = None,
               tilt_angle: float = 0.0) -> Decision:
        """sweeping: +1/-1 while the motor is held on (sweep), else None.
        cands/cand_t: raw detections [(box, conf), ...] of the newest processed frame.
        tilt_angle: current tilt relative to start-up (+ = up)."""
        cfg, out = self.cfg, Decision()
        new_view = self.fresh(det_t, busy or sweeping is not None, idle_since) and det_t > self._last_det_t
        if new_view:
            self._last_det_t = det_t
            dets = self._drop_ignored(self._drop_overlay(dets or [], det_t), angle, zoom, det_t)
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
                if det_t - self.last_seen > cfg.lost_s:
                    self._static_bearing = None   # "not moving" only counts while watched
                self.last_seen = det_t
                if self.mode != FOLLOW:
                    self.mode = FOLLOW
                    self._static_bearing = None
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
            # never stay forever on something that does not move (tree, pole...)
            b = self.bearing(self.target_x, angle, zoom)
            if self._static_bearing is None or abs(b - self._static_bearing) > 0.5:
                self._static_bearing, self._static_since = b, det_t
            elif cfg.static_timeout_s and det_t - self._static_since > cfg.static_timeout_s:
                self.ignored_bearings.append((b, now + cfg.static_ignore_s))
                self.mode, self.target_x, self.target_box = SCAN, None, None
                self._static_bearing = None
                out.events.append(f"target at {b:+.1f} deg has not moved for {cfg.static_timeout_s:.0f}s: "
                                  f"ignoring that direction for {cfg.static_ignore_s:.0f}s, scanning")
                return out
            off_px = self.target_x - cfg.frame_width / 2.0
            if abs(off_px) <= cfg.deadband_frac * cfg.frame_width:
                out.tilt_deg = self._tilt(tilt_angle, zoom, out)   # centred sideways: check up/down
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
                out.tilt_deg = self._tilt(tilt_angle, zoom, out)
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

    def _tilt(self, tilt_angle: float, zoom: float, out: Decision) -> Optional[float]:
        """Tilt to keep the target vertically in view (only called while following,
        when no pan move is needed). Returns tilt degrees (+ = UP) or None."""
        cfg = self.cfg
        if not cfg.tilt_ready or self.target_box is None:
            return None
        x1, y1, x2, y2 = self.target_box
        if (y2 - y1) > 0.8 * cfg.frame_height:          # fills the picture: nothing to gain
            return None
        off_y = (y1 + y2) / 2.0 - cfg.frame_height / 2.0  # + = person low in the picture
        if abs(off_y) <= cfg.tilt_deadband_frac * cfg.frame_height:
            return None
        view_up = -cfg.tilt_gain * off_y / self.ppd(zoom)  # person low -> look down
        view_up = max(-cfg.tilt_max_deg, min(cfg.tilt_max_deg, view_up))
        if abs(view_up) < cfg.tilt_min_deg:
            view_up = cfg.tilt_min_deg * (1 if view_up > 0 else -1)
        deg = view_up * cfg.tilt_view_sign
        lim = cfg.tilt_limit_deg
        deg = max(-lim - tilt_angle, min(lim - tilt_angle, deg))
        at_limit = abs(deg) < cfg.tilt_min_deg
        if at_limit and not self._tilt_at_limit:
            out.events.append("at tilt limit: cannot follow further up/down")
        self._tilt_at_limit = at_limit
        return None if at_limit else deg

    def _sweep(self, now, angle, sweeping, dets, det_t, cands, cand_t, out: Decision) -> Decision:
        """Continuous scan: hold the motor to the end, reverse, repeat. Stop on a
        possible person (seen in cand_hits recent frames) and confirm it while still."""
        cfg = self.cfg
        if sweeping is None:
            remaining = (cfg.limit_deg - angle) if self.scan_dir > 0 else (angle + cfg.limit_deg)
            if remaining < cfg.end_tol_deg:
                self.scan_dir = -self.scan_dir
                out.events.append(f"sweep: {'right' if self.scan_dir < 0 else 'left'} end "
                                  f"({angle:+.1f} deg), reversing")
            out.sweep = self.scan_dir
            self._cand_times = []
            return out

        if cand_t is not None and cand_t > self._last_cand_t:
            self._last_cand_t = cand_t
            hits = [{"bbox": b} for b, c in (cands or []) if c >= cfg.cand_conf]
            hits = self._drop_ignored(self._drop_overlay(hits, cand_t), angle, 1.0, cand_t)
            if hits and cand_t >= self._ignore_until:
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
def shift_tracks(byte_tracker, dx: float, dy: float = 0.0) -> None:
    """Move every ByteTrack track by (dx, dy) pixels (known camera pan / tilt), so a
    person keeps the same ID after the motor turns instead of looking like a new one."""
    if not dx and not dy:
        return
    for s in list(getattr(byte_tracker, "tracked_stracks", [])) + \
             list(getattr(byte_tracker, "lost_stracks", [])):
        try:
            if getattr(s, "mean", None) is not None:
                s.mean[0] += dx
                s.mean[1] += dy
            if getattr(s, "_tlwh", None) is not None:
                s._tlwh[0] += dx
                s._tlwh[1] += dy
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
        self.tilt_angle = 0.0             # relative to start-up, + = up (time-based estimate)
        self.tilt_speed = 0.0             # deg/s, from calibration (0 = tilt unavailable)
        self.tilts = 0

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

    def tilt_move(self, deg: float) -> bool:
        """Tilt by deg (+ = UP) in the background. Needs a calibrated tilt speed."""
        if self.busy or self.paused or self.sweeping is not None or self.tilt_speed <= 0:
            return False
        self.busy = True
        threading.Thread(target=self._tilt_run, args=(deg,), daemon=True).start()
        return True

    def _tilt_run(self, deg: float) -> None:
        try:
            d = "up" if deg > 0 else "down"
            secs = abs(deg) / self.tilt_speed
            on = self.pan.tilt_pulse(d, secs) if self.pan else (time.sleep(secs) or secs)
            self.tilt_angle += (1 if deg > 0 else -1) * on * self.tilt_speed
            self.tilts += 1
        except Exception as exc:
            print(f"Motor error (tilt): {exc}", flush=True)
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
                    # tilt back to where it was at start-up
                    while abs(self.tilt_angle) > 0.3 and self.tilt_speed > 0:
                        secs = min(MAX_TILT_PULSE_S, abs(self.tilt_angle) / self.tilt_speed)
                        d = "down" if self.tilt_angle > 0 else "up"
                        on = self.pan.tilt_pulse(d, secs)
                        if on <= 0:
                            break
                        self.tilt_angle += (on if d == "up" else -on) * self.tilt_speed
            finally:
                self.pan.close()


# --------------------------------------------------------------------------- detector
class Detector:
    """PersonTracker in a background thread on the newest *valid* frame.

    Each frame is submitted with the motor angle at capture time. Before a frame
    is processed, every track is shifted by the picture shift that the motor
    caused since the previous processed frame, so a person keeps the same ID
    while the camera turns (sweeps and short moves alike)."""

    def __init__(self, tracker, is_valid, prep=None, px_per_motor_deg=None, px_per_tilt_deg=None):
        self.tracker = tracker
        self.prep = prep                   # e.g. blank the scope HUD before detection
        self.is_valid = is_valid           # f(capture_time) -> bool
        self.px_per_motor_deg = px_per_motor_deg   # f(zoom) -> picture px per motor deg (signed)
        self.px_per_tilt_deg = px_per_tilt_deg     # f(zoom) -> picture px per tilt deg (signed)
        self._prev_tilt = None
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

    def submit(self, frame, t_capture: float, angle: float = 0.0, tilt: float = 0.0) -> None:
        with self._lock:
            self._frame = (frame, t_capture, angle, tilt)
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
            frame, t_cap, angle, tilt = item
            zoom = self.tracker.zoom or 1
            dx = dy = 0.0
            if self._prev_angle is not None and self.px_per_motor_deg is not None:
                dx = -(angle - self._prev_angle) * self.px_per_motor_deg(zoom)   # turn right: slides left
            if self._prev_tilt is not None and self.px_per_tilt_deg is not None:
                dy = (tilt - self._prev_tilt) * self.px_per_tilt_deg(zoom)        # look up: slides down
            shift_tracks(self.tracker.tracker, dx, dy)
            self._prev_angle, self._prev_tilt = angle, tilt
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
    agree with the majority in both directions (within 8 px) are returned."""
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
    mdy = np.median([f[1] for f in found])
    return [f for f in found if abs(f[0] - mdx) <= 8 and abs(f[1] - mdy) <= 8]


def load_calibration() -> dict:
    try:
        return json.loads(CALIB_FILE.read_text()) if CALIB_FILE.exists() else {}
    except Exception:
        return {}


def calibrate(cap, motor: MotorWorker, pulse_deg: float = 1.0, tilt_s: float = 0.25) -> bool:
    """Measure, from the picture, which way and how far the view moves:
      pan:  RIGHT pulse_deg and back  -> view_sign, field of view
      tilt: UP for tilt_s seconds and back DOWN -> tilt_view_sign, tilt speed (deg/s)
    Results are merged into .follow_calib.json (a part that fails keeps its old values).
    Returns True if anything was saved."""
    def grab():
        for _ in range(8):                  # flush the capture buffer
            cap.read()
        frames = [cap.read()[1] for _ in range(5)]
        f = np.median(np.stack(frames), axis=0).astype(np.uint8)
        return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), f.shape[1]

    def wait():
        while motor.busy:
            time.sleep(0.02)
        time.sleep(0.6)

    def shift_of(a, b, what):
        # Template-match scene patches (the scope's fixed on-screen markings would pull a
        # whole-frame match towards "no shift", especially on low-detail scenes).
        s = measure_shift(a, b)
        if len(s) < 2:
            print(f"  {what}: could not measure the shift ({len(s)} patch(es) matched) - point the "
                  "camera at a scene with some detail (buildings, trees, horizon) and retry.")
            return None
        dx, dy = float(np.median([v[0] for v in s])), float(np.median([v[1] for v in s]))
        print(f"  {what}: picture shift dx={dx:+.1f}px dy={dy:+.1f}px ({len(s)} patches agree)")
        return dx, dy

    data = load_calibration()
    saved = False

    # --- pan ---
    a, w = grab()
    motor.move(pulse_deg)
    wait()
    b, _ = grab()
    r = shift_of(a, b, f"RIGHT {pulse_deg:.1f} deg")
    motor.move(-pulse_deg)
    wait()
    if r and abs(r[0]) >= 3:
        view_sign = 1 if r[0] < 0 else -1          # view turning right slides the content left
        data.update(view_sign=view_sign, hfov_deg=round(w / (abs(r[0]) / pulse_deg), 2))
        saved = True
        print(f"  -> motor RIGHT turns the view {'right' if view_sign > 0 else 'LEFT'}, "
              f"field of view {data['hfov_deg']:.2f} deg (spec 6.2)")
    elif r:
        print("  pan shift too small: did the motor move?")
    ppd = w / float(data.get("hfov_deg", 6.2))      # picture px per degree

    # --- tilt ---
    if motor.pan is not None:
        a, _ = grab()
        on_up = motor.pan.tilt_pulse("up", tilt_s)
        time.sleep(0.6)
        b, _ = grab()
        r = shift_of(a, b, f"UP {on_up:.2f} s")
        motor.pan.tilt_pulse("down", on_up)         # back to where it was
        time.sleep(0.3)
        if r and abs(r[1]) >= 3 and on_up > 0:
            # view turning up slides the content DOWN (dy > 0)
            data.update(tilt_view_sign=1 if r[1] > 0 else -1,
                        tilt_speed_deg_s=round(abs(r[1]) / ppd / on_up, 2))
            saved = True
            print(f"  -> relay UP turns the view {'up' if r[1] > 0 else 'DOWN'}, "
                  f"tilt speed {data['tilt_speed_deg_s']:.2f} deg/s")
        elif r:
            print("  tilt shift too small: did the motor move up?")
    if saved:
        data["measured"] = time.strftime("%Y-%m-%d %H:%M")
        CALIB_FILE.write_text(json.dumps(data))
        print(f"Saved -> {CALIB_FILE.name}: {data}")
    return saved


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Scan for people and follow them with the pan motor")
    ap.add_argument("--camera", default="auto",
                    help="camera number, or auto = find the scope's USB capture adapter (default)")
    ap.add_argument("--port", default="auto", help="Arduino COM port (default: find it)")
    ap.add_argument("--no-motor", action="store_true", help="simulate the motor (no serial)")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure pan + tilt direction/speed from the picture and exit")
    ap.add_argument("--no-auto-calibrate", action="store_true",
                    help="do not calibrate automatically when no calibration is saved")
    ap.add_argument("--no-tilt", action="store_true", help="never move up/down")
    ap.add_argument("--release-static", type=float, default=None, metavar="SECONDS",
                    help="give up on a target that has not moved at all for this long and scan on "
                         "(default: never - stay on a tracked person)")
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

    if str(a.camera).lower() == "auto":
        cam_index, cam_name, cap = find_camera()
    else:
        cam_index, cam_name = int(a.camera), f"camera {a.camera}"
        cap, _ = _open_camera(cam_index)
        if cap is None:
            raise SystemExit(f"Cannot open camera {a.camera} (is the scope plugged in? try "
                             "--camera auto or python usb_camera_viewer.py --list)")
    print(f"Camera: {cam_index} ({cam_name})")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    motor = MotorWorker(a.port, use_motor=not a.no_motor)
    if motor.pan is not None:
        print(f"Motor: {motor.pan.port}, pan {motor.angle:+.1f} deg")

    calib = load_calibration()
    need_calib = a.calibrate or (not a.no_auto_calibrate and motor.pan is not None and (
        "view_sign" not in calib or (not a.no_tilt and "tilt_speed_deg_s" not in calib)))
    if need_calib:
        print("Calibrating (moves RIGHT 1 deg and back, UP a little and back)...")
        try:
            ok, f = cap.read()
            if ok and is_no_signal(f):
                print("  no picture from the scope (blue No Signal screen): skipping calibration")
            else:
                calibrate(cap, motor)
        except Exception as exc:
            print(f"  calibration failed: {exc}")
        if a.calibrate:
            motor.close(return_to_center=False)
            cap.release()
            return

    cfg = FollowConfig.load(frame_width=width, frame_height=height, hfov_deg=a.hfov,
                            view_sign=-1 if a.reverse else None, scan_step_frac=a.scan_step,
                            dwell_s=a.dwell, settle_s=a.settle, scan_mode=a.scan_mode,
                            static_timeout_s=a.release_static)
    if a.no_tilt:
        cfg.tilt_enabled = False
    motor.tilt_speed = cfg.tilt_speed_deg_s if cfg.tilt_ready else 0.0
    ctrl = FollowController(cfg)
    scan_txt = ("continuous sweep end to end" if cfg.scan_mode == "sweep" else
                f"steps of {cfg.scan_step_frac * cfg.hfov_deg:.1f} deg, stop {cfg.settle_s + cfg.dwell_s:.1f} s")
    tilt_txt = (f"follows up/down at {cfg.tilt_speed_deg_s:.1f} deg/s (+/-{cfg.tilt_limit_deg:.0f} deg)"
                if cfg.tilt_ready else "OFF" + (" (not calibrated: run --calibrate)" if cfg.tilt_enabled else ""))
    print(f"Follow config: view {cfg.hfov_deg} deg, view_sign {cfg.view_sign:+d}, "
          f"limits +/-{cfg.limit_deg:.0f} deg, scan: {scan_txt}, tilt: {tilt_txt}")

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
    det = Detector(tracker, valid, prep, px_per_motor_deg=lambda z: cfg.view_sign * ctrl.ppd(z),
                   px_per_tilt_deg=lambda z: cfg.tilt_view_sign * ctrl.ppd(z))
    from usb_camera_viewer import Recorder
    recorder = Recorder()
    start_recording = a.record
    log_f = open(LOG_FILE, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(f"start: camera {cam_index} ({cam_name}), view {cfg.hfov_deg} deg, view_sign {cfg.view_sign:+d}, "
        f"pan {motor.angle:+.1f} deg, tilt {'on' if cfg.tilt_ready else 'off'}")
    win = "Person follow"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    last_sharp, no_signal, no_signal_since, last_status = None, False, 0.0, 0.0
    last_good, long_loss, dropouts = None, False, 0      # last non-blue frame; >3 s loss; count
    last_activity = time.time()            # last time the motor was moving / busy
    print("Keys: q=quit  space=pause motor  r=record on/off")
    t_start = time.time()
    try:
        while True:
            if a.duration and time.time() - t_start > a.duration:
                log(f"--duration {a.duration:g}s reached")
                break
            ok, frame = cap.read()
            if not ok:
                # cable pulled / adapter reset: stop the motor and keep trying to reopen
                motor.stop_sweep()
                log("camera read failed (cable unplugged?): motor stopped, reconnecting...")
                cap.release()
                cap, quit_now = None, False
                while cap is None and not quit_now:
                    quit_now = (cv2.waitKey(500) & 0xFF) in (ord("q"), 27)
                    if not quit_now:
                        cap, _ = _open_camera(cam_index)
                if quit_now:
                    break
                log("camera back")
                continue
            now = time.time()

            # The capture adapter shows a blue "No Signal" screen when the scope sends
            # nothing - this happens for a moment during motor steps. Short dropouts are
            # hidden (the last good picture stays on screen); only a long one is reported.
            blank = is_no_signal(frame)
            if blank != no_signal:
                if not blank and long_loss:
                    log(f"scope picture back after {now - no_signal_since:.1f} s: resuming")
                elif blank:
                    dropouts += 1
                no_signal, no_signal_since, long_loss = blank, now, False
            if not blank:
                last_good = frame
            if no_signal and not long_loss and now - no_signal_since > NO_SIGNAL_GRACE_S:
                long_loss = True
                log(f"NO SIGNAL from the scope for {NO_SIGNAL_GRACE_S:.0f} s"
                    + (": motor stopped until it returns" if motor.sweeping is not None else ""))
                motor.stop_sweep()                 # don't sweep blind

            if not no_signal:
                det.submit(frame, now, motor.angle, motor.tilt_angle)
                t_cap, dets, zoom, cands = det.result
                d = ctrl.update(now, motor.angle, motor.busy, motor.idle_since, dets, t_cap, zoom,
                                sweeping=motor.sweeping, cands=cands, cand_t=t_cap,
                                tilt_angle=motor.tilt_angle)
                for e in d.events:
                    log(e)
                if d.stop:
                    motor.stop_sweep()
                if d.sweep is not None and not motor.busy and not motor.paused:
                    if motor.sweep(d.sweep):
                        log(f"sweep {'RIGHT' if d.sweep > 0 else 'LEFT'} (motor) from {motor.angle:+.1f} deg")
                    else:
                        # refused (already at that end) or the Arduino did not answer:
                        # go the other way next time instead of asking again forever
                        ctrl.scan_dir = -d.sweep
                        log(f"sweep {'RIGHT' if d.sweep > 0 else 'LEFT'} refused at "
                            f"{motor.angle:+.1f} deg: reversing")
                if d.move_deg is not None:
                    motor.move(d.move_deg)
                elif d.tilt_deg is not None and motor.tilt_move(d.tilt_deg):
                    log(f"tilt {'UP' if d.tilt_deg > 0 else 'DOWN'} {abs(d.tilt_deg):.1f} deg "
                        f"(tilt now ~{motor.tilt_angle + d.tilt_deg:+.1f})")

                # Stall watchdog: while scanning the motor must be moving. If it has been
                # idle for 3 s (any reason), restart the sweep in the other direction.
                if motor.busy or motor.sweeping is not None or motor.paused or ctrl.mode != SCAN:
                    last_activity = now
                elif now - last_activity > 3.0:
                    ctrl.scan_dir = -ctrl.scan_dir
                    log(f"watchdog: scanning but motor idle for 3 s at {motor.angle:+.1f} deg: "
                        f"restarting scan {'RIGHT' if ctrl.scan_dir > 0 else 'LEFT'}")
                    if cfg.scan_mode == "sweep":
                        if motor.sweep(ctrl.scan_dir) or motor.sweep(-ctrl.scan_dir):
                            ctrl.scan_dir = motor.sweeping or ctrl.scan_dir
                    else:
                        step = cfg.scan_step_frac * cfg.hfov_deg
                        room = (cfg.limit_deg - motor.angle) if ctrl.scan_dir > 0 else (motor.angle + cfg.limit_deg)
                        if room < cfg.min_move_deg:
                            ctrl.scan_dir = -ctrl.scan_dir
                        motor.move(ctrl.scan_dir * max(step, cfg.min_move_deg))
                    last_activity = now
            else:
                dets = []
                last_activity = now

            # Show a sharp picture: while the motor turns (and settles) the picture
            # smears, so hold the last still frame instead.
            settled = valid(now)
            if no_signal:
                held = last_sharp if last_sharp is not None else last_good
                if held is not None:
                    shown = held.copy()                    # never show the blue screen
                else:                                      # no picture yet since start-up
                    shown = np.zeros_like(frame)
                    cv2.putText(shown, "waiting for the scope picture...", (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if long_loss:
                    cv2.putText(shown, "NO SIGNAL FROM SCOPE (showing last picture)", (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif settled or last_sharp is None:
                last_sharp = frame
                shown = frame.copy()
            else:
                shown = last_sharp.copy()
            sweep_dir = motor.sweeping
            draw_overlay(shown, ctrl, dets if (settled or ctrl.mode == FOLLOW) and not no_signal else [],
                         motor.angle, (f"SWEEP {'>>' if sweep_dir > 0 else '<<'}  " if sweep_dir else
                                       "MOVING  " if not settled or motor.busy else "")
                         + f"det {det.fps:.0f}fps" + ("  PAUSED" if motor.paused else ""))
            if abs(motor.tilt_angle) >= 0.1:
                cv2.putText(shown, f"tilt {motor.tilt_angle:+.1f} deg", (10, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            if start_recording:
                recorder.start((frame.shape[1], frame.shape[0]))
                start_recording = False
                log(f"recording to {recorder.out_path}")
            if recorder.active:
                clean = last_good if (no_signal and last_good is not None) else frame
                recorder.write(clean if a.record_clean else shown)
                secs = int(time.time() - recorder.started)
                cv2.circle(shown, (shown.shape[1] - 95, 20), 7, (0, 0, 255), -1)
                cv2.putText(shown, f"REC {secs // 60:02d}:{secs % 60:02d}", (shown.shape[1] - 82, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if now - last_status >= 10:
                last_status = now
                log(f"status: {ctrl.mode}, pan {motor.angle:+.1f} deg, people {len(dets)}, "
                    f"det {det.fps:.0f}fps, signal dropouts {dropouts}"
                    + (", NO SIGNAL" if long_loss else "")
                    + (", PAUSED" if motor.paused else ""))

            cv2.putText(shown, "q quit   space pause motor   r record on/off",
                        (10, shown.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow(win, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                motor.paused = not motor.paused
                if motor.paused:
                    motor.stop_sweep()
                log("motor paused" if motor.paused else "motor resumed")
            if key in (ord("r"), ord("R")):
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
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        log(f"stopped. sweeps {motor.sweeps}, moves {motor.moves}, tilts {motor.tilts}, "
            f"final pan {motor.angle:+.1f} deg, tilt {motor.tilt_angle:+.1f} deg")
        log_f.close()


if __name__ == "__main__":
    main()
