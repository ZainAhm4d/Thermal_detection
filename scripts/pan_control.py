"""
Pan (LEFT/RIGHT only) control of the motor through the Arduino relay board,
limited to 180 degrees total travel: -90 (full left) .. +90 (full right).

Verified on the machine 2026-12-11 (full 180 sweep checked on video).

Relay wiring (measured on the machine):
    relay 2 = LEFT     relay 4 = RIGHT     (relay 3 = UP, relay 1 = DOWN)
The command line only pans (relays 2 and 4). tilt_pulse() (relays 3/1) is used
by person_follow.py only while following a person who leaves the picture up/down.

Speed (measured from video):  LEFT 9.5 deg/s,  RIGHT 9.0 deg/s
There is no position sensor: the angle is estimated from run time and saved
in scripts/.pan_state.json after every move. machine_operate_reliable.py
(arrow keys) saves to the same file, so both always agree on the position.
On startup the motor automatically returns to the saved center (angle 0)
unless --no-auto-center is given. If the real position ever looks off
(moved by hand, other software, drift), point the camera to center by hand
and run --set-center once.

Every relay command is confirmed by the Arduino's reply and re-sent if the
reply is missing/garbled (motor noise can corrupt the serial line). An OFF is
retried (with alloff in between) until confirmed, so a lost OFF can never leave
the motor running. alloff is also sent on any exit (Ctrl+C, closing the window).

Usage:
    python scripts/pan_control.py --set-center     # camera is at center now -> save as 0 deg
    python scripts/pan_control.py --center         # go back to the saved center
    python scripts/pan_control.py --sweep          # full 180: left 90, right 180, center
    python scripts/pan_control.py --left 30        # pan left 30 deg (stops at -90)
    python scripts/pan_control.py --right 45       # pan right 45 deg (stops at +90)
    python scripts/pan_control.py --goto -60       # absolute angle
    python scripts/pan_control.py --status         # show estimated angle
    python scripts/pan_control.py --sweep --dry-run   # simulate, no motor

From code:
    from pan_control import PanController
    with PanController() as pan:          # Arduino port found automatically
        pan.goto(-45); pan.right(20)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import serial

DEFAULT_PORT = "auto"                    # find the Arduino (CH340 USB-serial) by itself
DEFAULT_BAUD = 9600

RELAY = {"left": 2, "right": 4}          # wiring (front of motor confirmed 2026-12-11); up (3) / down (1) never used
SPEED = {"left": 9.5, "right": 9.0}      # deg/s, measured from video (relay 2: 9.5, relay 4: 9.0)
LIMIT_DEG = 90.0                         # +/-90 deg => 180 deg total travel
MIN_PULSE_S = 0.05                       # ignore moves shorter than this
# "At the end" rules, shared with person_follow so the two can never disagree (a
# mismatch here left the sweep parked at one end: the controller asked to continue,
# the motor refused because it was "too close", and nobody reversed):
STOP_MARGIN_S = 0.05                     # watchdog stops this early (~0.45 deg): OFF takes ~50 ms
START_MIN_REMAINING_DEG = 0.3            # start() refuses only when truly at the end
END_TOL_DEG = 1.0                        # a sweep counts as "at the end" within this -> reverse
TILT_RELAY = {"up": 3, "down": 1}        # measured: relay 3 = UP, relay 1 = DOWN
MAX_TILT_PULSE_S = 1.0                   # safety cap for a single tilt move
STATE_FILE = Path(__file__).with_name(".pan_state.json")


# --- Arduino port -----------------------------------------------------------
def find_port(port: str = "auto") -> str:
    """Return `port`, or with "auto" the Arduino's COM port (its number changes
    when it is plugged into a different USB socket)."""
    if port and port.lower() != "auto":
        return port
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:
        text = f"{p.description} {p.manufacturer or ''}".lower()
        if p.vid in (0x1A86, 0x2341, 0x2A03) or "ch340" in text or "arduino" in text:
            return p.device
    raise SystemExit("Arduino not found. Is the relay board's USB cable plugged in? Ports seen: "
                     + (", ".join(f"{p.device} ({p.description})" for p in ports) or "none"))


# --- emergency stop -----------------------------------------------------------
_EMERGENCY_PORTS: list = []


def _emergency_alloff() -> None:
    """Switch every relay off on ANY exit: normal end, error, Ctrl+C, or the console
    window being closed. Without this a relay held on for a sweep stays on and the
    motor keeps turning after the program is gone."""
    for ser in list(_EMERGENCY_PORTS):
        try:
            if ser.is_open:
                ser.write(b"alloff\n")
                ser.flush()
        except Exception:
            pass


def _register_emergency_stop(ser) -> None:
    if not _EMERGENCY_PORTS:
        import atexit

        atexit.register(_emergency_alloff)
        if sys.platform == "win32":
            import ctypes

            handler_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

            def _on_console_event(_event):            # Ctrl+C, Ctrl+Break, window closed, logoff
                _emergency_alloff()
                return 0                                # let Python / Windows carry on

            global _CONSOLE_HANDLER                     # keep a reference (no garbage collection)
            _CONSOLE_HANDLER = handler_type(_on_console_event)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(_CONSOLE_HANDLER, True)
    _EMERGENCY_PORTS.append(ser)


# --- shared position store (also used by machine_operate_reliable.py) ------
def load_angle() -> float:
    """Last saved pan angle (0 = center). 0 if nothing saved yet."""
    try:
        return float(json.loads(STATE_FILE.read_text())["angle"])
    except Exception:
        return 0.0


def save_angle(angle: float) -> None:
    """Save atomically so a crash/power cut never leaves a half-written file."""
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"angle": round(angle, 2), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}))
    tmp.replace(STATE_FILE)


class PanController:
    def __init__(self, port=DEFAULT_PORT, baud=DEFAULT_BAUD, speed=None,
                 limit_deg=LIMIT_DEG, dry_run=False, verbose=True, auto_center=True):
        self.speed = dict(speed or SPEED)
        if min(self.speed.values()) <= 0:
            raise ValueError("speeds must be > 0")
        self.limit = abs(limit_deg)
        self.dry_run = dry_run
        self.verbose = verbose
        self.angle = self._load_angle()
        self.ser = None
        self.port = None
        # continuous ("hold") movement state, see start()/stop()
        self._lock = threading.RLock()
        self.moving = None             # None, "left" or "right"
        self._t_on = 0.0
        self._a0 = 0.0
        if not dry_run:
            port = self.port = find_port(port)
            if verbose:
                print(f"  Arduino on {port}", flush=True)
            self.ser = serial.Serial(port, baud, timeout=0.1)
            time.sleep(2)  # Arduino resets when the port opens
            self.ser.reset_input_buffer()
            _register_emergency_stop(self.ser)
        self._send("alloff")
        if auto_center:
            self.return_to_center()

    # --- continuous movement (hold the relay until stop() or the limit) ----------

    def live_angle(self) -> float:
        """Current angle, also while a continuous move is running."""
        with self._lock:
            if not self.moving:
                return self.angle
            sign = 1 if self.moving == "right" else -1
            return self._a0 + sign * (time.time() - self._t_on) * self.speed[self.moving]

    def start(self, direction: str) -> bool:
        """Hold LEFT/RIGHT on until stop() is called; a watchdog stops it at the limit.
        Returns False if already at that end."""
        with self._lock:
            if self.moving == direction:
                return True
            if self.moving:
                self.stop()
            if self.remaining(direction) < START_MIN_REMAINING_DEG:
                return False                                   # already at that end
            relay = RELAY[direction]
            t0 = time.time()
            if not self._send_confirmed(f"{relay}on", f"Relay {relay} ON"):
                self._ensure_off(relay)
                raise RuntimeError(f"Arduino did not confirm relay {relay} ON")
            self.moving, self._t_on, self._a0 = direction, t0, self.angle
        threading.Thread(target=self._watchdog, args=(direction, t0), daemon=True).start()
        return True

    def stop(self) -> float:
        """Stop a continuous move; returns (and saves) the new angle."""
        with self._lock:
            if not self.moving:
                return self.angle
            direction, relay = self.moving, RELAY[self.moving]
            elapsed = time.time() - self._t_on                 # ON time up to the OFF write
            self._ensure_off(relay)
            sign = 1 if direction == "right" else -1
            self.angle = self._a0 + sign * elapsed * self.speed[direction]
            self.moving = None
            self._save_angle()
            return self.angle

    def remaining(self, direction: str) -> float:
        """Degrees left before the limit in `direction` (from the live angle)."""
        a = self.live_angle()
        return (self.limit - a) if direction == "right" else (a + self.limit)

    def _watchdog(self, direction: str, t_on: float) -> None:
        margin = self.speed[direction] * STOP_MARGIN_S
        # hard cap: never hold longer than a full 180 deg sweep + 3 s, whatever the estimate
        max_on = 2 * self.limit / self.speed[direction] + 3.0
        while True:
            with self._lock:
                if self.moving != direction or self._t_on != t_on:
                    return                                     # stopped / restarted elsewhere
                over_time = time.time() - t_on > max_on
                if self.remaining(direction) <= margin or over_time:
                    self.stop()
                    if self.verbose or over_time:
                        print(f"  {'Max run time' if over_time else 'Limit'} reached: stopped at "
                              f"{self.angle:+.1f} deg", flush=True)
                    return
            time.sleep(0.005)

    def correct_angle(self, delta: float) -> None:
        """Shift the position estimate by delta deg (e.g. from a camera landmark)."""
        with self._lock:
            self.angle += delta
            self._a0 += delta
            if not self.moving:
                self._save_angle()

    # --- tilt (up/down): short confirmed pulses, no position kept here ----------
    def tilt_pulse(self, direction: str, seconds: float) -> float:
        """Hold UP/DOWN for `seconds` (capped). Returns the real ON time."""
        relay = TILT_RELAY[direction]
        seconds = max(0.0, min(MAX_TILT_PULSE_S, seconds))
        if seconds < MIN_PULSE_S:
            return 0.0
        with self._lock:
            if self.moving:
                self.stop()
            t0 = time.time()
            try:
                if not self._send_confirmed(f"{relay}on", f"Relay {relay} ON"):
                    raise RuntimeError(f"Arduino did not confirm relay {relay} ON")
                if not self.dry_run:
                    time.sleep(max(0.0, seconds - (time.time() - t0)))
            finally:
                elapsed = seconds if self.dry_run else time.time() - t0
                self._ensure_off(relay)
        return elapsed

    def return_to_center(self) -> None:
        """Drive back to the saved center (angle 0) if we are not already there."""
        if abs(self.angle) < 0.5:
            if self.verbose:
                print(f"  Saved position {self.angle:+.1f} deg: already centered", flush=True)
            return
        if self.verbose:
            print(f"  Saved position {self.angle:+.1f} deg: returning to center", flush=True)
        self.goto(0.0)

    # --- persistence -------------------------------------------------------
    def _load_angle(self) -> float:
        return load_angle()

    def _save_angle(self) -> None:
        if not self.dry_run:                 # a simulation must not move the real position
            save_angle(self.angle)

    # --- serial ------------------------------------------------------------
    def _send(self, cmd: str) -> str:
        if self.dry_run:
            if self.verbose:
                print(f"  [dry-run] {cmd}", flush=True)
            return ""
        self.ser.write((cmd + "\n").encode())
        self.ser.flush()
        buf, deadline, quiet = b"", time.time() + 0.5, time.time()
        while time.time() < deadline:
            n = self.ser.in_waiting
            if n:
                buf += self.ser.read(n)
                quiet = time.time()
            elif buf and time.time() - quiet > 0.06:
                break
            time.sleep(0.01)
        reply = " | ".join(l.strip() for l in buf.decode(errors="ignore").splitlines() if l.strip())
        if self.verbose:
            print(f"  Sent: {cmd:<7} Arduino: {reply}", flush=True)
        return reply

    def _send_confirmed(self, cmd: str, expect: str, tries: int = 6) -> bool:
        """Send until the Arduino acknowledges `expect` (noise-tolerant)."""
        if self.dry_run:
            self._send(cmd)
            return True
        for attempt in range(tries):
            if expect in self._send(cmd):
                return True
            if self.verbose:
                print(f"  ! no clean ack for {cmd} (attempt {attempt + 1}), retrying", flush=True)
        return False

    def _ensure_off(self, relay: int) -> bool:
        """Turn a relay OFF and do not give up until the Arduino confirms it.

        Motor switching noise can garble a command or its reply. A lost OFF used
        to leave the motor running at one end while the program believed it had
        stopped. "N off" is always answered with "Relay N OFF" (also when already
        off), so keep sending it - with alloff in between - until it is confirmed."""
        if self.dry_run:
            self._send(f"{relay}off")
            return True
        deadline = time.time() + 5.0
        while True:
            if self._send_confirmed(f"{relay}off", f"Relay {relay} OFF", tries=3):
                return True
            if time.time() > deadline:
                print(f"  !!! relay {relay} OFF NOT CONFIRMED - check the motor / USB cable", flush=True)
                return False
            self._send("alloff")
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass

    # --- motion ------------------------------------------------------------
    def _run(self, direction: str, seconds: float) -> None:
        relay = RELAY[direction]
        t0 = time.time()  # relay ON time runs from "on" write to "off" write
        try:
            if not self._send_confirmed(f"{relay}on", f"Relay {relay} ON"):
                raise RuntimeError(f"Arduino did not confirm relay {relay} ON")
            if not self.dry_run:
                time.sleep(max(0.0, seconds - (time.time() - t0)))
        finally:
            elapsed = seconds if self.dry_run else time.time() - t0
            self._ensure_off(relay)
            sign = -1 if direction == "left" else 1
            self.angle += sign * elapsed * self.speed[direction]
            self._save_angle()

    def goto(self, target_deg: float) -> float:
        """Pan to an absolute angle (clamped to +/- limit). Returns new angle."""
        if self.moving:
            self.stop()
        target = max(-self.limit, min(self.limit, target_deg))
        if target != target_deg and self.verbose:
            print(f"  LIMIT: requested {target_deg:+.1f} deg, clamped to {target:+.1f} deg", flush=True)
        delta = target - self.angle
        direction = "right" if delta > 0 else "left"
        seconds = abs(delta) / self.speed[direction]
        if seconds < MIN_PULSE_S:
            if self.verbose:
                print(f"  Already at {self.angle:+.1f} deg (no move)", flush=True)
            return self.angle
        if self.verbose:
            print(f"  Pan {direction.upper()} {abs(delta):.1f} deg ({seconds:.2f}s): "
                  f"{self.angle:+.1f} -> {target:+.1f}", flush=True)
        self._run(direction, seconds)
        # snap to target to avoid drift from sleep jitter in the estimate
        if abs(self.angle - target) < 1.0:
            self.angle = target
            self._save_angle()
        return self.angle

    def left(self, deg: float) -> float:
        return self.goto(self.angle - abs(deg))

    def right(self, deg: float) -> float:
        return self.goto(self.angle + abs(deg))

    def set_center(self) -> None:
        self.angle = 0.0
        self._save_angle()

    def close(self) -> None:
        try:
            if self.moving:
                self.stop()
            self._send("alloff")
        finally:
            if self.ser:
                self.ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_sweep(p: PanController, countdown: int = 5, pause: float = 3.0) -> None:
    """Full 180 deg test: center -> full left -> full right -> center."""
    print(f"Full 180 sweep (speed L={p.speed['left']} R={p.speed['right']} deg/s, "
          f"limits +/-{p.limit:.0f} deg, start {p.angle:+.1f} deg)", flush=True)
    for i in range(countdown, 0, -1):
        print(f"starting in {i}...", flush=True)
        time.sleep(1)
    t0 = time.time()
    for name, target in [("FULL LEFT", -p.limit), ("FULL RIGHT (180 sweep)", p.limit),
                         ("back to CENTER", 0.0)]:
        print(f"[t={time.time() - t0:5.1f}s] --- {name} ---", flush=True)
        p.goto(target)
        print(f"[t={time.time() - t0:5.1f}s] angle {p.angle:+.1f} deg\n", flush=True)
        if target != 0.0:
            time.sleep(pause)
    print("Sweep complete.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Left/right pan control, limited to 180 deg")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--speed-left", type=float, default=SPEED["left"], help="deg/s turning left")
    ap.add_argument("--speed-right", type=float, default=SPEED["right"], help="deg/s turning right")
    ap.add_argument("--countdown", type=int, default=5, help="seconds before --sweep starts")
    ap.add_argument("--dry-run", action="store_true", help="simulate, no serial / motor")
    ap.add_argument("--no-auto-center", action="store_true",
                    help="do not return to the saved center on startup")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--center", action="store_true", help="return to the saved center")
    g.add_argument("--sweep", action="store_true", help="full 180: left 90, right 180, center")
    g.add_argument("--left", type=float, metavar="DEG")
    g.add_argument("--right", type=float, metavar="DEG")
    g.add_argument("--goto", type=float, metavar="DEG")
    g.add_argument("--set-center", action="store_true")
    g.add_argument("--status", action="store_true")
    a = ap.parse_args()

    if a.status:
        angle = json.loads(STATE_FILE.read_text())["angle"] if STATE_FILE.exists() else 0.0
        print(f"Estimated pan angle: {angle:+.1f} deg (limits +/-{LIMIT_DEG:.0f})")
        return

    speed = {"left": a.speed_left, "right": a.speed_right}
    # --set-center means "the camera IS at center now" -> never move first
    auto_center = not (a.set_center or a.no_auto_center)
    with PanController(a.port, speed=speed, dry_run=a.dry_run, auto_center=auto_center) as p:
        if a.set_center:
            p.set_center()
            print("Center set: angle = 0 deg")
        elif a.center:
            p.return_to_center()
        elif a.sweep:
            run_sweep(p, countdown=0 if a.dry_run else a.countdown)
        elif a.left is not None:
            p.left(a.left)
        elif a.right is not None:
            p.right(a.right)
        elif a.goto is not None:
            p.goto(a.goto)
        print(f"Estimated angle: {p.angle:+.1f} deg")


if __name__ == "__main__":
    main()
