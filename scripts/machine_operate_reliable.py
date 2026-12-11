"""
Noise-tolerant arrow-key relay controller (replacement for machine_operate.py),
with pan position tracking shared with pan_control.py.

Why: motor/relay switching injects noise on the USB serial line, so a command
or its reply is sometimes corrupted. The original script sends each command
once and never checks, so one lost "off" leaves the motor running and a
corrupted "3on" can arrive as "3" (the firmware's TOGGLE command).

What this version does:
  * reads every Arduino reply ("Relay N ON/OFF") and tracks the CONFIRMED state
  * re-sends a relay's command until the Arduino confirms the wanted state
  * re-sends the full wanted state every 0.5 s anyway (self-healing)
  * detects an Arduino reset ("Ready" banner) and restores the state
  * interlock: never UP+DOWN or LEFT+RIGHT at the same time
  * tracks the pan angle while LEFT/RIGHT run and saves it to the same file
    as pan_control.py (scripts/.pan_state.json), so the position is never lost
  * pan limit: LEFT stops at -90 deg, RIGHT stops at +90 deg (180 total)
  * on startup, returns to the saved center automatically
  * sends "alloff" on exit, even on error/Ctrl+C

Keys: arrows = move (hold), ESC = quit.
    python scripts/machine_operate_reliable.py
    python scripts/machine_operate_reliable.py --no-auto-center
    python scripts/machine_operate_reliable.py --selftest     # no keyboard, LEFT/RIGHT only
"""

from __future__ import annotations

import argparse
import ctypes
import re
import threading
import time

import serial

from pan_control import LIMIT_DEG, RELAY, SPEED, find_port, load_angle, save_angle

PORT = "auto"           # Arduino COM port is found automatically; or pass --port COM6
BAUD = 9600

VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_ESC = 0x26, 0x28, 0x25, 0x27, 0x1B
# Measured wiring on the machine: 3 = UP, 1 = DOWN, 4 = LEFT, 2 = RIGHT
KEY_TO_RELAY = {VK_UP: 3, VK_DOWN: 1, VK_LEFT: RELAY["left"], VK_RIGHT: RELAY["right"]}

RETRY_AFTER = 0.12      # s without confirmation before re-sending
REFRESH_EVERY = 0.5     # s between full-state re-sends
SAVE_EVERY = 0.5        # s between position saves while moving
LOOP_DT = 0.02

ACK_RE = re.compile(r"Relay\s+([1-4])\s+(ON|OFF)")


class PanTracker:
    """Integrates the pan angle from the time the LEFT/RIGHT relays are ON."""

    def __init__(self):
        self.angle = load_angle()
        self._last = time.time()
        self._last_save = 0.0
        self._dirty = False

    def update(self, confirmed: dict[int, bool | None]) -> None:
        now = time.time()
        dt, self._last = now - self._last, now
        if confirmed.get(RELAY["left"]):
            self.angle -= dt * SPEED["left"]
            self._dirty = True
        if confirmed.get(RELAY["right"]):
            self.angle += dt * SPEED["right"]
            self._dirty = True
        if self._dirty and now - self._last_save >= SAVE_EVERY:
            self.save()

    def save(self) -> None:
        save_angle(self.angle)
        self._last_save = time.time()
        self._dirty = False


class RelayLink:
    def __init__(self, port: str, baud: int, verbose: bool = True):
        self.verbose = verbose
        port = find_port(port)
        print(f"Arduino on {port}", flush=True)
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.lock = threading.Lock()
        self.confirmed = {r: None for r in (1, 2, 3, 4)}   # None = unknown
        self.wanted = {r: False for r in (1, 2, 3, 4)}
        self.last_sent = {r: 0.0 for r in (1, 2, 3, 4)}
        self.last_refresh = 0.0
        self.stats = {"sent": 0, "retries": 0, "garbled": 0, "resets": 0}
        self.pan = PanTracker()
        self._limit_msg = None
        self._stop = threading.Event()
        time.sleep(2.2)  # Arduino resets when the port opens
        self.ser.reset_input_buffer()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._write("alloff")

    # --- serial I/O ------------------------------------------------------
    def _write(self, cmd: str) -> None:
        with self.lock:
            self.ser.write((cmd + "\n").encode())
            self.ser.flush()
        self.stats["sent"] += 1

    def _read_loop(self) -> None:
        buf = b""
        while not self._stop.is_set():
            try:
                buf += self.ser.read(self.ser.in_waiting or 1)
            except serial.SerialException:
                break
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                m = ACK_RE.search(line)
                if m:
                    self.confirmed[int(m.group(1))] = m.group(2) == "ON"
                elif "Ready" in line:
                    self.stats["resets"] += 1
                    print("! Arduino reset detected - restoring state", flush=True)
                    self.confirmed = {r: False for r in (1, 2, 3, 4)}
                    self.last_refresh = 0.0
                elif "Commands" not in line:
                    self.stats["garbled"] += 1
                    if self.verbose:
                        print(f"  (ignored noisy reply: {line!r})", flush=True)

    # --- state sync --------------------------------------------------------
    def set_wanted(self, wanted: dict[int, bool]) -> None:
        w = dict(wanted)
        for a, b in ((3, 1), (RELAY["left"], RELAY["right"])):   # interlock
            if w.get(a) and w.get(b):
                w[a] = w[b] = False
        # 180 deg pan limit
        msg = None
        if w.get(RELAY["left"]) and self.pan.angle <= -LIMIT_DEG:
            w[RELAY["left"]] = False
            msg = f"LIMIT: full left ({-LIMIT_DEG:.0f} deg) reached"
        if w.get(RELAY["right"]) and self.pan.angle >= LIMIT_DEG:
            w[RELAY["right"]] = False
            msg = f"LIMIT: full right (+{LIMIT_DEG:.0f} deg) reached"
        if msg and msg != self._limit_msg:
            print(msg, flush=True)
        self._limit_msg = msg
        for r in (1, 2, 3, 4):
            if w.get(r, False) != self.wanted[r]:
                self.wanted[r] = w.get(r, False)
                self.last_sent[r] = 0.0         # changed -> send now
                if self.verbose:
                    print(f"{'ON ' if self.wanted[r] else 'OFF'} relay {r}"
                          f"   (pan {self.pan.angle:+.1f} deg)", flush=True)

    def tick(self) -> None:
        self.pan.update(self.confirmed)
        now = time.time()
        refresh = now - self.last_refresh >= REFRESH_EVERY
        # turn OFFs first so opposite relays never overlap
        order = sorted((1, 2, 3, 4), key=lambda r: self.wanted[r])
        for r in order:
            want = self.wanted[r]
            mismatch = self.confirmed[r] != want
            if (mismatch and now - self.last_sent[r] >= RETRY_AFTER) or refresh:
                if mismatch and self.last_sent[r] != 0.0:
                    self.stats["retries"] += 1
                self._write(f"{r}{'on' if want else 'off'}")
                self.last_sent[r] = now
        if refresh:
            self.last_refresh = now

    def in_sync(self) -> bool:
        return all(self.confirmed[r] == self.wanted[r] for r in (1, 2, 3, 4))

    def wait_sync(self, timeout: float = 2.0) -> bool:
        t0 = time.time()
        while not self.in_sync() and time.time() - t0 < timeout:
            self.tick(); time.sleep(LOOP_DT)
        return self.in_sync()

    def pan_to(self, target: float) -> None:
        """Drive LEFT/RIGHT until the tracked angle reaches `target`."""
        target = max(-LIMIT_DEG, min(LIMIT_DEG, target))
        delta = target - self.pan.angle
        if abs(delta) < 0.5:
            return
        direction = "right" if delta > 0 else "left"
        relay = RELAY[direction]
        expected = abs(delta) / SPEED[direction]
        print(f"Pan {direction.upper()} {abs(delta):.1f} deg to {target:+.1f} "
              f"(~{expected:.1f}s)", flush=True)
        self.set_wanted({relay: True})
        deadline = time.time() + expected * 1.5 + 2.0     # safety stop
        while time.time() < deadline:
            self.tick()
            if (direction == "right" and self.pan.angle >= target) or \
               (direction == "left" and self.pan.angle <= target):
                break
            time.sleep(LOOP_DT / 2)
        self.set_wanted({relay: False})
        self.wait_sync()
        self.pan.save()

    def close(self) -> None:
        try:
            for _ in range(3):              # make sure everything is OFF
                self._write("alloff")
                time.sleep(0.15)
                if all(v is False for v in self.confirmed.values()):
                    break
        finally:
            self._stop.set()
            self._reader.join(timeout=0.5)
            self.pan.update(self.confirmed)
            self.pan.save()
            self.ser.close()


def return_to_center(link: RelayLink) -> None:
    a = link.pan.angle
    if abs(a) < 0.5:
        print(f"Saved position {a:+.1f} deg: already centered", flush=True)
        return
    print(f"Saved position {a:+.1f} deg: returning to center", flush=True)
    link.pan_to(0.0)
    print(f"Centered (pan {link.pan.angle:+.1f} deg)", flush=True)


def run_keyboard(link: RelayLink) -> None:
    user32 = ctypes.windll.user32
    pressed = lambda vk: (user32.GetAsyncKeyState(vk) & 0x8000) != 0
    print("Ready! Hold an arrow key to move, release to stop. ESC to exit.", flush=True)
    while not pressed(VK_ESC):
        link.set_wanted({relay: pressed(vk) for vk, relay in KEY_TO_RELAY.items()})
        link.tick()
        time.sleep(LOOP_DT)


def run_selftest(link: RelayLink, cycles: int, hold: float) -> None:
    """Simulated key presses: LEFT/RIGHT only, equal time each way (net ~0)."""
    print(f"Self-test: {cycles} x (LEFT {hold}s, RIGHT {hold}s), no UP/DOWN\n", flush=True)
    worst_sync = 0.0
    for _ in range(cycles):
        for relay in (RELAY["left"], RELAY["right"]):
            for want in (True, False):
                link.set_wanted({relay: want})
                t0 = time.time()
                ok = link.wait_sync()
                worst_sync = max(worst_sync, time.time() - t0)
                if not ok:
                    print(f"  FAILED to reach relay {relay} {'ON' if want else 'OFF'}", flush=True)
                end = time.time() + (hold if want else 0.15)
                while time.time() < end:
                    link.tick(); time.sleep(LOOP_DT)
    print(f"\nAll targets confirmed. Slowest confirmation: {worst_sync*1000:.0f} ms", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cycles", type=int, default=25)
    ap.add_argument("--hold", type=float, default=0.15)
    ap.add_argument("--no-auto-center", action="store_true",
                    help="do not return to the saved center on startup")
    a = ap.parse_args()

    link = RelayLink(a.port, BAUD, verbose=not a.selftest)
    try:
        if not a.no_auto_center:
            return_to_center(link)
        if a.selftest:
            run_selftest(link, a.cycles, a.hold)
            return_to_center(link)
        else:
            run_keyboard(link)
    finally:
        link.close()
        s = link.stats
        print(f"Stopped at pan {link.pan.angle:+.1f} deg (saved). sent={s['sent']} "
              f"retries={s['retries']} noisy_replies={s['garbled']} "
              f"arduino_resets={s['resets']}", flush=True)


if __name__ == "__main__":
    main()
