"""Pan/tilt mount control: scan, follow a confirmed person, yield to the operator.

Designed for the one-post setup in "One-Post Thermal Sight AI - AI Hardware and
Remote-Frequency Control": the mount is steered by replaying the existing
remote's fixed radio codes, so

  * commands are button presses of a chosen duration (no speed control: the
    motor turns at one fixed speed, roughly 6-9 deg/s);
  * there is NO position feedback. The mount's bearing is estimated from the
    picture itself -- the camera-motion estimate says how far the view moved,
    and the sight's field of view converts pixels to degrees -- and re-zeroed
    at the end stops. It drifts slowly; it is not a survey-grade bearing;
  * the operator's own remote must always win.

The hardware is behind ``MountTransport``. ``NullTransport`` logs only;
``RpiRfTransport`` is a thin adapter for 433/315 MHz fixed-code transmitters
via the ``rpi-rf`` library. It has NOT been tested on hardware: codes, pulse
length and protocol must come from recording the real remote (an RTL-SDR, as
in the costing document), and local radio rules must allow transmitting.

Everything else is pure logic, driven by ``MountController.update`` once per
analysed frame, and is unit-tested against a simulated mount.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger(__name__)


class MountCommand(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


class MountMode(str, Enum):
    IDLE = "idle"                 # control disabled
    SCAN = "scan"                 # sweeping the arc, nobody confirmed
    FOLLOW = "follow"             # keeping a confirmed person centred
    OPERATOR = "operator"         # operator's remote heard: hands off


class MountTransport(Protocol):
    def press(self, command: MountCommand, duration_s: float) -> None:
        """Hold the button for ``duration_s``. Must not block the caller."""


class NullTransport:
    """No hardware: records what would have been sent."""

    def __init__(self) -> None:
        self.sent: List[Tuple[MountCommand, float]] = []

    def press(self, command: MountCommand, duration_s: float) -> None:
        self.sent.append((command, duration_s))
        logger.debug("mount press %s %.2fs (no transport)", command.value, duration_s)


class RpiRfTransport:   # pragma: no cover - needs radio hardware
    """Fixed-code 433/315 MHz transmitter via ``rpi-rf`` (untested on hardware).

    ``codes`` maps each command to the decimal code recorded from the remote;
    ``pulse_us`` and ``protocol`` likewise come from that recording. A press
    of ``duration_s`` is sent as repeated code frames for that long.
    """

    def __init__(self, gpio: int, codes: Dict[str, int], pulse_us: int, protocol: int = 1,
                 frame_s: float = 0.05):
        import threading

        from rpi_rf import RFDevice  # type: ignore

        self._dev = RFDevice(gpio)
        self._dev.enable_tx()
        self._codes, self._pulse, self._proto, self._frame = codes, pulse_us, protocol, frame_s
        self._lock = threading.Lock()
        self._threading = threading

    def press(self, command: MountCommand, duration_s: float) -> None:
        code = self._codes.get(command.value)
        if code is None:
            logger.warning("no radio code recorded for %s", command.value)
            return
        n = max(1, int(round(duration_s / self._frame)))

        def _send() -> None:
            with self._lock:
                for _ in range(n):
                    self._dev.tx_code(code, self._proto, self._pulse)

        self._threading.Thread(target=_send, daemon=True).start()


@dataclass
class MountConfig:
    enabled: bool = True
    frame_width_px: int = 640
    frame_height_px: int = 480
    hfov_deg: float = 6.2                 # SKUA-LR at 1x zoom
    vfov_deg: float = 4.6
    mount_speed_deg_s: float = 7.5        # fixed motor speed; measure on site
    # --- scan ---
    scan_enabled: bool = True
    arc_left_deg: float = -45.0           # relative to the bearing at start-up
    arc_right_deg: float = 45.0
    scan_step_s: float = 0.6              # press length per scan step (~4.5 deg)
    scan_dwell_s: float = 3.0             # still time at each stop, for detection
    # --- follow ---
    follow_deadband_frac: float = 0.15    # of frame width from centre: leave alone
    follow_min_press_s: float = 0.10
    follow_max_press_s: float = 0.20      # small steps; the picture smears while moving
    follow_tilt: bool = False             # only if the remote can tilt
    settle_s: float = 0.6                 # wait after a press before judging again
    lost_s: float = 4.0                   # target gone this long -> back to scanning
    # --- safety ---
    operator_hold_s: float = 60.0         # hands off after the operator's remote
    command_grace_s: float = 1.0          # motion this long after a press is ours
    uncommanded_min_deg_s: float = 0.5    # slower drift is not reported


@dataclass
class MountStatus:
    mode: MountMode
    bearing_deg: float                    # estimated pan angle (drifts; see module doc)
    tilt_deg: float
    target_id: Optional[int] = None
    last_command: Optional[str] = None
    uncommanded_motion: bool = False      # picture moving with no command sent
    events: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode.value, "bearing_deg": round(self.bearing_deg, 2),
                "tilt_deg": round(self.tilt_deg, 2), "target_id": self.target_id,
                "last_command": self.last_command,
                "uncommanded_motion": self.uncommanded_motion, "events": list(self.events)}


class BearingEstimator:
    """Pan/tilt angle from accumulated camera motion (no angle sensor).

    The camera-motion estimate gives the content shift ``dx`` per frame. When
    the mount turns right the content slides left, so the bearing changes by
    ``-dx / px_per_deg``. Digital zoom multiplies px_per_deg.
    """

    def __init__(self, cfg: MountConfig):
        self.cfg = cfg
        self.bearing = 0.0
        self.tilt = 0.0
        self.zoom = 1.0

    @property
    def px_per_deg(self) -> float:
        return self.cfg.frame_width_px / self.cfg.hfov_deg * self.zoom

    def update(self, dx: float, dy: float, scale: float = 1.0, reliable: bool = True) -> None:
        if not reliable:
            return
        self.zoom *= scale
        ppd = self.px_per_deg
        self.bearing += -dx / ppd
        self.tilt += dy / (self.cfg.frame_height_px / self.cfg.vfov_deg * self.zoom)

    def set_bearing(self, deg: float) -> None:
        """Re-zero, e.g. at a known end stop or landmark."""
        self.bearing = deg


class MountController:
    """Decides presses from detections and camera motion. One call per frame."""

    def __init__(self, transport: Optional[MountTransport] = None,
                 config: Optional[MountConfig] = None):
        self.cfg = config or MountConfig()
        self.transport = transport or NullTransport()
        self.bearing = BearingEstimator(self.cfg)
        self.mode = MountMode.SCAN if (self.cfg.enabled and self.cfg.scan_enabled) \
            else MountMode.IDLE
        self.target_id: Optional[int] = None
        self._busy_until = float("-inf")      # pressing or settling
        self._last_press_end = float("-inf")
        self._target_seen = float("-inf")
        self._operator_until = float("-inf")
        self._scan_dir = MountCommand.RIGHT
        self._dwell_until = float("-inf")
        self._last_command: Optional[MountCommand] = None

    # -- inputs ------------------------------------------------------------
    def operator_heard(self, timestamp: float) -> None:
        """The radio module heard the operator's remote: stop sending."""
        self._operator_until = timestamp + self.cfg.operator_hold_s
        self.mode = MountMode.OPERATOR

    def _press(self, cmd: MountCommand, duration: float, now: float) -> None:
        self.transport.press(cmd, duration)
        self._last_command = cmd
        self._last_press_end = now + duration
        self._busy_until = now + duration + self.cfg.settle_s

    def update(self, timestamp: float, camera_motion: Any = None,
               tracks: Sequence[Any] = ()) -> MountStatus:
        """``tracks``: objects with ``track_id``, ``bbox`` and ``state``
        (HUMAN is the value ``"human"``); typically ``CameraTracker`` tracks."""
        cfg, now = self.cfg, float(timestamp)
        events: List[str] = []
        uncommanded = False
        if camera_motion is not None:
            reliable = bool(getattr(camera_motion, "reliable", True))
            dx = float(getattr(camera_motion, "dx", 0.0))
            dy = float(getattr(camera_motion, "dy", 0.0))
            self.bearing.update(dx, dy, float(getattr(camera_motion, "scale", 1.0)), reliable)
            vx, vy = getattr(camera_motion, "velocity_px_s", (0.0, 0.0))
            speed_deg = math.hypot(vx, vy) / self.bearing.px_per_deg
            if (reliable and speed_deg >= cfg.uncommanded_min_deg_s
                    and now > self._last_press_end + cfg.command_grace_s):
                uncommanded = True

        if not cfg.enabled:
            self.mode = MountMode.IDLE
            return self._status(uncommanded, events)

        if now < self._operator_until:
            self.mode = MountMode.OPERATOR
            return self._status(False, events)       # operator is driving: expected
        if self.mode == MountMode.OPERATOR:
            events.append("operator hold ended")
            self.mode = MountMode.SCAN if cfg.scan_enabled else MountMode.IDLE

        target = self._pick_target(tracks)
        if target is not None:
            if self.mode != MountMode.FOLLOW or self.target_id != target.track_id:
                events.append(f"following track {target.track_id}")
            self.mode, self.target_id = MountMode.FOLLOW, target.track_id
            self._target_seen = now
        elif self.mode == MountMode.FOLLOW and now - self._target_seen > cfg.lost_s:
            events.append(f"lost track {self.target_id}; back to scan")
            self.target_id = None
            self.mode = MountMode.SCAN if cfg.scan_enabled else MountMode.IDLE

        if now < self._busy_until:
            return self._status(uncommanded, events)

        if self.mode == MountMode.FOLLOW and target is not None:
            self._follow(target, now)
        elif self.mode == MountMode.SCAN:
            self._scan(now, events)
        return self._status(uncommanded, events)

    # -- behaviours ----------------------------------------------------------
    def _pick_target(self, tracks: Sequence[Any]):
        humans = [t for t in tracks if getattr(getattr(t, "state", None), "value",
                                               getattr(t, "state", None)) == "human"]
        if not humans:
            return None
        for t in humans:                           # stay on the current target
            if t.track_id == self.target_id:
                return t
        cx = self.cfg.frame_width_px / 2.0
        return min(humans, key=lambda t: abs((t.bbox[0] + t.bbox[2]) / 2.0 - cx))

    def _follow(self, target: Any, now: float) -> None:
        cfg = self.cfg
        x1, y1, x2, y2 = target.bbox
        off_x = (x1 + x2) / 2.0 - cfg.frame_width_px / 2.0
        if abs(off_x) > cfg.follow_deadband_frac * cfg.frame_width_px:
            deg = abs(off_x) / self.bearing.px_per_deg
            dur = min(cfg.follow_max_press_s, max(cfg.follow_min_press_s,
                                                  deg / cfg.mount_speed_deg_s))
            self._press(MountCommand.RIGHT if off_x > 0 else MountCommand.LEFT, dur, now)
            return
        if cfg.follow_tilt:
            off_y = (y1 + y2) / 2.0 - cfg.frame_height_px / 2.0
            if abs(off_y) > cfg.follow_deadband_frac * cfg.frame_height_px:
                deg = abs(off_y) / (cfg.frame_height_px / cfg.vfov_deg * self.bearing.zoom)
                dur = min(cfg.follow_max_press_s, max(cfg.follow_min_press_s,
                                                      deg / cfg.mount_speed_deg_s))
                self._press(MountCommand.DOWN if off_y > 0 else MountCommand.UP, dur, now)

    def _scan(self, now: float, events: List[str]) -> None:
        cfg = self.cfg
        if now < self._dwell_until:
            return
        b = self.bearing.bearing
        if self._scan_dir == MountCommand.RIGHT and b >= cfg.arc_right_deg:
            self._scan_dir = MountCommand.LEFT
            events.append("scan reversed at right limit")
        elif self._scan_dir == MountCommand.LEFT and b <= cfg.arc_left_deg:
            self._scan_dir = MountCommand.RIGHT
            events.append("scan reversed at left limit")
        self._press(self._scan_dir, cfg.scan_step_s, now)
        self._dwell_until = now + cfg.scan_step_s + cfg.settle_s + cfg.scan_dwell_s

    def _status(self, uncommanded: bool, events: List[str]) -> MountStatus:
        if uncommanded:
            events.append("picture moving with no command sent")
        return MountStatus(self.mode, self.bearing.bearing, self.bearing.tilt,
                           self.target_id,
                           self._last_command.value if self._last_command else None,
                           uncommanded, events)
