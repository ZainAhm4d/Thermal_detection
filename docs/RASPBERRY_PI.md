# Raspberry Pi 5 + AI HAT+ deployment (one thermal sight, 24/7)

Target: one SHIBLI SKUA-LR feed, YOLO on a Hailo accelerator, camera-motion
compensation, motion-only tracks and (optionally) radio control of the mount.

## 1. Hardware

| Item | Notes |
|---|---|
| Raspberry Pi 5, 8 GB | 4 GB works for one camera with this lean install; 8 GB gives 24/7 headroom |
| Hailo-8 26 TOPS: AI HAT+ 26 TOPS, **or** Raspberry Pi M.2 HAT+ (standard, M-key) + Hailo-8 M.2 module (M-key) | Same chip, same software and model file. The M.2 module ships 22x80 mm: snap it to 22x42 mm (built-in break lines). Fit a heatsink on it. `setup.sh` enables PCIe Gen 3, which the AI HAT+ does by itself |
| SSD 256 GB: NVMe on an M.2 HAT, or USB 3 SSD when the M.2 slot holds the Hailo module | SD cards wear out under constant recording |
| Active cooler, ventilated case | Pi and Hailo run hot non-stop |
| Official 27 W USB-C supply + UPS | Power cuts corrupt storage |
| USB analog capture stick | For the sight's PAL video output; confirm the sight has one |
| RTL-SDR stick + 433/315 MHz transmitter | Only for mount control; match the remote's frequency |

## 2. Compile the model (on a PC, once)

The Pi cannot compile models. On a PC with this repository:

```bash
python scripts/prepare_hailo_model.py --weights data/models/yolov8s-thermal.pt \
    --video <real sight footage 1> --video <real sight footage 2> \
    --imgsz 1280 --out hailo_build
```

This exports the ONNX model (checked identical to the PyTorch weights) and
1024 calibration frames prepared the way the app prepares frames. Then follow
`hailo_build/COMPILE.txt` on an x86-64 Ubuntu PC with Hailo's Dataflow
Compiler / Model Zoo (free developer account). Use `--hw-arch hailo8` for the
26 TOPS board. The result is `yolov8s-thermal.hef`.

- 1280 is the size the accuracy figures were measured at (small, distant
  people). If 1280 is too slow on the Pi, compile 640 as well and compare.
- INT8 quantisation shifts scores slightly: re-check detections on real
  footage after compiling, and adjust `detection.confidence_threshold` if needed.

## 3. Install on the Pi

Raspberry Pi OS Bookworm 64-bit, AI HAT+ fitted, then:

```bash
sudo git clone <this repository> /opt/thermal-vision
# build the web UI on a PC (cd ui && npm install && npm run build), copy ui/dist to the Pi
sudo /opt/thermal-vision/deploy/pi/setup.sh
sudo cp yolov8s-thermal.hef yolov8s-thermal.names.json /opt/thermal-vision/data/models/
sudo reboot
```

`setup.sh` installs (no PyTorch: `requirements-pi.txt`), go2rtc, nginx, and:

| 24/7 measure | How |
|---|---|
| Starts on boot, restarts on crash | systemd `Restart=always` |
| Restarts if it hangs | `thermal-vision-health.timer`: 3 failed `/api/health` checks -> restart |
| Reboots if the Pi freezes | hardware watchdog (`RuntimeWatchdogSec=15`) |
| Memory safety | zram compressed swap; app capped at 3 GB and killed first if memory runs out |
| Disk never fills | app media cleanup (set retention in the UI); journal capped at 200 MB |

## 4. Camera input

`deploy/pi/go2rtc.capture.yaml` turns `/dev/video0` into
`rtsp://127.0.0.1:8554/skua`, **de-interlaced** (PAL interlacing "combs" moving
objects, which breaks motion estimation) and H.264-encoded for live view.
Check the stick's formats with `v4l2-ctl -d /dev/video0 --list-formats-ext`
and edit the size/format in `/opt/thermal-vision/go2rtc.yaml` if needed.

In the web UI (`http://<pi-address>/`) add one thermal camera with RTSP URL
`rtsp://127.0.0.1:8554/skua`.

## 5. Settings

```yaml
detection:
  model: yolov8s-thermal
  inference_backend: hailo
  inference_resolution: [1280, 1280]   # must equal the HEF input size
scene_motion:
  enabled: true
  overlay: skua_lr              # ignore the sight's burned-in reticle/markers
  half_resolution: true         # ~2x cheaper; half the false motion-only tracks on the test clip
  movement_alerts_static_only: true
  mount_control: dry_run        # decide and log presses, send nothing
  mount_hfov_deg: 6.2           # SKUA-LR at 1x zoom
  mount_speed_deg_s: 7.5        # measure on site (see 6)
  mount_arc_left_deg: -45
  mount_arc_right_deg: 45
```

`overlay: skua_lr` matters even with `enabled: false`: camera motion is then
measured on each inference frame with the sight's HUD masked out. Without
it, the static HUD makes every pan read as "camera still" and trees are
reported as moving. While the camera pans, left/right is withheld and
unidentified boxes cannot count as movement; they resume once the picture
has been steady for 1.5 s.

Measured on the SKUA-LR recording (desktop PC): compensation ~4 ms/frame,
whole analyzer 19 ms (full) / 9 ms (half) median. The Pi 5 CPU is roughly
3-4x slower, so at 15 analysed fps half resolution is an estimated half to
three quarters of one core (of four). Measure it on the Pi.

## 6. Mount control (radio)

1. Record the remote: with the RTL-SDR (e.g. `rtl_433`, or `rpi-rf_receive`
   with a receiver module) note the code, pulse length and protocol for each
   button (left, right, up, down). Local radio rules must allow transmitting.
2. Measure the motor: hold "right" for 10 s, note the angle turned ->
   `mount_speed_deg_s`.
3. Run in `dry_run` for a day: the log shows every `MOUNT ...` decision
   (scan steps, following, operator hold) without moving anything.
4. Switch to `mount_control: rpi_rf` with `rf_gpio`, `rf_codes`
   (`{"left": 1234567, "right": ...}`), `rf_pulse_us`, `rf_protocol`.

Behaviour: scan the arc in steps with 3 s still pauses (detection is best
while still), follow a confirmed person with short presses, return to scan 4 s
after losing them, and stop sending for 60 s whenever the operator's own
remote is used. Picture movement without a command is reported.

The radio transport is untested on hardware; the decision logic is tested
against a simulated mount (`tests/test_mount_controller.py`).

## 7. What reaches Home Assistant / MQTT

- `.../camera/<id>/track`, `track_state`: YOLO tracks (human, unconfirmed,
  animal) with direction (approaching/receding) and lateral movement.
- `.../camera/<id>/movement`: verified movement YOLO has not identified
  (`unidentified_movement` / `animal_candidate`). Low priority, never the
  person alarm.

## 8. Before relying on it

- Record 30+ minutes from the real mount (scanning, day and night, someone
  walking at several distances) and re-run the evaluation: the thresholds were
  tuned on a hand-held clip, and a fixed mount behaves differently.
- Confirm with SHIBLI that the SKUA-LR can run continuously on external power
  and that auto power-off can be disabled.
