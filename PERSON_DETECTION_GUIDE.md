# Thermal Person Detection: How to Run It

This guide covers the two standalone tools in this project:

| Tool | What it does |
|---|---|
| `process_video.py` | Takes a recorded video and produces a new video with people boxed |
| `usb_camera_viewer.py` | Opens a live window from a USB (thermal) camera, with optional live detection and recording |

Both tools use the same detector (`person_tracker.py`). It does the following:

- Uses the **yolov8s-thermal** model, a YOLOv8 model trained on thermal images of people.
- Runs the model at **two resolutions (640 and 1280)** and merges the results, so it finds both close and far-away people.
- Tracks each person with **ByteTrack**, giving every person an ID, a time-in-view counter and a total count of unique people.
- Filters out false detections:
  - It only counts something as a person at **confidence ≥ 0.6**.
  - A large box must reach **0.88 confidence at least once** before it is shown. This removes trees, bushes and other objects.
  - A **small (distant) box**, shorter than 12% of the frame height (about 58 px on a 480-pixel-tall video), only needs to reach **0.7**, because far-away people score lower. Once a person is confirmed, they stay confirmed as they come closer.
  - It ignores boxes shorter than **5% of the frame height** (about 24 px on a 480-pixel-tall video, which is a person at roughly 420 m on the SKUA LR at zoom X1). To see farther, use the scope's digital zoom: at X2 the limit is about 840 m, at X4 about 1700 m.

You don't need the full Home Assistant add-on (web UI, go2rtc, database) for any of this.

---

## 1. Requirements

- **Windows 10/11.** Linux also works; replace the paths accordingly.
- **Python 3.11 or 3.12.** Tested on 3.12.10.
- **An NVIDIA GPU is recommended**, but not required. It works on the CPU, just much slower.
  - Tested on an RTX 2050 laptop. It runs much faster plugged in than on battery.
- About 5 GB of free disk space (PyTorch with CUDA is large).

---

## 2. One-time setup

Open a terminal (PowerShell) in the project folder (the one containing `process_video.py`) and run the following steps.

### 2.1 Install the Python packages

```powershell
pip install -r requirements.txt
pip install lap
```

`lap` is needed by the ByteTrack tracker.

### 2.2 OpenCV (only if the window won't open)

`requirements.txt` installs **opencv-python**, the normal OpenCV that can open windows, so usually nothing extra is needed.

If the Python installation already has **opencv-python-headless** from another project, the two versions conflict and the live window fails with `The function is not implemented`. In that case, reinstall cleanly:

```powershell
pip uninstall -y opencv-python-headless opencv-python opencv-contrib-python
pip install opencv-python
```

### 2.3 Use the GPU (NVIDIA only)

By default pip installs a CPU-only PyTorch. To get the GPU build:

```powershell
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

To check that it worked:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

This should print `True` followed by your GPU name. When the tools start, they also print `device=GPU ...` or `device=CPU`.

### 2.4 The model

The model file goes in:

```
data/models/yolov8s-thermal.pt
```

If it's already there (it is when this folder is shared as-is), nothing needs to be downloaded. If it's missing, it's downloaded automatically from HuggingFace (`pitangent-ds/YOLOv8-human-detection-thermal`) on the first run, which needs internet once.

---

## 3. Processing a recorded video

### Basic command

```powershell
python process_video.py 'C:\path\to\video.mp4' --thermal
```

- The output is saved next to the input as `video_processed.mp4`.
- Always add `--thermal` for thermal footage. It applies the contrast enhancement (CLAHE) that the thermal model expects.
- **Use single quotes** around paths in PowerShell. Double quotes break file names containing `$`: for example, `"$6,500 video.mp4"` becomes `",500 video.mp4"`.

### Boxes only (no IDs, timers or counters on the video)

```powershell
python process_video.py 'C:\path\to\video.mp4' --thermal --plain
```

### Choosing the output name

```powershell
python process_video.py 'C:\path\to\video.mp4' --thermal --plain -o 'C:\path\to\result.mp4'
```

### What you get

- An **H.264 MP4** that plays on phones and in browsers and can be sent on **WhatsApp**. Audio from the original is kept.
- In normal mode, each person has a coloured box labelled `#ID  mm:ss  confidence`, and the top-left corner shows `In view: N   Unique people: M`.
- A summary is printed at the end, for example:

  ```
  Done: 3732 frames, person in view in 2300. Output: ...
  Unique people seen: 11
    person #3: in view 12.4s (from 00:05 to 00:17), last seen moving away
    ...
  ```

### Direction: towards or away from the camera

Each person's direction is worked out from how their box height changes over time. A box that grows means the person is getting closer; one that shrinks means they're moving away.

| Box colour (`--plain`) | Arrow under the box (normal mode) | Meaning |
|---|---|---|
| Red | Pointing down, label `TOWARDS +12%` | Coming towards the camera |
| Blue | Pointing up, label `AWAY -12%` | Moving away |
| Green / normal colour | None | Not decided yet, or not moving towards or away |

How it decides:
- It keeps up to 60 seconds of box heights per person, splits them into three parts, and compares the median height of each part. Medians ignore the frame-to-frame box jitter, which is up to ±20% on scope footage.
- A direction is shown only when all three parts step the same way, the total change is at least 8%, there are at least 4 seconds of history, and the trend has held for 1 second.
- A sudden size jump of more than about 28% (zoom change, person partly hidden) restarts that person's history.

How long it takes depends on distance, because size changes by walking speed ÷ distance per second:

| Distance | Size change per second (walking) | Time until a direction can be shown |
|---|---|---|
| 50 m | ~2.8% | ~4–5 s (the minimum) |
| 200 m | ~0.7% | ~15–20 s |
| 500 m | ~0.28% | ~40–60 s |
| 1000 m | ~0.14% | Not possible within the 60-second window |

These times assume the person keeps the same ID the whole time. On handheld footage, IDs often break every few seconds when the scope moves, and each break restarts the history.

Turn it off with `--no-direction`.

### Direction: walking left or right

Left/right is shown with an **arrow beside the box**, on the side the person is walking towards, as seen in the image. In normal mode the label also gets `LEFT` or `RIGHT` with an approximate walking speed, for example `RIGHT ~1.3m/s`. In `--plain` mode the arrow has the same colour as the box.

Sideways walking is much easier to measure than towards/away. A walker crosses the screen quickly: about 16 px/s at 500 m and 8 px/s at 1000 m at zoom X1. The box size, by comparison, changes by a fraction of a pixel per second. So left/right appears about 1–1.5 seconds after someone starts walking sideways, at any distance where they are detected.

How it works:
- **The scope's own movement is removed first.** When you pan, or your hand shakes, everything in the image moves. The camera's movement is measured every frame by tracking background points (optical flow) and subtracted. A person standing still therefore reads as "not moving" even while you pan. A person you follow by panning stays centred on screen but is still detected as walking, because the background slides past them.
- **The scope's HUD is ignored when measuring camera movement.** The crosshair, brackets, icons and text never move, and would otherwise make the camera look still. They are learned automatically as "pixels that never change", so no screen positions are hard-coded. This only affects the movement measurement. Nothing is removed from detection.
- **Speed is measured in body heights per second,** so one threshold works at every distance and zoom. A walker covers about 0.8 of their own height per second. `LEFT`/`RIGHT` is shown above 0.3 heights/s, held for 0.3 s, and dropped below 0.12.
- The decision uses the last 1.5 seconds: three time slices that must move consistently one way, so single jittery frames don't trigger it.
- Frames where the camera movement can't be measured (heavy blur, a featureless sky) are skipped. The label is then missed rather than wrong.
- A box that stays fixed on screen while the scene moves (the rangefinder's small human icon) never gets a left/right arrow. It still gets its box.
- A zoom change restarts everyone's left/right history.

Approximate speed in m/s = body heights per second × 1.7 m. It's only meaningful for a full-body box.

Turn it off with `--no-lateral`. This also skips the camera-movement measurement, which saves about 10 ms per frame.

### Distance in metres (SKUA LR)

Each person's distance is estimated from their box height, using the SKUA LR optics: 640×480 sensor, 17 µm pixels and 100 mm lens, which is a focal length of about 5,880 px. A 1.7 m person is about 100 px tall at 100 m, 20 px at 500 m and 10 px at 1000 m (at zoom X1):

`distance ≈ 5880 × 1.7 m × zoom ÷ box height (px)`

- The box height is the median over the last second, which smooths out jitter.
- The **zoom** is read automatically from the scope's "Zoom X1/X2/X4" text at the bottom of the screen. If it can't be read (bright background, menu open), the last value is kept. To force it, use `--zoom 2`.
- Accuracy is roughly ±15%, because people differ in height. A crouching person, or one partly hidden, reads as farther away than they are.
- In normal mode the distance is in the label (for example `~430 m`). In `--plain` mode add `--distance` to write it under each box.
- To calibrate, have one person stand at a measured distance. If the reading is off, the 5,880 constant (`FOCAL_PX` in `person_tracker.py`) needs adjusting.
- This only works for footage from the SKUA LR (or another device with the same lens and sensor).

### Processing a whole folder (PowerShell)

This processes every `recording_*.mp4` in `recordings\` and skips files that already have a result:

```powershell
Get-ChildItem recordings\recording_*.mp4 |
  Where-Object { $_.Name -notmatch '_boxes_only|_processed' } |
  ForEach-Object {
    $out = $_.FullName -replace '\.mp4$', '_boxes_only.mp4'
    if (-not (Test-Path $out)) { python process_video.py $_.FullName -o $out --thermal --plain }
  }
```

Sub-folders (such as `recordings\viewed\`) are not included.

---

## 4. Live USB camera

### 4.1 Find the camera number

```powershell
python usb_camera_viewer.py --list
```

This prints which camera numbers work, for example `camera 0` (the built-in webcam) and `camera 1` (the USB device). The default is **1**.

> Only one program can use a camera at a time. Close any other app or viewer using it first.

### 4.2 Just view the camera

```powershell
python usb_camera_viewer.py
python usb_camera_viewer.py --camera 0
```

### 4.3 Live person detection and tracking

```powershell
python usb_camera_viewer.py --detect --thermal
```

- The video stays smooth. Detection runs in the background and updates the boxes as fast as the model can.
- On screen you see:
  - the camera FPS;
  - the model FPS;
  - `In view / Unique people`;
  - a box on each person with ID, time in view and confidence.
- When you quit, it prints a summary of everyone seen.

### 4.4 Keys in the window

| Key | Action |
|---|---|
| `q` or `Esc` | Quit (the window's X button also works) |
| `s` | Save a screenshot (`capture_<date>_<time>.png`) |
| `r` | Start or stop recording (saved to `recordings\recording_<date>_<time>.mp4`) |
| `d` | Turn detection on or off (with `--detect`) |
| `c` | Toggle a colour palette (inferno) for grey thermal images |
| `f` | Toggle fullscreen |

### 4.5 Recording

- Press `r`, or start recording right away with `--record`.
- Recordings are **clean video by default** (no boxes or text). To draw the detection boxes into the recording, add `--record-boxes`:

  ```powershell
  python usb_camera_viewer.py --detect --thermal --record --record-boxes
  ```
- Recordings are H.264 MP4s at the real camera speed. If you quit while recording, the file is still saved.
- To get a detection video afterwards, run a recording through `process_video.py` (section 3).

---

## 5. Settings you can change

Both tools accept these options:

| Option | Default | Meaning |
|---|---|---|
| `--thermal` | off | Thermal contrast preprocessing. **Use it for thermal cameras.** |
| `--conf` | `0.6` | Minimum confidence for a detection to count as a person |
| `--confirm` | `0.88` | A large box must reach this confidence once before it's shown. Lower it to find more people, at the cost of more trees and objects. Raise it for fewer false boxes. |
| `--small-confirm` | `0.7` | The same rule for small (distant) boxes. Lower it to find more distant people; raise it if small false boxes appear. |
| `--small-height` | `12` | Boxes shorter than this % of the frame height count as "small" and use `--small-confirm`. Raising it (e.g. `25`) finds mid-distance people more easily but lets bush and tree patches through. |
| `--min-height` | `5` | Ignore boxes shorter than this % of the frame height. Lower values reach farther (2 = ~1000 m at X1), but on SKUA footage they also box the HUD letters ("Menu", "Zoom X1", range-scale digits) in every frame. |
| `--zoom` | auto | Scope digital zoom (1, 2 or 4) for the distance estimate. By default it's read from the on-screen "Zoom Xn" text. |
| `--keep-id` | `2` | Seconds a lost person keeps their ID. On handheld footage, longer values did not help in testing (IDs still broke). On a tripod, try 8–10 for a longer direction history. |
| `--imgsz` | `1280` | Second model resolution (640 always runs too). Use `640` alone for speed on a weak machine. |
| `--min-ratio` / `--max-ratio` | `0.2` / `0.8` | Allowed box width/height range. Upright people are about 0.3–0.5 wide per unit of height; a dog seen side-on is about 1.0, so the 0.8 limit drops it. Raise it (e.g. `1.2`) if crouching or sitting people are missed. |
| `--model` | `yolov8s-thermal` | Model name; leave as is |
| `--backend` | `cpu` | `cpu` is PyTorch and uses the NVIDIA GPU automatically if available. Leave as is. |

`process_video.py` only:

| Option | Meaning |
|---|---|
| `--plain` | Boxes only, no text. Box colour shows direction (see section 3). |
| `--no-direction` | Don't show towards/away direction: plain boxes are always green |
| `--no-lateral` | Don't show left/right arrows (also skips the camera-movement measurement) |
| `--distance` | With `--plain`: write the estimated distance under each box |
| `-o` | Output file path |

`usb_camera_viewer.py` only:

| Option | Meaning |
|---|---|
| `--camera N` | Camera number |
| `--width` / `--height` | Requested camera resolution |
| `--list` | List working cameras |
| `--detect` | Turn on live detection |
| `--record` | Start recording immediately |
| `--record-boxes` | Draw boxes into the recording |
| `--no-lateral` | Don't estimate left/right (slightly faster) |

Examples:

```powershell
# finds more people, but may show a few more false boxes
python process_video.py 'C:\videos\clip.mp4' --thermal --confirm 0.8

# faster on a weak or CPU-only machine
python usb_camera_viewer.py --detect --thermal --imgsz 640
```

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `The function is not implemented. Rebuild the library with Windows, GTK+ or Cocoa support` | A headless OpenCV is installed alongside the normal one. See step 2.2. |
| `No module named 'lap'` | `pip install lap` |
| Startup says `device=CPU` but there is an NVIDIA GPU | Install the CUDA PyTorch build (step 2.3) |
| Very slow / low model FPS | Plug the laptop in (battery mode slows the GPU a lot), or use `--imgsz 640` |
| `Cannot open camera 1` / black window | Wrong number (use `--list`), or another program is using the camera |
| `Cannot open ,500 vs ...mp4` | Use single quotes around the path in PowerShell |
| Video won't send on WhatsApp | Use the `_processed.mp4` / `-o` output, which is H.264. Raw `.raw.mp4` files are not. |
| It starts downloading a model | It only does this if `data/models/yolov8s-thermal.pt` is missing. Copy that file in to avoid the download. |
| Trees/bushes boxed as people | Large boxes: raise `--confirm` (e.g. `0.92`). Small boxes: raise `--small-confirm` (e.g. `0.8`). |
| Scope icons or text boxed as people | Raise `--min-height` (e.g. `12`) |
| Dogs or other animals boxed as people | Side-on animals are removed by `--max-ratio 0.8`. An animal facing the camera can still get a box; raise `--small-confirm` (e.g. `0.85`) if it is far away. |
| Distant people missed | Lower `--small-confirm` (e.g. `0.6`); use the scope's digital zoom (X2/X4) for far targets |
| Distance looks 2× or 4× wrong | The zoom wasn't read correctly. Pass `--zoom 1`, `--zoom 2` or `--zoom 4`. |
| Left/right arrow rarely appears | It needs the same ID for about 1.5 s and a measurable camera movement. Very blurry or featureless scenes (sky, fog) skip frames. Hold the scope steadier, or use a tripod. |

---

## 7. Known limitations

- **Unique-people count on handheld footage is too high.** When the camera pans away and back, or a person is hidden for more than ~2 seconds, they get a new ID. The boxes are still correct; only the count is inflated.
- **Very small or heavily hidden people can be missed.** A person who is only a few pixels tall, or mostly behind a tree, may not reach the confidence needed.
- **Some trees or warm objects can still appear occasionally.** The filters remove most of them (about 97% fewer false boxes in testing) but not all.
- **Direction is slow and often missing on handheld footage.** It needs several seconds of the same ID, and IDs break when the scope moves. Close people whose box is cut off by the frame edge, or who crouch, give unreliable sizes. At 500–1000 m the size change is too small to measure in a reasonable time. It also can't tell your own movement apart from theirs.
- **Left/right has no real-footage confirmation yet.** In the test recordings people walk along the road (towards or away), not across. It was validated on synthetic clips built from the real footage (exact ground truth, hand-held shake and panning): correct for walkers 12–40 px tall, never wrong for people standing still. Footage of someone crossing the view is the best next test.

---

## 8. Files involved

| File | Role |
|---|---|
| `person_tracker.py` | Detector and tracker shared by both tools (all thresholds live here) |
| `process_video.py` | Video file → annotated H.264 video |
| `usb_camera_viewer.py` | Live camera window, recording, live detection |
| `app/services/inference.py` | The project's model loading and thermal preprocessing (used by the above) |
| `data/models/yolov8s-thermal.pt` | The model weights |
