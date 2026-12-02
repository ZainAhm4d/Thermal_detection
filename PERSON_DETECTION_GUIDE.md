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
  - It ignores boxes shorter than **5% of the frame height** (about 24 px on a 480-pixel-tall video). Some of the scope's on-screen icons or text may occasionally get a box.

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
    person #3: in view 12.4s (from 00:05 to 00:17)
    ...
  ```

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
| `--min-height` | `5` | Ignore boxes shorter than this % of the frame height. Raise it (e.g. `12`) if scope icons or text get boxed; lower it for extremely distant people. |
| `--imgsz` | `1280` | Second model resolution (640 always runs too). Use `640` alone for speed on a weak machine. |
| `--min-ratio` / `--max-ratio` | `0.2` / `0.8` | Allowed box width/height range. Upright people are about 0.3–0.5 wide per unit of height; a dog seen side-on is about 1.0, so the 0.8 limit drops it. Raise it (e.g. `1.2`) if crouching or sitting people are missed. |
| `--model` | `yolov8s-thermal` | Model name; leave as is |
| `--backend` | `cpu` | `cpu` is PyTorch and uses the NVIDIA GPU automatically if available. Leave as is. |

`process_video.py` only:

| Option | Meaning |
|---|---|
| `--plain` | Boxes only, no text |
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
| Distant people missed | Lower `--small-confirm` (e.g. `0.6`) and/or `--min-height` (e.g. `3`) |

---

## 7. Known limitations

- **Unique-people count on handheld footage is too high.** When the camera pans away and back, or a person is hidden for more than ~2 seconds, they get a new ID. The boxes are still correct; only the count is inflated.
- **Very small or heavily hidden people can be missed.** A person who is only a few pixels tall, or mostly behind a tree, may not reach the confidence needed.
- **Some trees or warm objects can still appear occasionally.** The filters remove most of them (about 97% fewer false boxes in testing) but not all.

---

## 8. Files involved

| File | Role |
|---|---|
| `person_tracker.py` | Detector and tracker shared by both tools (all thresholds live here) |
| `process_video.py` | Video file → annotated H.264 video |
| `usb_camera_viewer.py` | Live camera window, recording, live detection |
| `app/services/inference.py` | The project's model loading and thermal preprocessing (used by the above) |
| `data/models/yolov8s-thermal.pt` | The model weights |
