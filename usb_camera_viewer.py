"""
Live USB camera viewer (OpenCV popup window).

Usage:
    python usb_camera_viewer.py              # opens camera 1 (the plugged-in "USB Video" device)
    python usb_camera_viewer.py --camera 0   # pick another camera
    python usb_camera_viewer.py --list       # show which camera numbers work
    python usb_camera_viewer.py --detect --thermal   # live detection + tracking (IDs, time in view)

Keys in the window:
    q / Esc  quit
    s        save a screenshot (PNG in the current folder)
    r        start / stop recording (MP4 in the "recordings" folder)
    c        toggle thermal colour palette (useful for grey thermal images)
    f        toggle fullscreen
    d        detection / tracking on / off (with --detect)
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

WINDOW = "USB Camera"
BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
RECORD_DIR = Path("recordings")
NOMINAL_FPS = 30.0
KEEP_ID_S = 2.0


class Recorder:
    """Writes frames to a temporary file, then converts to H.264 MP4 at the real measured frame rate."""

    def __init__(self) -> None:
        self.writer = None
        self.raw_path = self.out_path = None
        self.frames = 0
        self.started = 0.0

    @property
    def active(self) -> bool:
        return self.writer is not None

    def start(self, frame_size) -> None:
        RECORD_DIR.mkdir(exist_ok=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        self.out_path = RECORD_DIR / f"recording_{stamp}.mp4"
        self.raw_path = RECORD_DIR / f".recording_{stamp}.raw.mp4"
        self.writer = cv2.VideoWriter(str(self.raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      NOMINAL_FPS, frame_size)
        self.frames, self.started = 0, time.time()
        print(f"Recording started -> {self.out_path}")

    def write(self, frame) -> None:
        self.writer.write(frame)
        self.frames += 1

    def stop(self) -> None:
        self.writer.release()
        self.writer = None
        elapsed = max(time.time() - self.started, 1e-3)
        real_fps = self.frames / elapsed
        print(f"Recording stopped: {self.frames} frames, {elapsed:.1f}s ({real_fps:.1f} fps). Converting...")
        try:
            import imageio_ffmpeg

            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", str(self.raw_path),
                # stretch timestamps so playback speed matches real time
                "-vf", f"setpts=PTS*{NOMINAL_FPS / real_fps:.6f},scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-r", f"{real_fps:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.out_path),
            ], check=True)
            os.remove(self.raw_path)
            print(f"Saved {self.out_path}")
        except Exception as exc:
            print(f"Conversion failed ({exc}); unconverted video kept at {self.raw_path}")


class LiveDetector:
    """
    Runs person detection + ByteTrack tracking in a background thread on the newest camera frame.
    The camera/display/recording loop never waits for it: if the model is slower than
    the camera, it skips frames and the boxes update at the model's own rate.
    """

    def __init__(self, model: str, thermal: bool, conf: float, backend: str, imgsz: int = 1280,
                 min_height: float = 0.05, confirm: float = 0.88, small_confirm: float = 0.7,
                 small_height: float = 0.12, zoom=None, keep_id: float = KEEP_ID_S,
                 lateral: bool = True) -> None:
        from person_tracker import PersonTracker  # heavy import, only when --detect

        self.tracker = PersonTracker(model, thermal, conf, backend, frame_rate=30, imgsz=imgsz,
                                     zoom=zoom, lost_seconds=keep_id, lateral=lateral,
                                     min_height=min_height, confirm=confirm,
                                     small_confirm=small_confirm, small_height=small_height)
        self._lock = threading.Lock()
        self._frame = None
        self._new = threading.Event()
        self._stop = threading.Event()
        self.detections = []  # current tracks: id, bbox, confidence, seconds
        self.fps = 0.0
        self.enabled = True
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame) -> None:
        with self._lock:
            self._frame = frame  # only the newest frame is kept
        self._new.set()

    def _run(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            if not self._new.wait(0.2):
                continue
            self._new.clear()
            with self._lock:
                frame = self._frame
            if frame is None or not self.enabled:
                continue
            try:
                # time since the viewer started, so the summary reads "from 00:05 to 00:17"
                self.detections = self.tracker.update(frame, time.time() - self._t0)
            except Exception as exc:
                print(f"Detection error: {exc}")
                self.detections = []
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now

    def draw(self, img) -> None:
        from person_tracker import draw_tracks

        if self.enabled:
            draw_tracks(img, self.detections)

    def status_lines(self):
        if not self.enabled:
            return ["detection OFF"]
        return [f"model {self.fps:4.1f} FPS",
                f"In view: {len(self.detections)}   Unique people: {self.tracker.unique_count}"]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.tracker.print_summary()


def list_cameras(max_index: int = 6) -> None:
    print("Checking cameras...")
    for i in range(max_index):
        cap = cv2.VideoCapture(i, BACKEND)
        ok = cap.isOpened() and cap.read()[0]
        if ok:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  camera {i}: working ({w}x{h})")
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Show a USB camera in a live OpenCV window.")
    ap.add_argument("--camera", type=int, default=1, help="camera number (default 1)")
    ap.add_argument("--width", type=int, help="requested width, e.g. 1280")
    ap.add_argument("--height", type=int, help="requested height, e.g. 720")
    ap.add_argument("--list", action="store_true", help="list working cameras and exit")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--detect", action="store_true", help="run person detection live")
    ap.add_argument("--thermal", action="store_true",
                    help="apply thermal preprocessing (same as process_video.py --thermal)")
    ap.add_argument("--model", default=None, help="model name (default: yolov8s-thermal)")
    ap.add_argument("--conf", type=float, default=0.6,
                    help="minimum confidence to count as a person (default 0.6)")
    ap.add_argument("--backend", default="cpu",
                    help="cpu = PyTorch model, which runs on the NVIDIA GPU automatically if present "
                         "| onnx (processor only) | openvino")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="model resolution: 1280 finds small/distant people better, 640 is faster")
    ap.add_argument("--confirm", type=float, default=0.88,
                    help="peak confidence a person must reach once before being shown (default 0.88; "
                         "lower = more people found but more trees/objects)")
    ap.add_argument("--small-confirm", type=float, default=0.7,
                    help="peak confidence needed for SMALL/distant boxes (default 0.7)")
    ap.add_argument("--small-height", type=float, default=12,
                    help="boxes shorter than this %% of the frame height count as small (default 12)")
    ap.add_argument("--min-height", type=float, default=5,
                    help="ignore boxes shorter than this %% of the frame height (default 5 = ~24 px on 480p, a person at ~420 m on the SKUA LR at zoom x1; lower values also box the HUD letters)")
    ap.add_argument("--zoom", type=int, default=None,
                    help="scope digital zoom (1, 2 or 4) for the distance estimate; default: read from the "
                         "on-screen 'Zoom Xn' text")
    ap.add_argument("--keep-id", type=float, default=KEEP_ID_S,
                    help=f"seconds a lost person keeps their ID (default {KEEP_ID_S:g}; 8-10 on a tripod)")
    ap.add_argument("--no-lateral", action="store_true",
                    help="do not estimate left/right movement (saves ~10 ms per detection frame)")
    ap.add_argument("--record-boxes", action="store_true",
                    help="draw detection boxes into the recording (default: clean video)")
    args = ap.parse_args()

    if args.list:
        list_cameras()
        return

    detector = None
    if args.detect:
        model = args.model or "yolov8s-thermal"  # same model used for the processed videos
        detector = LiveDetector(model, args.thermal, args.conf, args.backend, args.imgsz,
                                args.min_height / 100, args.confirm,
                                args.small_confirm, args.small_height / 100, args.zoom, args.keep_id,
                                lateral=not args.no_lateral)

    cap = cv2.VideoCapture(args.camera, BACKEND)
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Run with --list to see working cameras.")

    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {args.camera} opened at {w}x{h}. "
          "Keys: q=quit  s=screenshot  r=record  c=colour  f=fullscreen"
          + ("  d=detection on/off" if detector else ""))
    recorder = Recorder()
    start_recording = args.record

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, max(w, 640), max(h, 480))

    colormap = fullscreen = False
    fps, last = 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost camera signal.")
                break

            if detector:
                detector.submit(frame)  # model always sees the original camera image

            if colormap:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

            boxed = frame
            if detector and detector.enabled:
                boxed = frame.copy()
                detector.draw(boxed)

            if start_recording:
                recorder.start((frame.shape[1], frame.shape[0]))
                start_recording = False
            if recorder.active:
                # saved without the on-screen text; boxes only with --record-boxes
                recorder.write(boxed if args.record_boxes else frame)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            shown = boxed.copy()
            cv2.putText(shown, f"{fps:4.1f} FPS  {frame.shape[1]}x{frame.shape[0]}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if detector:
                for i, line in enumerate(detector.status_lines()):
                    cv2.putText(shown, line, (10, 50 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if recorder.active:
                secs = int(time.time() - recorder.started)
                cv2.circle(shown, (shown.shape[1] - 95, 20), 7, (0, 0, 255), -1)
                cv2.putText(shown, f"REC {secs // 60:02d}:{secs % 60:02d}", (shown.shape[1] - 82, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(WINDOW, shown)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = f"capture_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(name, frame)
                print(f"Saved {name}")
            elif key == ord("r"):
                if recorder.active:
                    recorder.stop()
                else:
                    start_recording = True
            elif key == ord("d") and detector:
                detector.enabled = not detector.enabled
                detector.detections = []
            elif key == ord("c"):
                colormap = not colormap
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            # closed with the window's X button
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder.active:  # quitting mid-recording still saves the file
            recorder.stop()
        if detector:
            detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
